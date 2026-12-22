"""One training script for every experiment (A / B / C / D1 / D2).

    accelerate launch --num_processes 2 train.py configs/b_448.yaml
"""
import argparse
import json
import math
import os
import time

import torch
import yaml
from accelerate import Accelerator, DataLoaderConfiguration
from accelerate.utils import set_seed
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from transformers import get_cosine_schedule_with_warmup

from mobilevlm.config import load_config
from mobilevlm.data import VLDataset, build_train_items, make_train_collate
from mobilevlm.model import VLMWithLoss, add_lora, build_model, save_checkpoint


def trainable_state(model):
    return {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}


def main(cfg, items=None):
    tr = cfg["train"]
    kd = cfg.get("kd") or {}
    out_dir = cfg["output_dir"]
    acc = Accelerator(
        mixed_precision=tr.get("amp", "fp16"), gradient_accumulation_steps=tr["grad_accum"],
        # Seeded shuffling so a resumed run skips exactly the batches it already saw.
        dataloader_config=DataLoaderConfiguration(use_seedable_sampler=True),
    )
    set_seed(tr.get("seed", 0))

    model, processor = build_model(cfg)
    if tr.get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = add_lora(model, cfg)
    if acc.is_main_process:
        model.print_trainable_parameters()
    wrapper = VLMWithLoss(model, model.config.image_token_id, kd)

    uses_teacher = kd.get("logit_weight", 0) > 0 or kd.get("hidden_weight", 0) > 0
    items = items if items is not None else build_train_items(cfg["data"])
    if tr.get("data_fraction"):
        # Low-data runs: a prefix of the (already shuffled) items, so cfg["data"] and the teacher targets still match.
        items = items[:int(len(items) * tr["data_fraction"])]
    hidden_rows = None
    if uses_teacher:
        with open(os.path.join(kd["teacher_dir"], "meta.json")) as f:
            meta = json.load(f)
        # The teacher targets are only valid for the exact same samples and answer text.
        # A teacher dir may hold extra OCR pages (round 10); they only add samples, so a student without them still matches.
        t_data = {k: v for k, v in meta["data"].items() if k != "docvqa_ocr" or "docvqa_ocr" in cfg["data"]}
        assert t_data == cfg["data"], f"teacher was extracted with data={meta['data']}, student uses {cfg['data']}"
        if kd.get("hidden_weight", 0) > 0:
            hidden_rows = [meta["hidden_layers"].index(layer) for layer in kd["hidden_layers"]]
    dl = DataLoader(
        VLDataset(items), batch_size=tr["per_device_batch_size"], shuffle=True, drop_last=True,
        num_workers=tr.get("num_workers", 8), persistent_workers=tr.get("num_workers", 8) > 0,
        collate_fn=make_train_collate(processor, kd["teacher_dir"] if uses_teacher else None, hidden_rows),
    )

    proj = [p for n, p in wrapper.named_parameters() if p.requires_grad and "multi_modal_projector" in n]
    lora = [p for n, p in wrapper.named_parameters() if p.requires_grad and "multi_modal_projector" not in n]
    if tr.get("projector_only"):
        # Stage-1 alignment (MobileVLM / LLaVA): LLM untouched, only the projector learns; LoRA stays at its no-op init.
        for p in lora:
            p.requires_grad_(False)
        lora = []
    groups = [{"params": lora, "lr": tr["lr"]}, {"params": proj, "lr": tr.get("projector_lr", tr["lr"])}]
    opt = torch.optim.AdamW([g for g in groups if g["params"]], weight_decay=tr.get("weight_decay", 0.0))
    wrapper, opt, dl = acc.prepare(wrapper, opt, dl)
    # Scheduler is stepped manually once per optimizer step (not prepared, so no per-process scaling).
    steps_per_epoch = len(dl) // tr["grad_accum"]
    total_steps = tr.get("max_steps") or tr.get("epochs", 1) * steps_per_epoch
    sched = get_cosine_schedule_with_warmup(opt, int(tr.get("warmup_ratio", 0.03) * total_steps), total_steps)

    step = 0
    state_path = os.path.join(out_dir, "resume_state.pt")
    if os.path.exists(state_path):
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        acc.unwrap_model(wrapper).load_state_dict(st["trainable"], strict=False)
        opt.load_state_dict(st["optimizer"])
        sched.load_state_dict(st["scheduler"])
        if acc.scaler is not None and st.get("scaler"):
            acc.scaler.load_state_dict(st["scaler"])
        step = st["step"]
        acc.print(f"resumed from step {step}")

    writer = None
    if acc.is_main_process:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "config.yaml"), "w") as f:
            yaml.safe_dump(cfg, f, allow_unicode=True)
        writer = SummaryWriter(os.path.join(out_dir, "tb"))
    acc.print(f"{len(items)} samples, {steps_per_epoch} optimizer steps/epoch, {total_steps} total")

    def save(tag):
        acc.wait_for_everyone()
        if acc.is_main_process:
            save_checkpoint(acc.unwrap_model(wrapper).model, os.path.join(out_dir, tag))
            torch.save({
                "trainable": trainable_state(acc.unwrap_model(wrapper)), "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(), "scaler": acc.scaler.state_dict() if acc.scaler else None,
                "step": step,
            }, state_path)
        acc.wait_for_everyone()

    wrapper.train()
    bad_steps, t0, running = 0, time.time(), {}
    log_every, save_every = tr.get("log_every", 10), tr.get("save_every", 500)
    done = step >= total_steps
    epoch = step // steps_per_epoch
    while not done:
        dl.set_epoch(epoch)
        skip = (step - epoch * steps_per_epoch) * tr["grad_accum"]
        for batch in acc.skip_first_batches(dl, skip) if skip else dl:
            batch = {k: v for k, v in batch.items() if isinstance(v, torch.Tensor)}
            with acc.accumulate(wrapper):
                losses = wrapper(**batch)
                acc.backward(losses["loss"])
                if acc.sync_gradients:
                    grad_norm = acc.clip_grad_norm_(wrapper.parameters(), tr.get("max_grad_norm", 1.0))
                opt.step()
                opt.zero_grad(set_to_none=True)
            for k, v in losses.items():
                running[k] = running.get(k, 0.0) + v.detach().float().item() / tr["grad_accum"]
            if not acc.sync_gradients:
                continue

            sched.step()
            step += 1
            if not math.isfinite(running["loss"]):
                bad_steps += 1
                # GradScaler already skips inf-grad steps; a persistently NaN loss means fp16 is overflowing.
                if bad_steps >= tr.get("max_bad_steps", 20):
                    raise RuntimeError(f"loss non-finite for {bad_steps} consecutive steps at step {step}")
            else:
                bad_steps = 0
            if step % log_every == 0 and acc.is_main_process:
                dt = (time.time() - t0) / log_every
                for k, v in running.items():
                    writer.add_scalar(f"train/{k}", v, step)
                writer.add_scalar("train/lr", sched.get_last_lr()[0], step)
                writer.add_scalar("train/grad_norm", float(grad_norm), step)
                writer.add_scalar("train/sec_per_step", dt, step)
                if acc.scaler is not None:
                    writer.add_scalar("train/amp_scale", acc.scaler.get_scale(), step)
                mem = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0
                acc.print(f"step {step}/{total_steps} " + " ".join(f"{k}={v:.4f}" for k, v in running.items())
                          + f" gnorm={float(grad_norm):.3f} {dt:.2f}s/step mem={mem:.1f}GB"
                          + f" eta={dt * (total_steps - step) / 3600:.1f}h")
                t0 = time.time()
            running = {}
            if step % save_every == 0:
                save("checkpoint-last")
            if step >= total_steps:
                done = True
                break
        epoch += 1

    save("final")
    if acc.is_main_process:
        with open(os.path.join(out_dir, "final", "train_done.json"), "w") as f:
            json.dump({"steps": step}, f)
        writer.close()
    acc.end_training()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--max_steps", type=int, help="override, e.g. 10 for the fp16 smoke test")
    ap.add_argument("--output_dir")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.max_steps:
        cfg["train"]["max_steps"] = args.max_steps
    if args.output_dir:
        cfg["output_dir"] = args.output_dir
    main(cfg)
