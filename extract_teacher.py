"""Run the trained teacher (B) over the training set and store, per sample:
  topk_val / topk_idx : top-k logits at every answer position         [N_ans, K]  fp16 / int32
  hidden              : hidden states at text positions, chosen layers [L, N_txt, H] bf16
bf16 for hidden states because Gemma2's residual stream can exceed the fp16 range.

    accelerate launch --num_processes 2 extract_teacher.py configs/b_448.yaml \
        --ckpt outputs/b_448/final --out outputs/teacher_b448

Re-running skips samples that already have a file, so it can be resumed.
"""
import argparse
import json
import os

import torch
from accelerate import PartialState
from torch.utils.data import DataLoader

from mobilevlm.config import load_config
from mobilevlm.data import VLDataset, answer_positions, build_train_items, make_train_collate, text_positions
from mobilevlm.model import VLMWithLoss, build_model, load_trained


def target_path(out_dir, uid):
    task, key = uid.split(":", 1)
    return os.path.join(out_dir, task, f"{key}.pt")


@torch.no_grad()
def main(cfg, ckpt, out_dir, layers, topk, batch_size, num_workers=8, items=None):
    state = PartialState()
    # No ckpt: an off-the-shelf checkpoint (e.g. Google's mix-448) is the teacher as is.
    model, processor = build_model(cfg) if ckpt is None else load_trained(cfg, ckpt, merge=True)
    model.to(state.device).eval()
    runner = VLMWithLoss(model, model.config.image_token_id)

    items = items if items is not None else build_train_items(cfg["data"])
    if state.is_main_process:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "meta.json"), "w") as f:
            json.dump({"teacher_ckpt": ckpt, "data": cfg["data"], "hidden_layers": layers, "topk": topk,
                       "num_items": len(items)}, f, indent=2)
        for task in {it["task"] for it in items}:
            os.makedirs(os.path.join(out_dir, task), exist_ok=True)
    state.wait_for_everyone()

    todo = [it for it in items[state.process_index::state.num_processes]
            if not os.path.exists(target_path(out_dir, it["uid"]))]
    print(f"[rank {state.process_index}] {len(todo)} samples to extract")
    dl = DataLoader(VLDataset(todo), batch_size=batch_size, num_workers=num_workers,
                    collate_fn=make_train_collate(processor))
    for i, batch in enumerate(dl):
        uids = batch.pop("uids")
        batch = {k: v.to(state.device) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.float16, enabled=state.device.type == "cuda"):
            logits, _, hidden = runner.run(batch, layers)
        vals, idx = logits.float().topk(topk, dim=-1)
        n_ans = answer_positions(batch["labels"]).sum(1).tolist()
        n_txt = text_positions(batch["input_ids"], batch["attention_mask"], model.config.image_token_id).sum(1).tolist()
        vals, idx = vals.half().cpu().split(n_ans), idx.int().cpu().split(n_ans)
        hidden = hidden.to(torch.bfloat16).cpu().split(n_txt, dim=1)
        for uid, v, ix, h in zip(uids, vals, idx, hidden):
            path = target_path(out_dir, uid)
            # Write then rename so an interrupted run never leaves a truncated file that resume would skip.
            torch.save({"topk_val": v.clone(), "topk_idx": ix.clone(), "hidden": h.clone()}, path + ".tmp")
            os.replace(path + ".tmp", path)
        if i % 50 == 0:
            print(f"[rank {state.process_index}] batch {i}/{len(dl)}")
    # No final barrier: ranks finish at different times and a long wait trips the NCCL watchdog (SIGABRT).


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("config", help="the teacher's training config (its data section defines the samples)")
    ap.add_argument("--ckpt", help="trained adapter; omit to use the config's base_model as is")
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", type=int, nargs="+", default=[6, 13, 19, 25])
    ap.add_argument("--topk", type=int, default=64)
    ap.add_argument("--batch_size", type=int, default=8)
    args = ap.parse_args()
    main(load_config(args.config), args.ckpt, args.out, args.layers, args.topk, args.batch_size)
