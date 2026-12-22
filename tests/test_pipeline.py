"""End-to-end check on tiny random models (runs on a laptop GPU or CPU in ~1 min):
teacher train -> extract -> student (LDP-v2 + logit & hidden KD) train -> resume -> eval -> speed bench.

    HF_HUB_OFFLINE=1 python tests/test_pipeline.py WORK_DIR
"""
import copy
import json
import os
import sys

import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import evaluate  # noqa: E402
import extract_teacher  # noqa: E402
import train  # noqa: E402
from make_tiny import make  # noqa: E402

work = sys.argv[1]
os.makedirs(work, exist_ok=True)
base_112 = make(work, 112)

items = []
for i in range(12):
    path = os.path.join(work, f"img{i}.png")
    Image.new("RGB", (200 + 10 * i, 150), (20 * i, 80, 160)).save(path)
    task = ["textvqa", "docvqa", "coco"][i % 3]
    prompt = "caption en" if task == "coco" else f"answer en what is number {i}?"
    answer = f"a picture of thing number {i}" if task == "coco" else str(i)
    items.append(dict(uid=f"{task}:{i}", task=task, image_ref=path, prompt=prompt, answer=answer,
                      refs=[answer] * (10 if task == "textvqa" else 3)))

amp = "fp16" if torch.cuda.is_available() else "no"
common = dict(
    base_dtype="float32", attn_implementation="eager", lora=dict(r=4, alpha=8, dropout=0.0),
    data=dict(seed=0, fake=True),
    train=dict(seed=0, epochs=1, max_steps=4, per_device_batch_size=2, grad_accum=2, lr=1e-3,
               projector_lr=1e-3, amp=amp, num_workers=0, log_every=1, save_every=2),
)
teacher_cfg = dict(copy.deepcopy(common), base_model=base_112, projector="original",
                   output_dir=os.path.join(work, "teacher"))
train.main(teacher_cfg, items)
ckpt = os.path.join(work, "teacher", "final")
assert os.path.exists(os.path.join(ckpt, "adapter_model.safetensors"))

tdir = os.path.join(work, "teacher_targets")
extract_teacher.main(teacher_cfg, ckpt, tdir, layers=[1, 2, 4], topk=8, batch_size=3, num_workers=0, items=items)
t = torch.load(os.path.join(tdir, "textvqa", "0.pt"))
print({k: (tuple(v.shape), v.dtype) for k, v in t.items()})
assert t["topk_val"].shape[1] == 8 and t["hidden"].shape[0] == 3 and t["hidden"].dtype == torch.bfloat16

# Off-the-shelf teacher (no adapter, like mix-448): must give targets of the same shape as a trained one.
tdir_base = os.path.join(work, "teacher_targets_base")
extract_teacher.main(teacher_cfg, None, tdir_base, layers=[1, 2, 4], topk=8, batch_size=3, num_workers=0, items=items)
tb = torch.load(os.path.join(tdir_base, "textvqa", "0.pt"))
assert all(tb[k].shape == t[k].shape for k in t), "base-model teacher targets misaligned"

student_cfg = dict(copy.deepcopy(common), base_model=base_112, projector="ldpv2", visual_tokens=16, warm_start=True,
                   output_dir=os.path.join(work, "student"),
                   kd=dict(teacher_dir=tdir, ce_weight=0.5, logit_weight=0.5, temperature=2.0,
                           hidden_weight=1.0, hidden_layers=[2, 4]))
train.main(student_cfg, items)

# Resume: a longer run in the same dir must continue from step 4, not restart.
student_cfg["train"]["max_steps"] = 6
train.main(student_cfg, items)
state = torch.load(os.path.join(work, "student", "resume_state.pt"), weights_only=False)
assert state["step"] == 6, state["step"]

# Mismatched data config must be refused.
bad = copy.deepcopy(student_cfg)
bad["data"]["seed"] = 1
bad["output_dir"] = os.path.join(work, "bad")
try:
    train.main(bad, items)
    raise SystemExit("data mismatch was not detected")
except AssertionError as e:
    print("mismatch correctly refused:", str(e)[:60])

# Teacher vs its own targets must be ~identical; this checks alignment on the diagnose path.
import diagnose_kd  # noqa: E402

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
self_check = diagnose_kd.diagnose(teacher_cfg, ckpt, tdir, len(items), 5, dev, items=items)
print("teacher vs own targets:", self_check)
assert self_check["top1_agree_with_teacher"] > 0.99 and max(self_check["hidden_cos_dist"].values()) < 1e-3
print("student vs teacher:", diagnose_kd.diagnose(student_cfg, os.path.join(work, "student", "final"), tdir,
                                                  len(items), 5, dev, items=items))

# Two-stage: init_from must load the trained adapter + projector (lr=0 -> saved weights unchanged).
from safetensors.torch import load_file  # noqa: E402

stage2 = dict(copy.deepcopy(student_cfg), init_from=os.path.join(work, "student", "final"),
              output_dir=os.path.join(work, "stage2"))
stage2["train"].update(max_steps=2, lr=0.0, projector_lr=0.0, warmup_ratio=0.0)
train.main(stage2, items)
a = load_file(os.path.join(work, "student", "final", "adapter_model.safetensors"))
b = load_file(os.path.join(work, "stage2", "final", "adapter_model.safetensors"))
assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a), "init_from did not load the checkpoint"
print("init_from OK:", len(a), "tensors")

# Projector-only stage 1: LoRA must stay at its init (lora_B == 0), the projector must move.
align = dict(copy.deepcopy(student_cfg), kd={}, output_dir=os.path.join(work, "align"))
align["train"].update(max_steps=8, projector_only=True)  # a few steps: GradScaler skips the first ones
train.main(align, items)
w = load_file(os.path.join(work, "align", "final", "adapter_model.safetensors"))
assert all(not v.any() for k, v in w.items() if "lora_B" in k), "projector_only updated LoRA"
from mobilevlm.model import build_model  # noqa: E402

init = build_model(align)[0].model.multi_modal_projector.state_dict()
moved = [k for k, v in w.items() if "multi_modal_projector" in k
         and not torch.equal(v, init[k.split("multi_modal_projector.")[1].replace("modules_to_save.", "")].float())]
assert moved, "projector_only did not train the projector"
print("projector_only OK")

# Low data: half the items, KD from the off-the-shelf teacher.
low = dict(copy.deepcopy(student_cfg), output_dir=os.path.join(work, "low"))
low["kd"]["teacher_dir"] = tdir_base
low["train"].update(max_steps=None, data_fraction=0.5)
train.main(low, items)
assert json.load(open(os.path.join(work, "low", "final", "train_done.json")))

eval_items = {task: [dict(it, answer=None) for it in items if it["task"] == task] for task in ("textvqa", "docvqa", "coco")}
eval_items["pope"] = [dict(it, uid=f"pope:{i}", task="pope", prompt="answer en is there a dog in the image?",
                           answer=None, refs=["yes" if i % 2 else "no", ["random", "popular"][i % 2]])
                      for i, it in enumerate(items)]
eval_items["chartqa"] = [dict(it, uid=f"chartqa:{i}", task="chartqa", refs=[str(i)]) for i, it in enumerate(eval_items["textvqa"])]
eval_items["gqa"] = [dict(it, uid=f"gqa:{i}", task="gqa", refs=["blue"]) for i, it in enumerate(eval_items["textvqa"])]
eval_items["dococr"] = [dict(it, uid=f"dococr:p{i}.png", task="dococr", prompt="ocr", refs=[f"page {i} total 12 dollars"])
                        for i, it in enumerate(eval_items["textvqa"])]
all_tasks = ["textvqa", "docvqa", "coco", "pope", "chartqa", "gqa", "dococr"]
evaluate.main(student_cfg, os.path.join(work, "student", "final"), all_tasks, None, 4,
              os.path.join(work, "student"), items_by_task=eval_items)
summary = json.load(open(os.path.join(work, "student", "eval", "summary.json")))
print("eval summary:", summary)
assert set(summary) == set(all_tasks)
import significance  # noqa: E402

assert len(significance.per_sample(work, "student", "chartqa")) == len(eval_items["chartqa"])
assert len(significance.per_sample(work, "student", "dococr")) == len(eval_items["dococr"])
eff = summary["dococr"]["efficiency"]
assert eff["avg_output_tokens"] > 0 and eff["latency_ms_per_sample"] > 0, eff
import score_table  # noqa: E402

score_table.main(["student", "student"], all_tasks, work)
pope = json.load(open(os.path.join(work, "student", "eval", "pope.json")))["details"]
assert set(pope) == {"random", "popular", "average"}, pope

# Pixel-unshuffle LDP-v2: its warm start must equal the avgpool path exactly; then train (with KD) and eval it.
from mobilevlm.projector import LDPv2Projector  # noqa: E402

orig = torch.nn.Module()
orig.linear = torch.nn.Linear(32, 64)
feats = torch.randn(2, 64, 32)
p_avg, p_un = LDPv2Projector(32, 64, 16), LDPv2Projector(32, 64, 16, "unshuffle", in_tokens=64)
p_avg.warm_start(orig)
p_un.warm_start(orig)
diff = (p_avg(feats) - p_un(feats)).abs().max().item()
print("unshuffle vs avgpool warm start max diff:", diff)
assert diff < 1e-5, diff
# MLP branch (zero-initialised last layer): identical to plain LDP-v2 at step 0.
p_mlp = LDPv2Projector(32, 64, 16, mlp=True)
p_mlp.warm_start(orig)
diff = (p_avg(feats) - p_mlp(feats)).abs().max().item()
print("mlp vs plain warm start max diff:", diff)
assert diff < 1e-6, diff
mlp_cfg = dict(copy.deepcopy(student_cfg), projector_mlp=True, output_dir=os.path.join(work, "mlp"))
mlp_cfg["train"].update(max_steps=6)
train.main(mlp_cfg, items)
w = load_file(os.path.join(work, "mlp", "final", "adapter_model.safetensors"))
last = [v for k, v in w.items() if "mlp.2.weight" in k]
assert last and last[0].any(), "MLP branch did not train"
evaluate.main(mlp_cfg, os.path.join(work, "mlp", "final"), ["textvqa"], None, 4,
              os.path.join(work, "mlp"), items_by_task={"textvqa": eval_items["textvqa"]})
print("mlp branch OK")
unshuf_cfg = dict(copy.deepcopy(student_cfg), downsample="unshuffle", output_dir=os.path.join(work, "unshuffle"))
unshuf_cfg["train"]["max_steps"] = 2
train.main(unshuf_cfg, items)
evaluate.main(unshuf_cfg, os.path.join(work, "unshuffle", "final"), ["textvqa"], None, 4,
              os.path.join(work, "unshuffle"), items_by_task={"textvqa": eval_items["textvqa"]})

if torch.cuda.is_available():
    import bench_speed

    for cfg in (teacher_cfg, student_cfg):
        for bs in (1, 4):
            print(bench_speed.bench(cfg, torch.float16, warmup=1, runs=3, decode_tokens=4, batch_size=bs))
print("PIPELINE OK")
