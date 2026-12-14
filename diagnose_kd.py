"""How close is each trained model to the teacher on the same training samples?

Answers "is KD doing anything?": if D2 is much closer to the teacher than C, the KD code works and the
student does imitate the teacher; the teacher itself (B) must come out ~identical to its own targets.

    python diagnose_kd.py --teacher_dir outputs/teacher_b448 --n 1000 \
        configs/b_448.yaml:outputs/b_448/final \
        configs/c_ldpv2.yaml:outputs/c_ldpv2/final \
        configs/d2_ldpv2_fullkd.yaml:outputs/d2_ldpv2_fullkd/final

Per model: ce, kd_logit (KL to teacher top-64, T=2), hidden cosine distance per stored layer,
top-1 agreement with the teacher, top-1 accuracy against the label.
"""
import argparse
import json
import os

import torch
from torch.utils.data import DataLoader

from mobilevlm.config import load_config
from mobilevlm.data import VLDataset, build_train_items, make_train_collate
from mobilevlm.losses import topk_kl_loss
from mobilevlm.model import VLMWithLoss, load_trained


@torch.no_grad()
def diagnose(cfg, ckpt, teacher_dir, n, batch_size, device, items=None):
    with open(os.path.join(teacher_dir, "meta.json")) as f:
        meta = json.load(f)
    assert meta["data"] == cfg["data"], "model was trained on different samples than the teacher targets"
    layers = meta["hidden_layers"]
    model, processor = load_trained(cfg, ckpt, merge=True)
    model.to(device).eval()
    runner = VLMWithLoss(model, model.config.image_token_id)
    items = (items if items is not None else build_train_items(cfg["data"]))[:n]
    dl = DataLoader(VLDataset(items), batch_size=batch_size, num_workers=4,
                    collate_fn=make_train_collate(processor, teacher_dir, list(range(len(layers)))))

    tot = dict(ce=0.0, kd_logit=0.0, agree=0.0, acc=0.0, ans=0, txt=0)
    hid = torch.zeros(len(layers))
    for batch in dl:
        batch.pop("uids")
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            logits, targets, hidden = runner.run(batch, layers)
        logits = logits.float()
        n_ans, n_txt = logits.shape[0], hidden.shape[1]
        tot["ce"] += torch.nn.functional.cross_entropy(logits, targets, reduction="sum").item()
        tot["kd_logit"] += topk_kl_loss(logits, batch["t_topk_val"], batch["t_topk_idx"], 2.0).item() * n_ans
        pred = logits.argmax(-1)
        tot["agree"] += (pred == batch["t_topk_idx"][:, 0].long()).sum().item()
        tot["acc"] += (pred == targets).sum().item()
        cos = torch.nn.functional.cosine_similarity(hidden.float(), batch["t_hidden"].float(), dim=-1)  # [L, N]
        hid += (1 - cos).sum(1).cpu()
        tot["ans"] += n_ans
        tot["txt"] += n_txt
    return {
        "ckpt": ckpt, "samples": len(items), "answer_tokens": tot["ans"],
        "ce": tot["ce"] / tot["ans"], "kd_logit": tot["kd_logit"] / tot["ans"],
        "top1_agree_with_teacher": tot["agree"] / tot["ans"], "top1_acc": tot["acc"] / tot["ans"],
        "hidden_cos_dist": {f"layer{l}": (h / tot["txt"]).item() for l, h in zip(layers, hid)},
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="config.yaml:checkpoint_dir pairs")
    ap.add_argument("--teacher_dir", default="outputs/teacher_b448")
    ap.add_argument("--n", type=int, default=1000, help="first N training samples (same for every model)")
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--out", default="outputs/diagnose_kd.json")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for run in args.runs:
        cfg_path, ckpt = run.split(":", 1)
        rows.append(diagnose(load_config(cfg_path), ckpt, args.teacher_dir, args.n, args.batch_size, device))
        print(json.dumps(rows[-1]), flush=True)
        torch.cuda.empty_cache()
    with open(args.out, "w") as f:
        json.dump(rows, f, indent=2)
