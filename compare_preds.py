"""Why do two models differ on a task? Answer-format stats + sample disagreements (CPU only, reads eval jsons).

    python compare_preds.py gqa c_ldpv2 d3_ldpv2_mixkd
"""
import argparse
import collections
import json
import os
import random

from mobilevlm.data import build_eval_items
from significance import per_sample

# TextVQA/DocVQA annotators' "can't answer" labels; a model trained on them may answer other tasks with them.
REFUSALS = ("answering does not require", "unanswerable")


def is_refusal(answer):
    return any(r in answer.lower() for r in REFUSALS)


def main(task, names, root, n_show):
    preds = {n: {p["uid"]: p for p in json.load(open(os.path.join(root, n, "eval", f"{task}.json")))["predictions"]}
             for n in names}
    scores = {n: per_sample(root, n, task) for n in names}
    uids = sorted(set.intersection(*(set(p) for p in preds.values())))
    for n in names:
        ans = [preds[n][u]["pred"] for u in uids]
        words = [len(a.split()) for a in ans]
        print(f"== {n}: score {sum(scores[n][u] for u in uids) / len(uids):.2f}  "
              f"mean words {sum(words) / len(words):.2f}  >2 words {100 * sum(w > 2 for w in words) / len(words):.1f}%  "
              f"empty {100 * sum(not a for a in ans) / len(ans):.1f}%  refusals {100 * sum(map(is_refusal, ans)) / len(ans):.1f}%")
        print("   top answers:", collections.Counter(a.lower() for a in ans).most_common(12))
    # Score where no model refused: separates "forgot the answer format" from "cannot answer".
    clean = [u for u in uids if not any(is_refusal(preds[n][u]["pred"]) for n in names)]
    print(f"\nno model refused on {len(clean)} of {len(uids)}; scores there:",
          {n: round(sum(scores[n][u] for u in clean) / max(len(clean), 1), 2) for n in names})
    questions = {it["uid"]: it["prompt"] for it in build_eval_items(task)}
    a, b = names[0], names[-1]
    gold = collections.Counter(preds[a][u]["refs"][0].lower() for u in uids) if task in ("gqa", "chartqa") else None
    if gold:
        print("   gold top answers:", gold.most_common(12))
    win = [u for u in uids if scores[b][u] > scores[a][u]]
    lose = [u for u in uids if scores[b][u] < scores[a][u]]
    print(f"\n{b} better on {len(win)}, worse on {len(lose)} of {len(uids)}")
    rng = random.Random(0)
    for label, group in (("better", win), ("worse", lose)):
        print(f"\n-- {b} {label} (random {n_show}):")
        for u in rng.sample(group, min(n_show, len(group))):
            p = preds[a][u]
            print(f"  Q: {questions.get(u, u)[10:]!r}  gold={p['refs'][:3]}  {a}={p['pred']!r}  {b}={preds[b][u]['pred']!r}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("names", nargs="+", help="first = baseline, last = compared model")
    ap.add_argument("--root", default="outputs")
    ap.add_argument("--n", type=int, default=12)
    args = ap.parse_args()
    main(args.task, args.names, args.root, args.n)
