#!/usr/bin/env bash
# Round 9: is "KD protects held-out ability" real? Eval only, no training (~6 h), inside tmux:  bash scripts/run_round9.sh
#   1. untouched pt-224 / pt-448 on the held-out tasks: what did fine-tuning without KD cost?
#   2. OK-VQA (second held-out general benchmark) on every main model
#   3. held-out tasks for the 10%-data models: does less fine-tuning forget less?
#   4. significance + answer-format diagnostics -> logs/
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p logs
HELD="gqa chartqa okvqa"

has_task() {
    python -c "import json,sys; d=json.load(open('$1/eval/summary.json')); sys.exit(0 if '$2' in d else 1)" \
        2>/dev/null
}

evaluate() {  # $1 = experiment, $2 = batch size, rest = tasks
    local name=$1 bs=$2 todo=(); shift 2
    for t in "$@"; do has_task "outputs/$name" "$t" || todo+=("$t"); done
    if [ ${#todo[@]} -eq 0 ]; then echo "== skip eval $name (done)"; return; fi
    accelerate launch --num_processes 2 evaluate.py "configs/$name.yaml" --ckpt "outputs/$name/final" \
        --batch_size "$bs" --tasks "${todo[@]}" 2>&1 | tee "logs/eval_${name}_$(IFS=_; echo "${todo[*]}").log"
}

zero_shot() {  # $1 = config, $2 = out dir, $3 = batch size, rest = tasks
    local cfg=$1 out=$2 bs=$3 todo=(); shift 3
    for t in "$@"; do has_task "$out" "$t" || todo+=("$t"); done
    if [ ${#todo[@]} -eq 0 ]; then echo "== skip zero-shot $out (done)"; return; fi
    accelerate launch --num_processes 2 evaluate.py "configs/$cfg.yaml" --zero_shot --out "$out" \
        --batch_size "$bs" --tasks "${todo[@]}" 2>&1 | tee "logs/eval_$(basename "$out").log"
}

zero_shot b_448 outputs/pt448_zeroshot 4 $HELD
zero_shot a_224 outputs/pt224_zeroshot 8 $HELD
zero_shot teacher_mix448 outputs/mix448_zeroshot 4 okvqa

for e in c_ldpv2 d2_ldpv2_fullkd d3_ldpv2_mixkd a_224 a_224_fullkd a_224_mixkd b_448; do
    case $e in b_448) bs=4 ;; *) bs=8 ;; esac
    evaluate "$e" "$bs" okvqa
done
for e in c10_ldpv2 d2_10_fullkd d3_10_mixkd; do evaluate "$e" 8 $HELD; done

python significance.py --tasks textvqa docvqa coco pope $HELD 2>&1 | grep -v PTBTokenizer | tee logs/significance.txt
{
    python compare_preds.py gqa pt448_zeroshot c_ldpv2 d2_ldpv2_fullkd d3_ldpv2_mixkd
    python compare_preds.py gqa pt224_zeroshot a_224 a_224_mixkd
    python compare_preds.py okvqa c_ldpv2 d3_ldpv2_mixkd
} 2>&1 | tee logs/compare_preds.txt
python - <<'PY' 2>&1 | tee logs/score_table.txt
import json, os
ms = ["mix448_zeroshot", "pt448_zeroshot", "pt224_zeroshot", "b_448", "c_ldpv2", "d2_ldpv2_fullkd", "d3_ldpv2_mixkd",
      "a_224", "a_224_fullkd", "a_224_mixkd", "c10_ldpv2", "d2_10_fullkd", "d3_10_mixkd"]
ts = ["textvqa", "docvqa", "coco", "pope", "chartqa", "gqa", "okvqa"]
print("model".ljust(18), *[t.rjust(8) for t in ts])
for m in ms:
    p = f"outputs/{m}/eval/summary.json"
    d = json.load(open(p)) if os.path.exists(p) else {}
    print(m.ljust(18), *[(f"{d[t]['score']:.2f}" if t in d else "-").rjust(8) for t in ts])
PY
echo "ROUND 9 DONE"
