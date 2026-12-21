#!/usr/bin/env bash
# Round 10, dense reading supervision, inside tmux from the repo root:  bash scripts/run_round10.sh
#   1. mix-448 targets for the ~10k DocVQA OCR pages (the 114k existing ones are skipped)   ~1 h
#   2. J = C + OCR task, train + eval                                                         ~7.5 h
#   3. K = J + mix-teacher KD, train + eval                                                   ~8 h
# Eval is TextVQA / DocVQA / ChartQA only, to finish before the deadline. Re-running skips finished steps.
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p logs
TASKS="textvqa docvqa chartqa"

has_task() {
    python -c "import json,sys; d=json.load(open('outputs/$1/eval/summary.json')); sys.exit(0 if '$2' in d else 1)" \
        2>/dev/null
}

train_and_eval() {
    local name=$1 todo=()
    if [ ! -f "outputs/$name/final/train_done.json" ]; then
        accelerate launch --num_processes 2 train.py "configs/$name.yaml" 2>&1 | tee "logs/train_$name.log"
    fi
    for t in $TASKS; do has_task "$name" "$t" || todo+=("$t"); done
    if [ ${#todo[@]} -eq 0 ]; then echo "== skip eval $name (done)"; return; fi
    accelerate launch --num_processes 2 evaluate.py "configs/$name.yaml" --ckpt "outputs/$name/final" \
        --batch_size 8 --tasks "${todo[@]}" 2>&1 | tee "logs/eval_$name.log"
}

if [ ! -f outputs/teacher_mix448/ocr_done ]; then
    accelerate launch --num_processes 2 extract_teacher.py configs/teacher_mix448_ocr.yaml \
        --out outputs/teacher_mix448 --batch_size 8 2>&1 | tee -a logs/extract_mix448_ocr.log
    n=$(ls outputs/teacher_mix448/dococr | grep -c '\.pt$')
    echo "OCR targets: $n"
    [ "$n" -gt 9000 ] && touch outputs/teacher_mix448/ocr_done
fi

train_and_eval j_ldpv2_ocr
[ "${SKIP_K:-0}" = 1 ] || train_and_eval k_ldpv2_ocr_mixkd   # SKIP_K=1: J only (K can be run later)

python significance.py c_ldpv2:j_ldpv2_ocr j_ldpv2_ocr:k_ldpv2_ocr_mixkd d3_ldpv2_mixkd:k_ldpv2_ocr_mixkd \
    c_ldpv2:k_ldpv2_ocr_mixkd --tasks $TASKS --out outputs/significance_round10.json 2>&1 \
    | tee logs/significance_round10.txt
python - <<'PY' 2>&1 | tee logs/score_table_round10.txt
import json
for m in ["b_448", "c_ldpv2", "d2_ldpv2_fullkd", "d3_ldpv2_mixkd", "j_ldpv2_ocr", "k_ldpv2_ocr_mixkd", "a_224"]:
    try:
        d = json.load(open(f"outputs/{m}/eval/summary.json"))
    except FileNotFoundError:
        continue
    print(m.ljust(20), *[f"{d[t]['score']:8.2f}" if t in d else "       -" for t in ("textvqa", "docvqa", "chartqa")])
PY
echo "ROUND 10 DONE"
