#!/usr/bin/env bash
# Round 8: make KD matter, inside tmux from the repo root:  bash scripts/run_round8.sh
#   1. extract targets from a strong teacher (Google's mix-448, no training)           ~4 h
#   2. D3 = LDP-v2 + mix-teacher KD, A-mixKD = 224 + mix-teacher KD                     ~14 h incl. eval
#   3. held-out benchmarks ChartQA + GQA on the main models                             ~3 h
#   4. low data (10%): C10, D2-10, D3-10                                                ~5 h  (last: cut it if time runs out)
# Ordered by priority. Stops at the first failure; re-running skips finished steps.
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p logs
ALL="textvqa docvqa coco pope chartqa gqa"

has_task() {
    python -c "import json,sys; d=json.load(open('$1/eval/summary.json')); sys.exit(0 if '$2' in d else 1)" \
        2>/dev/null
}

train() {
    if [ ! -f "outputs/$1/final/train_done.json" ]; then
        accelerate launch --num_processes 2 train.py "configs/$1.yaml" 2>&1 | tee "logs/train_$1.log"
    fi
}

evaluate() {  # $1 = experiment, $2 = batch size, rest = tasks
    local name=$1 bs=$2 todo=(); shift 2
    for t in "$@"; do has_task "outputs/$name" "$t" || todo+=("$t"); done
    if [ ${#todo[@]} -eq 0 ]; then echo "== skip eval $name (done)"; return; fi
    accelerate launch --num_processes 2 evaluate.py "configs/$name.yaml" --ckpt "outputs/$name/final" \
        --batch_size "$bs" --tasks "${todo[@]}" 2>&1 | tee "logs/eval_${name}_$(IFS=_; echo "${todo[*]}").log"
}

# 1. Skips samples already extracted, so re-running only costs the model load.
accelerate launch --num_processes 2 extract_teacher.py configs/teacher_mix448.yaml --out outputs/teacher_mix448 \
    --batch_size 8 2>&1 | tee -a logs/extract_mix448.log

# 2.
train d3_ldpv2_mixkd
evaluate d3_ldpv2_mixkd 8 $ALL
train a_224_mixkd
evaluate a_224_mixkd 8 $ALL

# 3. Held-out benchmarks for the models already trained, plus the teacher itself as a reference.
for e in c_ldpv2 d2_ldpv2_fullkd a_224 a_224_fullkd b_448; do
    case $e in b_448) bs=4 ;; *) bs=8 ;; esac
    evaluate "$e" "$bs" chartqa gqa
done
todo=(); for t in chartqa gqa pope; do has_task outputs/mix448_zeroshot "$t" || todo+=("$t"); done
if [ ${#todo[@]} -gt 0 ]; then
    accelerate launch --num_processes 2 evaluate.py configs/teacher_mix448.yaml --zero_shot --batch_size 4 \
        --tasks "${todo[@]}" 2>&1 | tee logs/eval_mix448_zeroshot.log
fi

# 4.
for e in c10_ldpv2 d2_10_fullkd d3_10_mixkd; do
    train "$e"
    evaluate "$e" 8 textvqa docvqa
done

python significance.py --tasks $ALL 2>&1 | grep -v PTBTokenizer | tee logs/significance.txt
for d in outputs/*/eval/summary.json; do echo "$d"; grep score "$d"; done | tee logs/all_scores.txt
echo "ROUND 8 DONE"
