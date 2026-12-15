#!/usr/bin/env bash
# Round 4, run inside tmux from the repo root:  bash scripts/run_round4.sh
#   1. train + eval A-KD (224 student distilled from B) -> completes {224, 448+LDP-v2} x {CE, KD}
#   2. train + eval E2 (C trained one more epoch, CE only) -> is training amount the bottleneck?
#   3. paired bootstrap significance tests for all comparisons
# Stops at the first failure; finished training / evals are skipped when re-run.
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p logs

train_and_eval() {  # $1 = experiment name
    if [ ! -f "outputs/$1/final/train_done.json" ]; then
        accelerate launch --num_processes 2 train.py "configs/$1.yaml" 2>&1 | tee "logs/train_$1.log"
    fi
    if [ -f "outputs/$1/eval/summary.json" ] && [ "$(grep -c score "outputs/$1/eval/summary.json")" -eq 3 ]; then
        echo "== skip eval $1 (done)"; return
    fi
    accelerate launch --num_processes 2 evaluate.py "configs/$1.yaml" --ckpt "outputs/$1/final" --batch_size 8 \
        2>&1 | tee "logs/eval_$1.log"
}

train_and_eval a_224_fullkd
train_and_eval e2_c_then_ce

python significance.py 2>&1 | tee logs/significance.txt
for d in outputs/*/eval/summary.json; do echo "$d"; grep score "$d"; done | tee logs/all_scores.txt
echo "ROUND 4 DONE"
