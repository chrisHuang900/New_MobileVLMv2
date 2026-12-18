#!/usr/bin/env bash
# Round 7, two-stage training as in MobileVLM V2, inside tmux from the repo root:  bash scripts/run_round7.sh
#   Stage 1: LLM frozen, only LDP-v2 trains (COCO captions, projector lr 1e-3)   ~2.5 h each
#   Stage 2: LoRA + projector, same data/settings as C                           ~6 h + eval each
#   H = random-init LDP-v2 (the paper's setting, vs C-rand)   I = warm-started LDP-v2 (vs C)
# Stops at the first failure; re-running skips finished steps.
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p logs

has_task() {
    python -c "import json,sys; d=json.load(open('outputs/$1/eval/summary.json')); sys.exit(0 if '$2' in d else 1)" \
        2>/dev/null
}

train() {
    if [ ! -f "outputs/$1/final/train_done.json" ]; then
        accelerate launch --num_processes 2 train.py "configs/$1.yaml" 2>&1 | tee "logs/train_$1.log"
    fi
}

evaluate() {  # $1 = experiment, rest = tasks
    local name=$1 todo=(); shift
    for t in "$@"; do has_task "$name" "$t" || todo+=("$t"); done
    if [ ${#todo[@]} -eq 0 ]; then echo "== skip eval $name (done)"; return; fi
    accelerate launch --num_processes 2 evaluate.py "configs/$name.yaml" --ckpt "outputs/$name/final" \
        --batch_size 8 --tasks "${todo[@]}" 2>&1 | tee "logs/eval_${name}_$(IFS=_; echo "${todo[*]}").log"
}

train h1_randinit_align
evaluate h1_randinit_align textvqa docvqa coco   # how far projector-only alignment gets on its own
train h2_randinit_twostage
evaluate h2_randinit_twostage textvqa docvqa coco pope
evaluate c_ldpv2_randinit pope                   # one-stage baseline for H2

train i1_warm_align
train i2_warm_twostage
evaluate i2_warm_twostage textvqa docvqa coco pope

python significance.py --tasks textvqa docvqa coco pope 2>&1 | grep -v PTBTokenizer | tee logs/significance.txt
for d in outputs/*/eval/summary.json; do echo "$d"; grep score "$d"; done | tee logs/all_scores.txt
echo "ROUND 7 DONE"
