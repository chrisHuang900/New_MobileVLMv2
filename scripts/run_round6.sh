#!/usr/bin/env bash
# Round 6 (runs while the report is being written), inside tmux from the repo root:  bash scripts/run_round6.sh
#   SigLIP LoRA: let the vision encoder adapt so detail survives LDP-v2's pooling.
#   1. C-vis   (448 + LDP-v2 + SigLIP LoRA)        ~7 h + eval
#   2. A-vis   (224 + SigLIP LoRA, fair baseline)  ~5 h + eval
#   3. D2-vis  (C-vis + KD)                         ~7 h + eval
#   then CHAIR + significance for everything. Stops at the first failure; re-running skips finished steps.
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p logs

has_task() {
    python -c "import json,sys; d=json.load(open('outputs/$1/eval/summary.json')); sys.exit(0 if '$2' in d else 1)" \
        2>/dev/null
}

train_and_eval() {  # $1 = experiment, $2 = eval batch size
    local name=$1 bs=$2 todo=()
    if [ ! -f "outputs/$name/final/train_done.json" ]; then
        accelerate launch --num_processes 2 train.py "configs/$name.yaml" 2>&1 | tee "logs/train_$name.log"
    fi
    for t in textvqa docvqa coco pope; do has_task "$name" "$t" || todo+=("$t"); done
    if [ ${#todo[@]} -eq 0 ]; then echo "== skip eval $name (done)"; return; fi
    accelerate launch --num_processes 2 evaluate.py "configs/$name.yaml" --ckpt "outputs/$name/final" \
        --batch_size "$bs" --tasks "${todo[@]}" 2>&1 | tee "logs/eval_$name.log"
}

train_and_eval c_ldpv2_vislora 8
train_and_eval a_224_vislora 8
train_and_eval d2_vislora_fullkd 8

python chair.py --all 2>&1 | tee logs/chair.txt \
    || echo "== CHAIR failed: rerun  python chair.py --all --ann_dir <COCO annotations dir>"
python significance.py --tasks textvqa docvqa coco pope 2>&1 | grep -v PTBTokenizer | tee logs/significance.txt
for d in outputs/*/eval/summary.json; do echo "$d"; grep score "$d"; done | tee logs/all_scores.txt
echo "ROUND 6 DONE"
