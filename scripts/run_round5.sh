#!/usr/bin/env bash
# Round 5, run inside tmux from the repo root:  bash scripts/run_round5.sh
#   1. speed / memory at batch 1, 8, 16, 32 (A, C, C576, B)                     ~30 min
#   2. POPE on the existing models (results while step 3 trains)                ~3-4 h
#   3. train + eval the self-distilled 448 (B-selfKD), incl. POPE                ~14 h
#   4. CHAIR on every model's saved COCO captions (CPU), significance tests
# Stops at the first failure; finished steps are skipped when re-run.
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p logs

has_task() {  # $1 = experiment, $2 = task: already in its eval summary?
    python -c "import json,sys; d=json.load(open('outputs/$1/eval/summary.json')); sys.exit(0 if '$2' in d else 1)" \
        2>/dev/null
}

evaluate() {  # $1 = experiment, $2 = batch size, rest = tasks
    local name=$1 bs=$2; shift 2
    local todo=()
    for t in "$@"; do has_task "$name" "$t" || todo+=("$t"); done
    if [ ${#todo[@]} -eq 0 ]; then echo "== skip eval $name $* (done)"; return; fi
    accelerate launch --num_processes 2 evaluate.py "configs/$name.yaml" --ckpt "outputs/$name/final" \
        --batch_size "$bs" --tasks "${todo[@]}" 2>&1 | tee "logs/eval_${name}_$(IFS=_; echo "${todo[*]}").log"
}

if [ ! -f outputs/bench_batch.json ]; then
    python bench_speed.py configs/a_224.yaml configs/c_ldpv2.yaml configs/c_ldpv2_576.yaml configs/b_448.yaml \
        --batch_sizes 1 8 16 32 --out outputs/bench_batch.json 2>&1 | tee logs/bench_batch.log
fi

for e in b_448 c_ldpv2 d2_ldpv2_fullkd a_224 a_224_fullkd; do
    case $e in b_448) bs=4 ;; *) bs=8 ;; esac
    evaluate "$e" "$bs" pope
done

if [ ! -f outputs/b_448_selfkd/final/train_done.json ]; then
    accelerate launch --num_processes 2 train.py configs/b_448_selfkd.yaml 2>&1 | tee logs/train_b_448_selfkd.log
fi
evaluate b_448_selfkd 4 textvqa docvqa coco pope

python chair.py --all 2>&1 | tee logs/chair.txt \
    || echo "== CHAIR failed (annotations not found?): rerun  python chair.py --all --ann_dir <COCO annotations dir>"
python significance.py --tasks textvqa docvqa coco pope 2>&1 | grep -v PTBTokenizer | tee logs/significance.txt
for d in outputs/*/eval/summary.json; do echo "$d"; grep score "$d"; done | tee logs/all_scores.txt
echo "ROUND 5 DONE"
