#!/usr/bin/env bash
# Round 3, run inside tmux from the repo root:  bash scripts/run_round3.sh
#   1. full eval of F, G, C-rand, D2-rand
#   2. KD diagnosis of F and G (vs the teacher, same 1000 samples as C / D2)
#   3. train + eval the 576-token LDP-v2 (token-budget sweep)
#   4. speed benchmark of every architecture
# Stops at the first failure; finished evals are skipped when re-run.
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p logs

evaluate() {  # $1 = experiment name
    if [ -f "outputs/$1/eval/summary.json" ] && [ "$(grep -c score "outputs/$1/eval/summary.json")" -eq 3 ]; then
        echo "== skip eval $1 (done)"; return
    fi
    accelerate launch --num_processes 2 evaluate.py "configs/$1.yaml" --ckpt "outputs/$1/final" --batch_size 8 \
        2>&1 | tee "logs/eval_$1.log"
}

for e in f_ldpv2_unshuffle g_unshuffle_fullkd c_ldpv2_randinit d2_randinit_fullkd; do
    evaluate "$e"
done

python diagnose_kd.py --n 1000 --out outputs/diagnose_kd_fg.json \
    configs/f_ldpv2_unshuffle.yaml:outputs/f_ldpv2_unshuffle/final \
    configs/g_unshuffle_fullkd.yaml:outputs/g_unshuffle_fullkd/final 2>&1 | tee logs/diagnose_fg.log

if [ ! -f outputs/c_ldpv2_576/final/train_done.json ]; then
    accelerate launch --num_processes 2 train.py configs/c_ldpv2_576.yaml 2>&1 | tee logs/train_c_ldpv2_576.log
fi
evaluate c_ldpv2_576

python bench_speed.py configs/a_224.yaml configs/c_ldpv2.yaml configs/f_ldpv2_unshuffle.yaml \
    configs/c_ldpv2_576.yaml configs/b_448.yaml --out outputs/bench_speed_all.json 2>&1 | tee logs/bench.log

for d in outputs/*/eval/summary.json; do echo "$d"; grep score "$d"; done | tee logs/all_scores.txt
echo "ROUND 3 DONE"
