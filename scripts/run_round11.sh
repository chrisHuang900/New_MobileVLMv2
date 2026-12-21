#!/usr/bin/env bash
# Round 11, LDP-v2 with the paper's two-layer MLP, inside tmux from the repo root:  bash scripts/run_round11.sh
#   1. M    = C + MLP branch, train + eval            ~7.5 h
#   2. M-KD = D3 + MLP branch (mix teacher), + eval   ~8 h
# Run after round 10 (both need both GPUs). Re-running skips finished steps.
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p logs
TASKS="textvqa docvqa chartqa gqa"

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

train_and_eval m_ldpv2_mlp
train_and_eval m_ldpv2_mlp_mixkd

python significance.py c_ldpv2:m_ldpv2_mlp m_ldpv2_mlp:m_ldpv2_mlp_mixkd d3_ldpv2_mixkd:m_ldpv2_mlp_mixkd \
    --tasks $TASKS --out outputs/significance_round11.json 2>&1 | tee logs/significance_round11.txt
python - <<'PY' 2>&1 | tee logs/score_table_round11.txt
import json
for m in ["b_448", "c_ldpv2", "d3_ldpv2_mixkd", "m_ldpv2_mlp", "m_ldpv2_mlp_mixkd", "a_224"]:
    d = json.load(open(f"outputs/{m}/eval/summary.json"))
    print(m.ljust(20), *[f"{d[t]['score']:8.2f}" if t in d else "       -" for t in ("textvqa", "docvqa", "chartqa", "gqa")])
PY
echo "ROUND 11 DONE"
