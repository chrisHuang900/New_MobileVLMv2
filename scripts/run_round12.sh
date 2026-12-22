#!/usr/bin/env bash
# Round 12: the 2x2 {224, 448+LDP-v2 with MLP} x {CE, mix-teacher KD}, inside tmux:  bash scripts/run_round12.sh
#   1. train M-KD, eval TextVQA / DocVQA / ChartQA / GQA (full, same as M)                ~9 h
#   2. long-output test: OCR of 500 DocVQA val pages (ROUGE-L / BLEU-4 / CER), 7 models,
#      which also records peak VRAM / latency / tokens per s / output length per model      ~1 h
#   3. COCO / POPE / OK-VQA on 1,000 evenly spread items for M and M-KD                     ~1 h
#   4. bench_speed for M (the MLP adds 8M parameters), significance, tables -> logs/        ~0.5 h
# Ordered by priority. Re-running after a crash skips finished steps (training resumes every 200 steps).
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p logs

has_task() {
    python -c "import json,sys; d=json.load(open('outputs/$1/eval/summary.json')); sys.exit(0 if '$2' in d else 1)" \
        2>/dev/null
}

evaluate() {  # $1 = experiment, $2 = batch size, $3 = subset size (0 = all), rest = tasks
    local name=$1 bs=$2 sub=$3 todo=(); shift 3
    for t in "$@"; do has_task "$name" "$t" || todo+=("$t"); done
    if [ ${#todo[@]} -eq 0 ]; then echo "== skip eval $name $* (done)"; return; fi
    local extra=(); [ "$sub" -gt 0 ] && extra=(--subset "$sub")
    accelerate launch --num_processes 2 evaluate.py "configs/$name.yaml" --ckpt "outputs/$name/final" \
        --batch_size "$bs" "${extra[@]}" --tasks "${todo[@]}" 2>&1 | tee "logs/eval_${name}_$(IFS=_; echo "${todo[*]}").log"
}

# 1.
if [ ! -f outputs/m_ldpv2_mlp_mixkd/final/train_done.json ]; then
    accelerate launch --num_processes 2 train.py configs/m_ldpv2_mlp_mixkd.yaml 2>&1 | tee -a logs/train_m_ldpv2_mlp_mixkd.log
fi
evaluate m_ldpv2_mlp_mixkd 8 0 textvqa docvqa chartqa gqa

# 2.
for e in m_ldpv2_mlp m_ldpv2_mlp_mixkd a_224 a_224_mixkd c_ldpv2 d3_ldpv2_mixkd b_448; do
    case $e in b_448) bs=4 ;; *) bs=8 ;; esac
    evaluate "$e" "$bs" 0 dococr
done

# 3.
for e in m_ldpv2_mlp m_ldpv2_mlp_mixkd; do evaluate "$e" 8 1000 coco pope okvqa; done

# 4.
[ -f outputs/bench_mlp.json ] || python bench_speed.py configs/a_224.yaml configs/c_ldpv2.yaml configs/m_ldpv2_mlp.yaml \
    --batch_sizes 1 8 --out outputs/bench_mlp.json 2>&1 | tee logs/bench_mlp.log
ALL="textvqa docvqa chartqa gqa coco pope okvqa dococr"
python significance.py a_224:a_224_mixkd m_ldpv2_mlp:m_ldpv2_mlp_mixkd a_224_mixkd:m_ldpv2_mlp_mixkd a_224:m_ldpv2_mlp \
    c_ldpv2:m_ldpv2_mlp d3_ldpv2_mixkd:m_ldpv2_mlp_mixkd --tasks $ALL --out outputs/significance_round12.json 2>&1 \
    | grep -v -e PTBTokenizer -e skip | tee logs/significance_round12.txt
python score_table.py a_224 a_224_mixkd c_ldpv2 d3_ldpv2_mixkd m_ldpv2_mlp m_ldpv2_mlp_mixkd b_448 --tasks $ALL \
    2>&1 | grep -v PTBTokenizer | tee logs/score_table_round12.txt
echo "ROUND 12 DONE"
