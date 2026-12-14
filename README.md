# New_MobileVLMv2

用 MobileVLM V2 的 **LDP-v2** 把 PaliGemma2-3B 在 448 解析度下的 1024 個視覺 token 壓到 256，
再用 **知識蒸餾（logit KD + hidden-state KD）** 從未壓縮的 448 模型補回精度。

## 實驗

| 代號 | config | 模型 | 視覺 token | 角色 |
|---|---|---|---|---|
| A | `a_224.yaml` | pt-224 + LoRA | 256 | 同成本對照（要贏它） |
| B | `b_448.yaml` | pt-448 + LoRA | 1024 | 上界 + 教師 |
| C | `c_ldpv2.yaml` | pt-448 + LDP-v2 + LoRA | 256 | 只壓縮，無 KD |
| D1 | `d1_ldpv2_logitkd.yaml` | C + logit KD | 256 | 消融 |
| D2 | `d2_ldpv2_fullkd.yaml` | C + logit KD + hidden KD | 256 | **Ours** |
| (消融) | `c_ldpv2_randinit.yaml` | C，但 LDP-v2 隨機初始化 | 256 | 暖啟動的貢獻 |

所有實驗共用 `configs/common.yaml`（資料、LoRA、batch、LR），各檔只覆寫自己不同的地方。
每個 config 都從原廠 `pt` checkpoint 起跑、同資料同步數，D 只多了來自 B 的 KD。

## 程式結構

```
mobilevlm/projector.py   LDP-v2（原廠 projector 暖啟動 + 2x2 avgpool + 零初始化 PEG）
mobilevlm/model.py       換 projector、改 image token 數、掛 LoRA、loss（不自訂 PaliGemma forward）
mobilevlm/data.py        TextVQA / DocVQA / COCO、prompt、collate、教師資料對齊
mobilevlm/losses.py      top-k KL、hidden cosine
mobilevlm/metrics.py     VQA accuracy、ANLS、CIDEr
train.py                 所有實驗共用的訓練腳本（DDP、fp16 AMP、TensorBoard、可續訓）
extract_teacher.py       B 離線抽 top-64 logits + 4 層 hidden state
evaluate.py              生成 + 評分
bench_speed.py           TTFT、KV cache、decode 速度
tests/test_pipeline.py   迷你隨機模型跑完整流程（筆電即可）
```

## 0. 環境（RTX 6000 訓練機）

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
hf auth login                # PaliGemma2 是 gated model（pt-224、pt-448、mix-448 都要各自同意授權）
python -c "import torch; print(torch.cuda.get_arch_list())"   # 要包含 sm_75
```

先跑一次迷你流程測試，確認環境沒問題（約 1 分鐘）：

```bash
python tests/test_pipeline.py /tmp/e2e_check          # 最後印出 PIPELINE OK
```

## 1. 資料

- TextVQA、DocVQA：第一次執行時由 `datasets` 自動從 HF 下載（`lmms-lab-encoder/textvqa`、`pixparse/docvqa-single-page-questions`）。
- COCO：Karpathy split 標註會自動下載，圖片要自己下載（約 19GB）：

```bash
bash scripts/download_coco.sh /data/coco
```

下載到別的路徑的話，要改 `configs/common.yaml` 的 `data.coco_root`。

## 2. 煙霧測試（先做，決定 batch 與時間）

```bash
accelerate launch --num_processes 2 train.py configs/b_448.yaml --max_steps 20 --output_dir outputs/smoke_b448
```

要看的東西（log 每 10 步印一次）：
- `loss` 是不是有限值、有沒有在下降。前幾步 `gnorm=nan` 是 GradScaler 在調整 scale，屬於正常現象。
- `s/step` 和 `eta`：完整訓練大概要幾小時。
- `mem`：離 24GB 還有多少空間。

遇到問題時：
- **OOM**：把 `per_device_batch_size` 調小、`grad_accum` 調大（兩者相乘維持 16）。
- **loss 一直是 NaN**（程式會在連續 20 步後停止）：`base_dtype` 已經是 float32，再不行就把 `amp` 改成 `"no"`（純 fp32，速度大約慢 2~3 倍）。
- **太慢**：調小 `data` 裡的筆數。

## 3. 評測管線 sanity check

```bash
accelerate launch --num_processes 2 evaluate.py configs/sanity_mix_448.yaml --zero_shot --limit 500
```

mix checkpoint 本來就用這三個任務訓練過，分數應該明顯不低。如果接近 0，代表評測管線有問題，先不要往下做。

## 4. 訓練 A、B，並評測

```bash
accelerate launch --num_processes 2 train.py configs/a_224.yaml
accelerate launch --num_processes 2 train.py configs/b_448.yaml
accelerate launch --num_processes 2 evaluate.py configs/a_224.yaml --ckpt outputs/a_224/final
accelerate launch --num_processes 2 evaluate.py configs/b_448.yaml --ckpt outputs/b_448/final
```

中斷後用同一個指令重跑，會從 `resume_state.pt`（每 500 步存一次）接續。
訓練曲線用 `tensorboard --logdir outputs` 查看。

## 5. 抽取教師目標（B）

```bash
accelerate launch --num_processes 2 extract_teacher.py configs/b_448.yaml \
    --ckpt outputs/b_448/final --out outputs/teacher_b448
```

預估約 80GB（每筆約 0.7MB）。可以中斷後重跑，已抽過的樣本會自動跳過。
`meta.json` 會記錄當時的資料設定；學生的資料設定不同時，`train.py` 會拒絕訓練。

## 6. 訓練 C、D，並評測

```bash
accelerate launch --num_processes 2 train.py configs/c_ldpv2.yaml
accelerate launch --num_processes 2 train.py configs/d2_ldpv2_fullkd.yaml
accelerate launch --num_processes 2 train.py configs/d1_ldpv2_logitkd.yaml          # 有時間再做
accelerate launch --num_processes 2 train.py configs/c_ldpv2_randinit.yaml          # 有時間再做
accelerate launch --num_processes 2 evaluate.py configs/d2_ldpv2_fullkd.yaml --ckpt outputs/d2_ldpv2_fullkd/final
```

分數會寫到 `outputs/<實驗>/eval/summary.json`，每一筆預測則存在 `<task>.json`。

## 7. 推論成本

```bash
python bench_speed.py configs/a_224.yaml configs/b_448.yaml configs/c_ldpv2.yaml
```
