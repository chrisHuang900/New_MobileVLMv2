# MobileVLM_new 專題重構計畫書

> 建立日期：2026-11-19 ｜ 目標完成：2026-12-15
> Repo：`/home/chris/Desktop/MobileVLMv2-main`（branch `brand-new`）
> 訓練機：`ical@ical-SYS-7039A-I`，2× Quadro RTX 6000（Turing, 24GB each）
> 邊緣裝置：Jetson Orin Nano 8GB（非 Super，待升級）

---

## 0. 一句話命題

**用 LDP-v2 把 448 解析度的 1024 個視覺 token 壓到 256，讓高解析度 VLM 以低解析度的推論成本跑在 Jetson Orin Nano 上，並用知識蒸餾補回壓縮造成的精度損失。**

---

## 1. 舊版為什麼要重做（診斷結論）

| 問題 | 嚴重度 | 後果 |
|---|---|---|
| 對照組用未微調的 `pt` checkpoint | 致命 | 「贏 baseline」結論不成立（有微調 vs 沒微調） |
| baseline 評測跑錯：CIDEr 0.4576，官方 141.3 | 致命 | 所有數字失去參照；自己的 0.7889 其實遠低於正確 baseline |
| 在 224 解析度做 token 壓縮 | 致命 | 256 token 的 prefill 不是瓶頸，實測反而慢 23%（0.73s vs 0.592s） |
| 「LDPv2 讓大模型塞進 Jetson」 | 致命 | 技術上不成立：壓 token 不壓權重，10B 的 20GB 權重還是放不下 |
| LDP-v2 隨機初始化，丟棄原廠對齊 | 嚴重 | 輸出退化成重複 n-gram（"a street sign, a street sign..."） |
| image token 餵兩次 | 嚴重 | processor 自動展開 256 個 `<image>` placeholder，但自訂 forward 不做 masked_scatter，改成 cat 在前面 → 序列變成 `[64 真特徵] + [256 垃圾 token] + [文字]` |
| `utils/dataset.py` 的正確版 Dataset 從未被 import | 嚴重 | 訓練腳本用的是 `offline_distill.py` 裡的 `LLaVAInstructDataset` |
| hidden-state MSE 對齊到 padding | 嚴重 | 教師 batch_size=4、學生 batch_size=2，padding 長度不同，取尾端必然錯位 → KD 等於沒做 |
| prefix-LM attention 被改成純 causal | 中等 | PaliGemma 原生是影像+prompt 雙向、suffix causal |
| bf16 跑在 Turing | 中等 | Turing 無原生 bf16（Ampere 才有），只能 fp32 模擬，極慢；且 `cudnn.enabled=False` 讓 depthwise conv 掉到 fallback kernel |
| `ldp_v2.py` 預設 out_dim=2048 | 小 | PaliGemma2-3b 的 Gemma2-2B hidden 是 **2304** |

**總結**：方法本身（LDP-v2 + KD）沒問題，但裝錯位置、對錯照、評錯分。

---

## 2. 實驗矩陣（報告核心表格）

| 代號 | 模型 | 解析度 | 視覺 token | 角色 |
|---|---|---|---|---|
| **A** | `paligemma2-3b-pt-224` + LoRA SFT | 224 | 256 | 同成本對照 → **要贏它** |
| **B** | `paligemma2-3b-pt-448` + LoRA SFT | 448 | 1024 | 上界 + **教師** |
| **C** | B + LDP-v2，無 KD | 448 | 256 | 消融：純壓縮的代價 |
| **D** | C + logit KD from B | 448 | 256 | **Ours（主結果）** |
| E | D + 10B 教師 | 448 | 256 | 加分項，有時間才做 |

**核心論述**：D 的推論成本 ≈ A，但精度接近 B。

### 預期數字（官方 model card 參照）

| 任務 | 224-3B | 448-3B | D 預期 |
|---|---|---|---|
| DocVQA (val) | 39.9 | 73.6 | 55–68 |
| TextVQA (val) | 59.6 | 75.2 | 68–74 |
| COCOcap (CIDEr) | 141.3 | 143.4 | 140–143（持平） |

輸給 B 是預期的（那是上界）。論文寫法：「以 25% 的 visual token 預算保留未壓縮模型 X% 的效能」。

---

## 3. 技術決策（含理由，不要再改回去）

| # | 決策 | 理由 |
|---|---|---|
| 1 | **不自訂 forward**。改 `processor.image_seq_length` 與 model config，讓原生 masked_scatter 處理 | 一次修好 token 重複、prefix-LM mask、KV cache、generate 四個問題 |
| 2 | **LDP-v2 暖啟動**：`avgpool(原廠 projector(x)) + zero_init_residual(x)` | step 0 即為可用模型；省掉 558K 對齊資料需求。這本身是方法貢獻 |
| 3 | **fp16 AMP + GradScaler**；移除 `cudnn.enabled=False` | Turing 無原生 bf16。注意 Gemma2 有 attention logit softcapping，fp16 有溢位風險，需監控 NaN |
| 4 | **教師 = B（自己訓的未壓縮 3b-448）** | 同架構/同 tokenizer/同解析度/同資料/同 prompt → logit 對齊 trivial；且 B 本來就要訓，零額外成本 |
| 5 | **Logit-level KD（KL），離線存 top-k=64** | 3B 與 10B 共用 Gemma tokenizer，不需對齊層；儲存從 ~50GB 降到數 GB |
| 6 | **DDP（accelerate）**，不用 `device_map="auto"` | 後者是 model parallel，兩卡互等比單卡慢。`device_map` 只用於教師的離線推論 |
| 7 | **LoRA 掛 LLM；LDP-v2 全量訓練；SigLIP 凍結** | 3B 全參數微調光優化器狀態要 ~36GB，24GB 卡做不到 |
| 8 | **評測改 TextVQA + DocVQA + COCOcap** | 只有解析度敏感任務撐得起論點；COCOcap 224→448 僅差 2.1 分，早已飽和 |
| 9 | **Jetson 主指標 = TTFT + KV cache 記憶體**，不是 tok/s | decode 是記憶體頻寬綁定，與視覺 token 數無關。舊版速度表就是栽在這 |

### 為什麼教師不用 `mix` 或 `ft`
- KD 要求教師與學生**看到同格式輸入、產生同分佈輸出**。`mix` 有自己的 prompt 慣例，餵 LLaVA 格式會得到錯分佈的 soft label。
- PaliGemma 2 **沒有通用 ft checkpoint**，只有 DOCCI 一個（`paligemma2-{3b,10b}-ft-docci-448`），那是專門生成超長細節 caption 的模型，輸出分佈完全不同。
- Google 明確定位 `pt` 是給下游微調用的底座。

### 術語釐清
- **Fine-tune** = 動作（用自己的資料繼續訓練）
- **LoRA / Full FT** = 做這個動作的兩種方法
- **`ft` checkpoint** = 別人已經做完的成品
- 「pt + LoRA」**就是** fine-tune，只是用 LoRA 的方式做

---

## 4. 四週時程

### Week 1（11/19–11/25）基礎建設 ★最關鍵
- [ ] `git init` + `git checkout -b brand-new`
- [ ] **fp16 煙霧測試**：3b-448 跑 10 步，確認不 NaN、量實際 s/step
- [ ] `projector.py`（LDP-v2 + 暖啟動）
- [ ] `model.py`（換 projector + 調 image_seq_length，**不自訂 forward**）
- [ ] 統一 dataset + prompt 格式（TextVQA / DocVQA / COCO）
- [ ] **修好 lmms-eval，跑出正確 zero-shot baseline**
- [ ] 訓練框架：DDP + TensorBoard + early stopping + checkpoint resume

> **驗收點**：`3b-mix-448` 的 COCOcap 要接近官方水準。跑不到就是管線還有問題，不要往下走。

### Week 2（11/26–12/2）Baseline
- [ ] 訓 A（3b-224 SFT）≈ 8h
- [ ] 訓 B（3b-448 SFT）≈ 28h
- [ ] 評測 A、B，確認 448 > 224 差距符合預期
- [ ] 用 B 離線抽 top-k logits（inference，≈ 3h）

### Week 3（12/3–12/9）主實驗
- [ ] 訓 C（LDP-v2 無 KD）≈ 12h
- [ ] 訓 D（+ KD）≈ 12h
- [ ] 消融：暖啟動 vs 隨機初始化
- [ ] 消融：token 預算掃描 1024 / 256 / 144 / 64

> D 訓練**比 B 快**（LLM 序列從 ~1100 縮到 ~350），這本身是可報告的數字。

### Week 4（12/10–12/15）部署與收尾
- [ ] Orin Nano 刷 JetPack 升級 Super（免費：40→67 TOPS，68→102 GB/s）
- [ ] INT4/INT8 量化（3B fp16 要 6GB，8GB 板子扣掉系統只剩 ~6GB，量化是前提）
- [ ] 實機量測：TTFT、tok/s、峰值記憶體、功耗
- [ ] 圖表 + 報告

**GPU 時數**：約 63h 純訓練，含除錯抓 7–10 天。

---

## 5. 風險與保底

| 風險 | 機率 | 對策 |
|---|---|---|
| fp16 在 Gemma2 上 NaN | 中 | Week 1 就測；不行就 attention 留 fp32 |
| Turing 太慢訓不完 | 中 | 砍資料量/epoch；暖啟動本就降低資料需求 |
| D 沒贏 A | 低 | 224→448 有 33 分空間 |
| D 輸 B 太多 | 中 | 寫成 trade-off；或降壓縮率到 2×（1024→512） |
| Jetson 跑不動 448 | 中 | 退用 3b-224 做 demo，448 數字用 RTX 6000 推估 |

### 四個保底實驗（不管主結果好壞都能上台）
1. **Token 預算 Pareto 曲線** — 曲線本身就是結果
2. **暖啟動 vs 隨機初始化消融** — 差距戲劇性，是方法貢獻
3. **KD 開關消融**
4. **Jetson 實機量測表** — 零風險，多數專題沒有實機

---

## 6. Repo 結構

```
MobileVLM_new/              (branch: brand-new)
├── configs/
│   ├── baseline_a_224.yaml
│   ├── baseline_b_448.yaml
│   ├── ours_ldpv2_nokd.yaml
│   └── ours_ldpv2_kd.yaml
├── mobilevlm/
│   ├── projector.py        # LDP-v2 + 暖啟動
│   ├── model.py            # 換 projector + image_seq_length
│   ├── data/
│   │   ├── base.py         # 統一 prompt 格式
│   │   ├── textvqa.py
│   │   ├── docvqa.py
│   │   └── coco_cap.py
│   └── losses.py           # CE + KL(top-k)
├── train.py                # 吃 config，一個腳本跑所有實驗
├── distill/extract_logits.py
├── eval/
│   ├── lmms_wrapper.py
│   └── speed_bench.py
├── deploy/                 # 量化 + Jetson
└── README.md
```

---

## 7. 硬體事實備忘

**Quadro RTX 6000（Turing, TU102, sm_75）**
- 24GB GDDR6 × 2
- **無原生 bf16**（Ampere 才支援）→ 必須用 fp16

**Jetson Orin Nano 8GB（非 Super）**
- 1024 CUDA cores, 32 Tensor cores
- 40 TOPS (sparse INT8) / 20 TOPS (dense)
- 8GB LPDDR5, 128-bit, **68.3 GB/s**
- **可透過 JetPack 軟體升級成 Super**：67 TOPS、102 GB/s（免費）

**模型維度**
- PaliGemma2-3b = Gemma2-2B，hidden **2304**
- PaliGemma2-10b = Gemma2-9B，hidden **3584**
- SigLIP-So400m 輸出 **1152** 維
- 224 → 256 visual tokens；448 → 1024 visual tokens

---

## 8. 目前進度

- [x] 舊版診斷完成
- [x] 新方向確定
- [x] 計畫書（本文件）
- [ ] Week 1 開始
