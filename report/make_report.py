"""Final project report (Word, 標楷體).  python report/make_report.py  ->  report/專題總結報告.docx"""
import os
import re

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "figures")
FONT = "標楷體"
doc = Document()

sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(sec, side, Cm(2.5))


def set_font(target, size=None, bold=None, color=None):
    target.font.name = FONT
    rpr = target.element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.append(fonts)
    for k in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        fonts.set(qn(k), FONT)
    if size:
        target.font.size = Pt(size)
    if bold is not None:
        target.font.bold = bold
    if color:
        target.font.color.rgb = RGBColor.from_string(color)


for name, size, bold in (("Normal", 12, False), ("Title", 24, True), ("Heading 1", 18, True),
                         ("Heading 2", 14, True), ("Heading 3", 12, True), ("Caption", 10.5, False),
                         ("List Bullet", 12, False), ("List Number", 12, False)):
    st = doc.styles[name]
    set_font(st, size, bold, "000000")
    pf = st.paragraph_format
    if name.startswith("Heading"):
        pf.space_before, pf.space_after, pf.keep_with_next = Pt(14 if name == "Heading 1" else 10), Pt(6), True
    elif name == "Normal":
        pf.space_after, pf.line_spacing = Pt(6), 1.3
st = doc.styles["Caption"]
st.font.italic = False
st.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER


def runs(p, text):
    """**bold** inline markup."""
    for i, part in enumerate(re.split(r"\*\*(.+?)\*\*", text)):
        if part:
            r = p.add_run(part)
            set_font(r, bold=bool(i % 2))
    return p


def para(text, style=None, indent=True):
    p = doc.add_paragraph(style=style)
    if indent and style is None:
        p.paragraph_format.first_line_indent = Pt(24)
    return runs(p, text)


def bullets(items, numbered=False):
    for it in items:
        para(it, "List Number" if numbered else "List Bullet", indent=False)


def h(text, level):
    p = doc.add_heading(level=level)
    runs(p, text)


counters = {"表": 0, "圖": 0}


def caption(kind, text):
    counters[kind] += 1
    p = doc.add_paragraph(style="Caption")
    runs(p, f"{kind} {counters[kind]}　{text}")
    if kind == "表":
        p.paragraph_format.keep_with_next = True


def shade(cell, hex_color):
    tcpr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear")
    sh.set(qn("w:color"), "auto")
    sh.set(qn("w:fill"), hex_color)
    tcpr.append(sh)


def table(title, header, rows, widths, note=None, size=10.5):
    caption("表", title)
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for c, w in enumerate(widths):  # LibreOffice reads the grid, Word reads the cells: set both
        t.columns[c].width = Cm(w)
    for r, row in enumerate([header] + rows):
        for c, val in enumerate(row):
            cell = t.cell(r, c)
            cell.width = Cm(widths[c])
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.1
            p.paragraph_format.first_line_indent = None
            if c > 0 and len(str(val)) <= 16:  # short values centred, sentences left
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            runs(p, f"**{val}**" if r == 0 and val else str(val))
            for run in p.runs:
                run.font.size = Pt(size)
            if r == 0:
                shade(cell, "E7E6E1")
    if note:
        p = doc.add_paragraph()
        runs(p, note)
        for run in p.runs:
            run.font.size = Pt(10)
    else:
        doc.add_paragraph().paragraph_format.space_after = Pt(0)


def figure(name, title, width_cm=15.5):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(os.path.join(FIG, name), width=Cm(width_cm))
    caption("圖", title)


def page_break():
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


# ---------------------------------------------------------------- cover
for _ in range(5):
    doc.add_paragraph()
p = doc.add_paragraph(style="Title")
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
runs(p, "視覺 Token 壓縮下知識蒸餾的效果與極限")
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("以 LDP-v2 壓縮 PaliGemma2-3B（448）為例")
set_font(r, 16)
for _ in range(6):
    doc.add_paragraph()
for label in ("學校／系所：【　　　　　　　　】", "課程／專題：【　　　　　　　　】", "學生：【　　　　　　　　】",
              "指導教授：【　　　　　　　　】", "日期：2026 年 12 月 23 日"):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(label)
    set_font(r, 14)
page_break()

# ---------------------------------------------------------------- abstract
h("摘要", 1)
para("高解析度能讓視覺語言模型（VLM）看清楚小字，但視覺 token 也隨之暴增：PaliGemma2 從 224 換到 448 解析度，"
     "送進語言模型的影像 token 由 256 個變成 1,024 個，推論延遲約增加 2.7 倍。本專題將 MobileVLM V2 提出的輕量投影層 "
     "LDP-v2 移植到 PaliGemma2-3B（448），把 1,024 個 token 壓縮為 256 個，並以未壓縮的 448 模型作為教師進行知識蒸餾（KD），"
     "希望在與 224 相同的 token 成本下，保留高解析度的好處。")
para("我們在單一實驗室機器（2 張 Quadro RTX 6000）上完成 20 餘組實驗，以配對 bootstrap 檢定顯著性。主要發現："
     "**（1）** LDP-v2 在相同 token 數下明顯優於直接用 224：TextVQA +8.9、DocVQA +8.0，未訓練過的 ChartQA 也 +4～6；"
     "**（2）** 但與未壓縮的 448 相比，DocVQA 仍落後約 25 分，而蒸餾只能補回 1～2 分，換成更強的教師（PaliGemma2-mix）也一樣，"
     "原因是池化後的輸入已經沒有那些細節；"
     "**（3）** 蒸餾真正明顯的效果出現在**沒訓練過的任務**：只用 CE 微調會讓模型染上訓練資料的標註習慣"
     "（例如對不需讀字的題目回答 TextVQA 的「無法作答」標籤），蒸餾可大幅減少此現象，使 GQA +9、OK-VQA +9；"
     "**（4）** 沿用原廠投影層權重（暖啟動）比蒸餾更重要，照論文做的兩階段訓練反而退步；"
     "**（5）** 補上論文的兩層 MLP 後，DocVQA 再 +2.0，成本幾乎不變，且蒸餾在此架構上對 ChartQA（+2.0）與 POPE（+2.4）也有顯著幫助；"
     "但蒸餾會讓模型在長輸出 OCR 上提早停筆，這是只用短答案資料蒸餾的副作用。")
para("關鍵字：視覺語言模型、視覺 token 壓縮、LDP-v2、知識蒸餾、PaliGemma2、LoRA", indent=False)
page_break()

# ---------------------------------------------------------------- 1
h("一、研究動機與目的", 1)
h("1.1 研究動機", 2)
para("VLM 的運算成本主要來自語言模型要處理的 token 數。影像經視覺編碼器切成小塊（patch）後，每一塊都變成一個 token；"
     "解析度加倍，token 數就變成 4 倍，而自注意力的計算量與 KV cache 記憶體也跟著上升。"
     "以 PaliGemma2 為例，224 解析度產生 256 個影像 token，448 解析度則產生 1,024 個。"
     "PaliGemma 2 論文指出，文字辨識與文件理解這類任務最受益於高解析度 [3]，"
     "但在邊緣裝置或大量請求的情境下，4 倍的 token 成本並不划算。")
para("MobileVLM V2 [2] 提出輕量下採樣投影層 LDP-v2，以 2×2 平均池化把視覺 token 減為 1/4，再用位置編碼產生器（PEG）補回空間資訊，"
     "在行動裝置上取得良好的速度與準確率平衡。然而池化必然損失細節。我們的想法是："
     "**讓一個看得到完整 1,024 個 token 的教師模型，把它的判斷與內部表示教給只看得到 256 個 token 的學生**，"
     "也就是「特權資訊蒸餾」[13]：教師在訓練時擁有學生推論時拿不到的資訊。")
h("1.2 研究問題", 2)
bullets([
    "**Q1**：在相同的 256 個 token 下，「448 + LDP-v2」是否比直接使用 224 解析度更好？代價是什麼？",
    "**Q2**：知識蒸餾能補回多少壓縮造成的損失？哪些因素（教師強度、初始化、資料量）會影響效果？",
    "**Q3**：如果補不回來，瓶頸在哪裡？",
    "**Q4**：蒸餾在沒訓練過的任務上有什麼影響？",
    "**Q5**：補上論文 LDP-v2 的兩層 MLP 後，以上結論是否改變？",
])
h("1.3 本專題的貢獻", 2)
bullets([
    "將 LDP-v2 移植到 PaliGemma2，並提出「暖啟動」：讓 LDP-v2 在訓練第 0 步就等於原廠投影層輸出的 2×2 平均。",
    "以 2×2 設計（{224, 448+LDP-v2} × {不蒸餾, 蒸餾}）與 20 餘組消融實驗，配合配對 bootstrap 顯著性檢定，系統性分析蒸餾在 token 壓縮下的效果與極限。",
    "以一連串「可被推翻的假設」排除 DocVQA 落差的可能原因，證明瓶頸在輸入端的資訊損失。",
    "發現蒸餾在未訓練任務上的主要作用是減輕「標註習慣的過度擬合」，並以拒答率分析量化。",
])

# ---------------------------------------------------------------- 2
h("二、相關文獻與技術回顧", 1)
h("2.1 視覺語言模型架構", 2)
para("目前主流 VLM 由三部分組成：視覺編碼器、投影層（projector）與大型語言模型（LLM）。LLaVA [5] 以一層線性或 MLP 投影層，"
     "把 CLIP 的影像特徵轉成 LLM 的詞向量空間，並以兩階段訓練（先對齊投影層、再指令微調）。"
     "PaliGemma [4] 與 PaliGemma 2 [3] 採用 SigLIP [6] 視覺編碼器（So400m，patch 14）、一層線性投影層，"
     "以及 Gemma / Gemma 2 [7] 語言模型，並以 prefix-LM 方式讓影像與題目 token 互相看得到。PaliGemma 2 提供 224、448、896 三種解析度的預訓練（pt）權重，"
     "以及在多種下游任務上微調過的 mix 版本。本專題使用 PaliGemma2-3B，其 LLM 為 Gemma2-2B（26 層、hidden 2,304 維）。")
h("2.2 視覺 token 壓縮", 2)
para("MobileVLM [1] 提出 LDP（Lightweight Downsample Projector），以深度可分離卷積做 2×2 下採樣；MobileVLM V2 [2] 的 LDP-v2 進一步簡化為"
     "「逐點卷積 → 2×2 平均池化 → PEG [8]（3×3 depthwise 卷積加殘差）」，參數更少、速度更快。"
     "InternVL 1.5 [9] 與 Qwen2-VL [10] 則使用 pixel shuffle（space-to-depth），把 2×2 相鄰 token 串接後再投影，理論上不丟資訊。"
     "DeCo [11] 指出簡單的 2D 平均池化即可作為有效的壓縮器。另一類方法依內容挑選 token，如 VisionZip [12] 依注意力保留重要 token、"
     "mPLUG-DocOwl 1.5 [14] 的 H-Reducer 針對文件做水平合併。")
h("2.3 知識蒸餾", 2)
para("Hinton 等人 [15] 提出以教師的軟標籤（softmax 加溫度 T）訓練學生，使學生學到類別之間的相似關係（dark knowledge）。"
     "FitNets [16] 進一步讓學生的中間層表示模仿教師（hint learning）。Kim 與 Rush [17] 提出序列層級蒸餾，直接以教師生成的序列作為學生的訓練目標。"
     "Born-Again Networks [18] 顯示即使教師與學生架構相同（自我蒸餾），學生也可能超越教師。"
     "Lopez-Paz 等人 [13] 將蒸餾與「特權資訊學習」統一：教師在訓練時可使用學生拿不到的資訊。"
     "Learning without Forgetting [19] 則以蒸餾保留模型在舊任務上的輸出，減輕微調造成的災難性遺忘 [20]。"
     "另一方面，Stanton 等人 [21] 指出學生與教師的一致性往往不高，蒸餾的效果不一定來自「模仿教師」。")
h("2.4 參數高效微調：LoRA", 2)
para("LoRA [22] 凍結原始權重 W，只學習低秩分解 ΔW = BA（秩 r 遠小於維度），大幅降低訓練記憶體。"
     "本專題在 Gemma2 每一層的 q/k/v/o 與 MLP（gate/up/down）加上 r = 16 的 LoRA，投影層則整層訓練。")
h("2.5 評測資料集與指標", 2)
table("評測資料集", ["資料集", "內容", "題數", "指標", "是否訓練過"], [
    ["TextVQA [23]", "自然場景中的文字問答", "5,000（val）", "VQA accuracy", "是"],
    ["DocVQA [24]", "文件影像問答", "5,349（val）", "ANLS [25]", "是"],
    ["COCO Caption [26]", "圖說生成（Karpathy test [27]）", "5,000", "CIDEr [28]", "是"],
    ["POPE [29]", "物件存在與否（幻覺）", "9,000", "F1", "否"],
    ["CHAIR [30]", "圖說中的幻覺物件比例", "5,000", "CHAIRs / CHAIRi", "否"],
    ["ChartQA [31]", "圖表問答（需細節）", "2,500（test）", "relaxed accuracy", "否"],
    ["GQA [32]", "場景推理（不需讀字）", "2,500（testdev 抽樣）", "exact match", "否"],
    ["OK-VQA [33]", "需要常識的問答", "5,046（val）", "VQA accuracy", "否"],
    ["長輸出 OCR", "讀出 DocVQA 頁面文字", "500 頁（val）", "ROUGE-L、BLEU-4、CER", "否"],
], [2.8, 4.8, 3.2, 3.2, 2.2])

# ---------------------------------------------------------------- 3
h("三、研究方法", 1)
h("3.1 實驗環境", 2)
table("硬體與軟體環境", ["項目", "規格"], [
    ["GPU", "NVIDIA Quadro RTX 6000 24GB × 2（Turing 架構，不支援 bf16）"],
    ["軟體", "Python 3.12、PyTorch 2.14.1（CUDA 13.0）、Hugging Face transformers 5.25、peft、accelerate"],
    ["精度", "凍結權重 fp32，計算以 fp16 autocast + GradScaler；attention 使用 eager（Gemma2 的 softcapping 不支援 sdpa）"],
    ["平行", "accelerate DDP，兩張卡資料平行"],
], [3, 13])
h("3.2 LDP-v2 投影層與暖啟動", 2)
para("我們以 LDP-v2 取代 PaliGemma2 原本的線性投影層，流程如下：")
bullets([
    "SigLIP 輸出 1,024 個 1,152 維特徵（448 ÷ 14 = 32×32 網格）。",
    "逐點線性投影 1,152 → 2,304 維。",
    "排成 32×32 網格，做 2×2 平均池化，得到 16×16 = 256 個 token。",
    "x + PEG(x)：PEG 為 3×3 depthwise 卷積，帶殘差，補回位置資訊。",
    "256 個 token 送進 Gemma2。",
], numbered=True)
para("**暖啟動（warm start）**：線性層直接複製原廠投影層的權重，PEG 初始化為 0。由於「先線性轉換再平均」等於「先平均再線性轉換」，"
     "訓練第 0 步時 LDP-v2 的輸出恰好等於原廠投影層輸出的 2×2 平均（實測差值為 0），Gemma2 一開始就看得懂這些 token。"
     "MobileVLM V2 原論文採隨機初始化並使用數百萬筆資料，我們資料有限，所以以暖啟動為主，另做隨機初始化對照。LDP-v2 共約 268 萬個參數。")
para("**pixel unshuffle 變體**：把 2×2 的四個 token 串接成 4,608 維，再以可學習的 4,608 → 2,304 線性層投影，理論上不丟任何資訊。"
     "此線性層以 [W/4, W/4, W/4, W/4] 初始化，第 0 步與平均池化版完全相同（最大差值 2.4×10⁻⁷），參數增為約 1,064 萬。")
h("3.3 知識蒸餾設計", 2)
para("教師與學生共用同一個 Gemma2 語言模型、詞彙表與 hidden 維度，差別只在視覺輸入（1,024 vs 256 個 token）。我們採離線蒸餾：")
bullets([
    "**教師目標抽取**：教師對全部 114,065 筆訓練資料跑一次前向計算，存下答案位置的 top-64 logits，以及第 6、13、19、25 層在文字位置（題目與答案）的 hidden state，約 80 GB。",
    "**Logit KD**：在答案位置，對教師 top-64 機率做 KL 散度，溫度 T = 2。",
    "**Hidden-state KD**：在文字位置計算學生與教師 hidden state 的 cosine 距離。只比較文字位置，所以影像 token 數不同的教師與學生也能對齊。",
    "**總損失**：L = 0.5 × CE + 0.5 × KL + 1.0 × hidden cosine。",
])
para("教師有兩種：**B**（PaliGemma2-pt-448 以相同資料、相同 LoRA 設定微調）與 **mix**（Google 的 PaliGemma2-3B-mix-448，不再訓練）。"
     "mix 在更多、更多樣的資料上微調過，代表「知道學生資料以外知識」的強教師。")
h("3.4 訓練設定", 2)
table("訓練資料與超參數", ["項目", "設定"], [
    ["訓練資料", "TextVQA train 34,602 筆（答案取 10 個標註的眾數）、DocVQA train 39,463 筆、COCO Karpathy train+restval 抽 40,000 張（每張 1 句），共 114,065 筆"],
    ["訓練量", "1 epoch；每卡 4 筆 × 梯度累積 4 × 2 卡 = 有效 batch 32（3,564 步）"],
    ["可訓練參數", "Gemma2 LoRA（r = 16、alpha = 32、dropout 0.05）約 2,342 萬個（0.77%）＋整個投影層；SigLIP 凍結"],
    ["學習率", "LoRA 2e-4、投影層 1e-4（隨機初始化版 1e-3）；cosine 排程、warmup 3%"],
    ["提示格式", "PaliGemma 預訓練的前綴：「answer en {問題}」、「caption en」；損失只計算答案 token"],
    ["評測", "greedy decoding；顯著性以配對 bootstrap（10,000 次）檢定 [34]，p < 0.05 標 *"],
], [3, 13])
h("3.5 實驗設計", 2)
table("所有實驗組（視覺 token 數括號內）", ["代號", "設定", "目的"], [
    ["A", "pt-224 + LoRA（256）", "同 token 成本的對照組"],
    ["B", "pt-448 + LoRA（1,024）", "未壓縮上界、教師"],
    ["C", "448 + LDP-v2 暖啟動（256）", "只壓縮"],
    ["D2", "C + B 教師蒸餾（256）", "主要方法"],
    ["A-KD", "A + B 教師蒸餾", "完成 2×2 比較"],
    ["B-selfKD", "B + B 教師蒸餾（自我蒸餾）", "無壓縮時蒸餾的效果"],
    ["C-rand / D2-rand", "LDP-v2 隨機初始化，不蒸餾 / 蒸餾", "暖啟動的貢獻"],
    ["F / G", "pixel unshuffle 版，不蒸餾 / 蒸餾", "平均池化是不是瓶頸"],
    ["C576", "LDP-v2 輸出 576 個 token", "token 數是不是瓶頸"],
    ["E2", "從 C 再訓練 1 epoch", "訓練量是不是瓶頸"],
    ["H2 / I2", "兩階段訓練（先只訓練投影層），隨機 / 暖啟動", "照論文的訓練流程"],
    ["D3 / A-mixKD", "C / A + mix 強教師蒸餾", "教師強度的影響"],
    ["C10 / D2-10 / D3-10", "只用 10% 資料", "資料少時蒸餾的價值"],
    ["M / M-KD", "LDP-v2 + 論文的兩層 MLP，不蒸餾 / mix 教師蒸餾", "補上原文架構"],
], [3.6, 6.6, 5.8])

# ---------------------------------------------------------------- 4
h("四、實驗結果", 1)
h("4.1 主要結果：LDP-v2 vs 224（Q1）", 2)
table("訓練過的任務與幻覺評測（* 表示與 C 的差異顯著，p < 0.05）",
      ["模型", "token", "TextVQA", "DocVQA", "COCO", "POPE-F1"], [
          ["B（448 不壓縮）", "1,024", "74.24", "73.27", "135.74", "86.13"],
          ["B-selfKD", "1,024", "74.26", "74.01", "136.11", "86.43"],
          ["C576", "576", "69.86", "53.71", "134.41", "—"],
          ["**C（LDP-v2）**", "256", "**68.65**", "**48.57**", "133.80", "84.44"],
          ["**D2（C + KD）**", "256", "68.34", "49.59*", "133.39", "85.53*"],
          ["D3（C + mix KD）", "256", "67.73*", "49.28", "134.00", "84.96"],
          ["A（224）", "256", "59.76", "40.56", "135.60", "86.69"],
          ["A-KD", "256", "59.50", "41.13", "134.53", "86.92"],
          ["A-mixKD", "256", "58.90", "40.76", "135.82", "86.77"],
      ], [3.8, 1.6, 2.2, 2.2, 2.2, 2.2])
para("在相同的 256 個 token 下，LDP-v2（C）比 224（A）在 TextVQA 高 **+8.89**、DocVQA 高 **+8.01**（皆顯著），"
     "代價是 COCO −1.80（p = 0.013）與 POPE −1.48（顯著）。POPE 的細項顯示 C 的 precision 仍高（93.8%），但 recall 較低（76.8%），"
     "也就是壓縮後的模型比較容易「漏看」物件，而不是憑空捏造物件。CHAIR 方面，所有模型的 CHAIRs 都在 3～4% 之間，"
     "因為 COCO 圖說平均只提到約 1.55 個物件，鑑別力不足，故不作為主要指標。")
figure("fig2_2x2.png", "2×2 比較：{224, 448 + LDP-v2} × {不蒸餾, 蒸餾}")
h("4.2 推論成本", 2)
table("推論成本（fp16，單張 RTX 6000；吞吐量 tok/s ／ 記憶體峰值 GB）",
      ["模型", "首字延遲（batch 1）", "batch 8", "batch 32", "batch 64"], [
          ["A（224，256）", "67 ms", "160 / 6.06", "403 / 7.22", "505 / 8.76"],
          ["C（LDP-v2，256）", "90 ms", "138 / 6.78", "259 / 10.13", "326 / 14.59"],
          ["C576", "117 ms", "118 / 6.78", "195 / 10.13", "OOM"],
          ["B（448，1,024）", "183 ms", "93 / 7.31", "126 / 12.21", "OOM"],
      ], [3.6, 3.4, 3, 3, 3])
para("LDP-v2 的首字延遲為 B 的一半，大 batch 時吞吐量為 B 的 2 倍以上，且 batch 64 不會超出記憶體。"
     "但它仍比 224 貴：SigLIP 仍需處理 448 解析度的影像，大 batch 時記憶體峰值主要來自視覺編碼器。")
figure("fig1_cost_vs_accuracy.png", "成本與準確率：首字延遲 vs TextVQA / DocVQA")
h("4.3 知識蒸餾的效果（Q2）", 2)
table("蒸餾帶來的差異（學生 + KD − 學生，* 顯著）", ["比較", "TextVQA", "DocVQA", "說明"], [
    ["D2 − C（LDP-v2，B 教師）", "−0.31", "**+1.02***", "POPE 也 +0.71*"],
    ["G − F（unshuffle 版）", "—", "**+1.97***", "可學習壓縮時效果稍大"],
    ["D2-rand − C-rand（隨機初始化）", "**+1.03***", "**+1.78***", "起點差時效果較大"],
    ["A-KD − A（224）", "−0.26", "+0.57", "皆不顯著"],
    ["B-selfKD − B（不壓縮）", "+0.02", "+0.74*", "自我蒸餾幾乎無效"],
    ["D3 − C（mix 強教師）", "−0.92*", "+0.71", "強教師沒有更好"],
    ["D2-10 − C10（10% 資料）", "**+1.22***", "**+0.95***", "資料少時略大"],
], [5.4, 2.2, 2.2, 6.2])
para("蒸餾**只對壓縮過的學生有效**，而且只補回 1～2 分；224 學生與不壓縮的自我蒸餾幾乎沒有效果。"
     "換成 DocVQA 高達 73.8 分的 mix 教師，D3 與 D2 沒有顯著差異。作為對照，沿用原廠投影層的暖啟動（C − C-rand）"
     "帶來 +2.43 / +2.19（顯著），大於蒸餾；資料量從 10% 增加到 100%（C − C10）更帶來 +5.64 / +9.54。")
para("我們也檢查了蒸餾程式是否正確：讓教師與自己的目標比對，top-1 一致率為 100%、hidden 距離約 10⁻⁶，確認對齊無誤。"
     "訓練後學生的 hidden state 確實更接近教師，但答案層級的判斷改變不大，這與 Stanton 等人 [21] 的觀察一致。")
figure("fig3_kd_effect.png", "各學生的蒸餾效果（95% 信賴區間）")
h("4.4 為什麼補不回來：DocVQA 落差的假設檢驗（Q3）", 2)
para("C 與 B 在 DocVQA 相差約 25 分。我們每次先寫下可被推翻的預測，再用實驗驗證：")
table("DocVQA 落差的假設與結果", ["假設", "實驗", "結果", "結論"], [
    ["蒸餾方法或程式錯誤", "自我比對診斷", "對齊完全正確", "否定"],
    ["平均池化丟掉資訊", "F（pixel unshuffle）", "DocVQA −2.08*", "否定"],
    ["token 數不夠", "C576（576 個 token）", "+5.14*，只補回約 21%", "部分成立"],
    ["訓練量不夠", "E2（多 1 epoch）", "+0.44（不顯著）", "否定"],
    ["投影層沒對齊好", "H2 / I2（兩階段訓練）", "−3.24* / −2.46*", "否定，反而退步"],
    ["教師不夠強", "D3（mix 教師）", "與 D2 無顯著差異", "否定"],
], [3.8, 3.8, 4.2, 4.2])
para("兩階段訓練退步的原因很清楚：第一階段只用 COCO 圖說訓練投影層，結束時 COCO 已有 131 分，但 TextVQA 只剩 19、DocVQA 只剩 3。"
     "寫圖說只需要粗略語意，投影層學到「只保留圖說需要的資訊」，第二階段又拉不回來。")
para("綜合以上，最一致的解釋是：**只要經過空間池化，PaliGemma 在原生 14px patch 上學到的讀字能力就會受損；"
     "11 萬筆資料加上 LoRA 不足以重新學會，而蒸餾只能教學生「怎麼使用看得到的資訊」，無法補回輸入中已經不存在的細節**。")
figure("fig5_token_cliff.png", "視覺 token 數與 DocVQA：落差來自「有沒有池化」", 12.5)
h("4.5 沒訓練過的任務：蒸餾減輕標註習慣的過度擬合（Q4）", 2)
table("未訓練任務的成績", ["模型", "ChartQA", "GQA", "OK-VQA"], [
    ["mix-448（教師，參考上限）", "49.16", "65.32", "61.92"],
    ["pt-448 原廠，不微調", "4.96", "38.28", "32.17"],
    ["B（448）", "44.68", "36.40", "34.63"],
    ["C（不蒸餾）", "33.48", "34.84", "32.29"],
    ["D2（B 教師）", "34.20", "39.84", "37.71"],
    ["**D3（mix 教師）**", "33.52", "**43.80**", "**41.71**"],
    ["A（224）", "27.64", "36.44", "36.27"],
    ["A-mixKD", "29.16", "**44.32**", "**44.40**"],
    ["C10（10% 資料，不蒸餾）", "29.52", "44.72", "42.54"],
], [6, 3.3, 3.3, 3.3])
para("蒸餾在 GQA 帶來 +8.96（D3 − C，顯著），224 也有 +7.88（A-mixKD − A，顯著）。進一步檢查答案後發現，"
     "C 在 GQA 有 **31.5%** 的題目回答「answering does not require reading text…」或「unanswerable」。"
     "這是 TextVQA 標註者在題目不需讀字時填寫的標籤，模型在 CE 訓練中學到「不需讀字就拒答」的習慣。"
     "蒸餾後拒答率降為 19.4%（D2）與 8.6%（D3）；OK-VQA 也從 37.9% 降為 15.9%。")
table("拒答率與「所有模型都沒有拒答的題目」上的成績", ["模型", "拒答率", "全部題目", "無拒答題目"], [
    ["GQA：pt-448 原廠", "0%", "38.28", "47.36"],
    ["GQA：C", "31.5%", "34.84", "51.56"],
    ["GQA：D2", "19.4%", "39.84", "52.40"],
    ["GQA：D3", "8.6%", "43.80", "53.25"],
    ["OK-VQA：C", "37.9%", "32.29", "52.83"],
    ["OK-VQA：D3", "15.9%", "41.71", "53.98"],
], [4.6, 3.4, 3.4, 3.4], note="無拒答題目：GQA 1,664 / 2,500 題，OK-VQA 3,054 / 5,046 題。")
para("在沒有拒答的題目上，蒸餾只多約 1～2 分。因此**蒸餾在未訓練任務上的進步，主要來自減少拒答，而非推理能力本身變好**；"
     "微調其實有提升答題能力（無拒答題目上 C 比原廠高 4 分），但同時帶入了訓練資料的標註習慣。"
     "C10 只訓練 10% 資料，拒答習慣較輕，所以未訓練任務的成績反而較高；D3 則同時保有完整資料的 TextVQA 成績（67.7，C10 為 63.0）"
     "與接近 C10 的泛化表現。這與 Learning without Forgetting [19] 以蒸餾保留原有行為的觀點一致。")
figure("fig6_heldout_refusal.png", "GQA：全部題目與無拒答題目的成績")
figure("fig7_indomain_vs_heldout.png", "訓練任務（TextVQA）與未訓練任務（OK-VQA）的取捨", 12.5)
h("4.6 綜合比較：壓縮加蒸餾 vs 224 加蒸餾", 2)
table("D3 − A-mixKD（同樣使用 mix 教師、同樣 256 個 token；* 顯著）",
      ["TextVQA", "DocVQA", "ChartQA", "GQA", "POPE", "COCO"],
      [["+8.84*", "+8.51*", "+4.36*", "−0.52", "−1.07*", "−1.82*"]], [2.6, 2.6, 2.6, 2.6, 2.6, 2.6])
para("LDP-v2 在需要細節的任務上（含未訓練過的 ChartQA）穩定勝出，在一般場景推理（GQA）上打平，"
     "在物件幻覺與圖說上略差。")
h("4.7 補上論文的兩層 MLP（M / M-KD）", 2)
para("MobileVLM V2 的 LDP-v2 第一步是 Linear → GELU → Linear 的兩層 MLP，先前版本為了暖啟動簡化成一層線性。"
     "但一層線性與平均池化可以交換順序（W · 平均(x) = 平均(W · x)），等於投影層完全無法決定池化時要保留哪些資訊。"
     "因此我們改為「原廠 Linear(x) + MLP(x)」：MLP 的最後一層初始化為 0，第 0 步輸出與原本完全相同（測試確認），"
     "暖啟動仍然成立，而 GELU 讓投影層可以在池化前做非線性轉換。投影層參數由約 268 萬增為約 1,065 萬。"
     "M 為只用 CE 訓練，M-KD 為加上 mix 教師蒸餾，其餘設定與 C、D3 相同。")
para("由於時間有限，M 與 M-KD 的 COCO、POPE、OK-VQA 只評測 1,000 題子集；下表所有模型都以**同一批題目**重新計分，"
     "所以這些欄位的數字與前面完整資料集的結果略有不同，不能混用。另外新增「長輸出 OCR」評測：DocVQA 驗證集 500 頁，"
     "以 PaliGemma 預訓練的「ocr」提示要求模型讀出頁面文字，參考答案取官方 OCR 結果的前 200 字元，以 ROUGE-L 計分。")
table("所有模型在同一批題目上的成績（COCO、POPE、OK-VQA 為 1,000 題子集）",
      ["模型", "TextVQA", "DocVQA", "ChartQA", "GQA", "COCO", "POPE", "OK-VQA", "OCR"], [
          ["A（224）", "59.76", "40.56", "27.64", "36.44", "141.69", "88.21", "34.76", "24.04"],
          ["A-mixKD", "58.90", "40.76", "29.16", "44.32", "143.05", "88.67", "43.50", "23.13"],
          ["C（LDP-v2）", "68.65", "48.57", "33.48", "34.84", "138.93", "86.04", "31.00", "36.02"],
          ["D3（C + mix KD）", "67.73", "49.28", "33.52", "43.80", "140.11", "87.21", "40.30", "28.26"],
          ["**M（+ 兩層 MLP）**", "68.61", "50.60", "34.80", "36.56", "139.13", "83.64", "32.68", "38.34"],
          ["**M-KD（M + mix KD）**", "68.69", "51.14", "36.84", "44.12", "140.30", "86.99", "40.98", "25.29"],
          ["B（448）", "74.24", "73.27", "44.68", "36.40", "142.13", "87.11", "34.28", "68.80"],
          ["mix-448（教師）", "—", "—", "49.16", "65.32", "—", "89.06", "60.74", "68.17"],
      ], [2.6] + [1.68] * 8, size=9,
      note="POPE 為 F1；顯著性檢定以逐題準確率計算。mix-448 只評測未訓練任務與 OCR。")
table("兩層 MLP 與蒸餾的配對比較（* 表示 p < 0.05）",
      ["比較", "TextVQA", "DocVQA", "ChartQA", "GQA", "POPE", "OK-VQA", "OCR"], [
          ["M − C（MLP 的效果）", "−0.04", "+2.04*", "+1.32", "+1.72*", "−1.60*", "—", "+2.32*"],
          ["M-KD − M（蒸餾的效果）", "+0.08", "+0.53", "+2.04*", "+7.56*", "+2.40*", "—", "—"],
          ["M − A（皆不蒸餾）", "+8.85*", "+10.04*", "+7.16*", "+0.12", "−3.10*", "−2.08", "+14.30*"],
          ["M-KD − A-mixKD（皆蒸餾）", "+9.80*", "+10.38*", "+7.68*", "−0.20", "−1.20", "−2.52*", "+2.16*"],
      ], [3.6] + [1.78] * 7, size=9, note="— 表示未做檢定。ChartQA 的 M − C 為 p = 0.066。")
para("**兩層 MLP 有效且幾乎不增加成本**：M 比 C 在 DocVQA +2.04、GQA +1.72、長輸出 OCR +2.32（皆顯著），ChartQA +1.32（接近顯著），"
     "只有 POPE −1.60。M 是目前 256 token 模型中 DocVQA 最高的。")
para("**蒸餾在 MLP 架構上的效果比單層版明顯**：M-KD − M 在 ChartQA +2.04、POPE +2.40、GQA +7.56（皆顯著），而 D3 − C 在 ChartQA 只有 +0.04。"
     "最值得注意的是 POPE：不蒸餾時 M 比 224 低 3.10 分（顯著），蒸餾後差距縮小為 1.20 且不再顯著，也就是**蒸餾補回了壓縮造成的物件幻覺劣勢**。"
     "同樣使用蒸餾時，MLP 版領先 224 的幅度（DocVQA +10.38、ChartQA +7.68）也大於單層版（+8.51、+4.36）。"
     "不過 DocVQA 上蒸餾仍只有 +0.53（不顯著），與 448 的落差（約 22 分）依然存在，第 4.4 節的結論不變。")
para("拒答分析與單層版一致：GQA 拒答率由 M 的 28.6% 降為 M-KD 的 7.8%，OK-VQA 由 37.2% 降為 17.0%；"
     "在所有模型都沒有拒答的題目上，M-KD 只比 M 多 0.9（GQA）與 0.3（OK-VQA）分。因此 GQA、OK-VQA 的進步仍主要來自減少拒答，"
     "而 ChartQA 與 POPE 的進步與拒答無關，是蒸餾在 MLP 架構上的額外效果。")
figure("fig8_mlp_2x2.png", "加上兩層 MLP 後的 2×2 比較", 16)
h("4.8 長輸出 OCR：蒸餾的副作用", 2)
para("長輸出 OCR 是唯一蒸餾明顯退步的任務（M-KD 比 M 低 13 分）。我們把 ROUGE-L 拆成 precision（寫出的字有多少是對的）"
     "與 recall（涵蓋了多少參考文字），並統計輸出長度：")
table("長輸出 OCR 細項（DocVQA 驗證集 500 頁）", ["模型", "ROUGE-L", "precision", "recall", "平均輸出 token", "寫不到一半就停"], [
    ["C", "36.02", "40.7", "33.9", "66.5", "10.0%"],
    ["D3（C + KD）", "28.26", "52.8", "23.2", "35.1", "55.6%"],
    ["M", "38.34", "42.7", "36.3", "66.6", "8.8%"],
    ["M-KD", "25.29", "**58.0**", "20.0", "28.7", "**65.4%**"],
    ["B（448）", "68.80", "71.4", "67.0", "70.5", "1.0%"],
    ["mix-448（教師）", "68.17", "—", "—", "71.2", "—"],
], [3.6, 2.2, 2.2, 2.2, 2.8, 3.0])
para("蒸餾後模型寫出的字**更準**（precision 42.7 → 58.0），但 65% 的頁面寫不到參考文字的一半就結束，所以分數下降。"
     "教師 mix-448 自己在這個任務上的輸出長度正常（平均 71 個 token，ROUGE-L 68.17，與 B 相當），"
     "因此提早停筆並非模仿教師的 OCR 行為，而是因為蒸餾資料全部是短答案（VQA 單字答案、單句圖說）："
     "學生在答案位置學到教師「答完就結束」的高信心，並把這個習慣帶到長輸出任務。"
     "這表示蒸餾的效果受限於蒸餾資料的輸出型態；若要保留長輸出能力，蒸餾資料應包含長輸出任務。"
     "另外，448 與所有 256 token 模型之間有約 30 分的差距，是所有任務中最大的，說明讀整頁文字最依賴解析度。")
h("4.9 最終推論成本", 2)
table("推論成本（fp16、單張 RTX 6000、50 次平均）",
      ["模型", "首字延遲 b1", "首字延遲 b8", "KV cache b8", "記憶體峰值 b8", "吞吐量 b8"], [
          ["A（224，256）", "82 ms", "280 ms", "217 MB", "6.06 GB", "127 tok/s"],
          ["C（LDP-v2，256）", "91 ms", "548 ms", "217 MB", "6.78 GB", "136 tok/s"],
          ["**M（+ MLP，256）**", "92 ms", "566 ms", "217 MB", "6.80 GB", "135 tok/s"],
          ["B（448，1,024）", "189 ms", "1,415 ms", "841 MB", "7.31 GB", "93 tok/s"],
      ], [3.8, 2.4, 2.4, 2.4, 2.6, 2.4])
para("兩層 MLP 只作用在影像 token 上、且只在讀圖時執行一次，延遲只增加 2～3%、記憶體 +0.02 GB；蒸餾不改變架構，M-KD 的成本與 M 相同。"
     "與 448 相比，M 的首字延遲快 2.1～2.5 倍、KV cache 只有 1/4、batch 8 吞吐量多約 46%。"
     "評測時也記錄了記憶體與延遲，但那時權重為 fp32（約 12 GB，掩蓋了 token 數的差異），且各模型輸出長度不同，"
     "所以只作參考，成本比較以本表為準。本次量測與 4.2 節為不同時間的量測，絕對數值略有差異。")

# ---------------------------------------------------------------- 5
h("五、結論與未來方向", 1)
h("5.1 結論", 2)
bullets([
    "**LDP-v2 在相同 token 預算下優於降低解析度**：TextVQA +8.9、DocVQA +8.0、ChartQA +4～6，推論延遲為 448 的一半，但比 224 貴約 1.3 倍。",
    "**壓縮損失的細節，蒸餾補不回來**：蒸餾只補回 1～2 分，且只對壓縮過的學生有效；更強的教師、兩階段訓練、pixel unshuffle、多訓練一輪都無法縮小 DocVQA 約 25 分的落差。瓶頸在輸入端的資訊損失。",
    "**蒸餾的實際價值是保留泛化能力**：CE 微調會讓模型染上訓練標註的習慣（拒答），蒸餾可大幅減輕，使未訓練任務 GQA +9、OK-VQA +9；教師越一般化，效果越大。蒸餾只增加訓練成本，推論成本不變。",
    "**資料量小時，保留預訓練的對齊比從頭學更重要**：暖啟動（+2.4）大於蒸餾，照論文的兩階段訓練反而退步約 3 分。",
    "**論文的兩層 MLP 值得加上**：DocVQA +2.0、OCR +2.3，成本幾乎為零；在此架構上蒸餾也補回了 POPE 的幻覺劣勢（與 224 的差距由 −3.1* 縮為 −1.2）與 ChartQA +2.0。",
    "**蒸餾的副作用**：只用短答案資料蒸餾，學生在長輸出 OCR 上提早停筆（M-KD 比 M 低 13 分），雖然寫出的字更準（precision +15）。",
])
h("5.2 研究限制", 2)
bullets([
    "訓練只有 1 epoch、約 11 萬筆，LLM 僅用 LoRA r = 16，遠少於 MobileVLM V2 的數百萬筆與全參數微調。",
    "每組只跑一個隨機種子；bootstrap 只反映評測樣本的變異，不含訓練隨機性。",
    "mix 教師在微調時看過 TextVQA、DocVQA、COCO 的訓練集，ChartQA、GQA、OK-VQA 也可能在其訓練資料中；學生則都沒有用這些未訓練任務訓練。",
    "GQA 只抽樣 2,500 題；M / M-KD 的 COCO、POPE、OK-VQA 只評測 1,000 題子集；CHAIR 使用精簡同義詞表，數值不能與論文直接比較。",
    "蒸餾權重與溫度未調參；logit KD 只保留教師 top-64。",
])
h("5.3 改進方向", 2)
bullets([
    "**清理訓練標註**：移除或改寫 TextVQA 中「answering does not require reading text」與「unanswerable」的樣本，可直接減少拒答，成本極低。",
    "**讓教師產生資料**（序列層級蒸餾 [17]）：以 mix 教師標註大量無標註的文件、圖表影像。實驗顯示資料量是最大的槓桿（10% → 100% 使 DocVQA +9.5），這種用法比模仿機率分布更能針對瓶頸。",
    "**依內容壓縮**：如 VisionZip [12]、H-Reducer [14]，把 token 預算留給文字區域，而非對所有區域一視同仁地平均。",
    "**讓視覺編碼器適應壓縮**：SigLIP 加 LoRA 或全參數微調，讓特徵在池化前就把細節集中；已準備好實驗，因時間未執行。",
    "**蒸餾資料加入長輸出任務**：例如讓教師對文件頁面產生 OCR 或長描述，避免學生學到提早結束。",
    "**更大的訓練規模**：全參數微調 LLM（需更大顯存）與更多 OCR、文件、圖表資料。",
])

# ---------------------------------------------------------------- appendix
h("附錄：實作上遇到的問題與解決", 1)
table("主要問題與解決方式", ["問題", "原因", "解決"], [
    ["評測與訓練 OOM", "batch 16 × 1,024 個影像 token + fp32 權重超過 24 GB", "448 用 batch 4、256 token 模型用 8，設定 expandable_segments"],
    ["padding 方向造成位置偏移", "PaliGemma 以 arange 產生位置", "訓練與抽取用右側、生成用左側 padding"],
    ["抽取教師目標時程式中止", "最後的同步等待過久觸發 NCCL watchdog", "設計成可接續（跳過已完成檔案），移除最後的同步"],
    ["速度測試不合理地 OOM", "誤算整段序列 257k 維 logits 與 loss", "logits_to_keep = 1 並移除 labels，重新量測"],
    ["懷疑蒸餾程式錯誤", "蒸餾幾乎沒效果", "以「教師比自己」診斷，確認對齊正確"],
    ["訓練機重新開機", "長時間實驗中斷", "腳本可接續：已完成的步驟自動跳過，訓練改為每 200 步存檔"],
    ["只剩一晚可評測", "完整評測一組約 3 小時", "部分任務抽 1,000 題子集，比較時所有模型改用同一批題目重新計分"],
], [4, 5.6, 6.4])

# ---------------------------------------------------------------- refs
h("參考文獻", 1)
refs = [
    "X. Chu et al., “MobileVLM: A fast, strong and open vision language assistant for mobile devices,” arXiv:2312.16886, 2023.",
    "X. Chu et al., “MobileVLM V2: Faster and stronger baseline for vision language model,” arXiv:2402.03766, 2024.",
    "A. Steiner et al., “PaliGemma 2: A family of versatile VLMs for transfer,” arXiv:2412.03555, 2024.",
    "L. Beyer et al., “PaliGemma: A versatile 3B VLM for transfer,” arXiv:2407.07726, 2024.",
    "H. Liu, C. Li, Q. Wu, and Y. J. Lee, “Visual instruction tuning,” in Proc. NeurIPS, 2023.",
    "X. Zhai, B. Mustafa, A. Kolesnikov, and L. Beyer, “Sigmoid loss for language image pre-training,” in Proc. ICCV, 2023.",
    "Gemma Team, “Gemma 2: Improving open language models at a practical size,” arXiv:2408.00118, 2024.",
    "X. Chu et al., “Conditional positional encodings for vision transformers,” in Proc. ICLR, 2023.",
    "Z. Chen et al., “How far are we to GPT-4V? Closing the gap to commercial multimodal models with open-source suites,” arXiv:2404.16821, 2024.",
    "P. Wang et al., “Qwen2-VL: Enhancing vision-language model’s perception of the world at any resolution,” arXiv:2409.12191, 2024.",
    "L. Yao et al., “DeCo: Decoupling token compression from semantic abstraction in multimodal large language models,” arXiv:2405.20985, 2024.",
    "S. Yang et al., “VisionZip: Longer is better but not necessary in vision language models,” in Proc. CVPR, 2025.",
    "D. Lopez-Paz, L. Bottou, B. Schölkopf, and V. Vapnik, “Unifying distillation and privileged information,” in Proc. ICLR, 2016.",
    "A. Hu et al., “mPLUG-DocOwl 1.5: Unified structure learning for OCR-free document understanding,” in Findings of EMNLP, 2024.",
    "G. Hinton, O. Vinyals, and J. Dean, “Distilling the knowledge in a neural network,” arXiv:1503.02531, 2015.",
    "A. Romero et al., “FitNets: Hints for thin deep nets,” in Proc. ICLR, 2015.",
    "Y. Kim and A. M. Rush, “Sequence-level knowledge distillation,” in Proc. EMNLP, 2016.",
    "T. Furlanello et al., “Born again neural networks,” in Proc. ICML, 2018.",
    "Z. Li and D. Hoiem, “Learning without forgetting,” in Proc. ECCV, 2016.",
    "J. Kirkpatrick et al., “Overcoming catastrophic forgetting in neural networks,” PNAS, vol. 114, no. 13, 2017.",
    "S. Stanton et al., “Does knowledge distillation really work?,” in Proc. NeurIPS, 2021.",
    "E. J. Hu et al., “LoRA: Low-rank adaptation of large language models,” in Proc. ICLR, 2022.",
    "A. Singh et al., “Towards VQA models that can read,” in Proc. CVPR, 2019.",
    "M. Mathew, D. Karatzas, and C. V. Jawahar, “DocVQA: A dataset for VQA on document images,” in Proc. WACV, 2021.",
    "A. F. Biten et al., “Scene text visual question answering,” in Proc. ICCV, 2019.",
    "X. Chen et al., “Microsoft COCO captions: Data collection and evaluation server,” arXiv:1504.00325, 2015.",
    "A. Karpathy and L. Fei-Fei, “Deep visual-semantic alignments for generating image descriptions,” in Proc. CVPR, 2015.",
    "R. Vedantam, C. L. Zitnick, and D. Parikh, “CIDEr: Consensus-based image description evaluation,” in Proc. CVPR, 2015.",
    "Y. Li et al., “Evaluating object hallucination in large vision-language models,” in Proc. EMNLP, 2023.",
    "A. Rohrbach et al., “Object hallucination in image captioning,” in Proc. EMNLP, 2018.",
    "A. Masry et al., “ChartQA: A benchmark for question answering about charts with visual and logical reasoning,” in Findings of ACL, 2022.",
    "D. A. Hudson and C. D. Manning, “GQA: A new dataset for real-world visual reasoning and compositional question answering,” in Proc. CVPR, 2019.",
    "K. Marino et al., “OK-VQA: A visual question answering benchmark requiring external knowledge,” in Proc. CVPR, 2019.",
    "P. Koehn, “Statistical significance tests for machine translation evaluation,” in Proc. EMNLP, 2004.",
]
for i, ref in enumerate(refs, 1):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.9)
    p.paragraph_format.first_line_indent = Cm(-0.9)
    p.paragraph_format.space_after = Pt(3)
    r = p.add_run(f"[{i}]\t{ref}")
    set_font(r, 10.5)

# page numbers in the footer
fp = sec.footer.paragraphs[0]
fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = fp.add_run()
for tag, text in (("begin", None), (None, "PAGE"), ("end", None)):
    if tag:
        el = OxmlElement("w:fldChar")
        el.set(qn("w:fldCharType"), tag)
    else:
        el = OxmlElement("w:instrText")
        el.set(qn("xml:space"), "preserve")
        el.text = text
    run._r.append(el)
set_font(run, 10)

out = os.path.join(HERE, "專題總結報告.docx")
doc.save(out)
print("wrote", out)
