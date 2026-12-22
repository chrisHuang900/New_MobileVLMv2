"""Presentation deck (16:9, 標楷體).  python report/make_slides.py  ->  report/專題簡報.pptx"""
import os

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "figures")
FONT = "標楷體"
INK, MUTED, ACCENT, TINT, LINE = "1F2328", "5B6068", "1C5AA6", "EEF3FA", "C9CDD3"
W, H = 13.333, 7.5

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W), Inches(H)
BLANK = prs.slide_layouts[6]


def style(run, size, bold=False, color=INK):
    run.font.size, run.font.bold = Pt(size), bold
    run.font.color.rgb = RGBColor.from_string(color)
    run.font.name = FONT
    rpr = run._r.get_or_add_rPr()
    for tag in ("a:ea", "a:cs"):
        el = rpr.find(qn(tag))
        if el is None:
            el = rpr.makeelement(qn(tag), {})
            rpr.append(el)
        el.set("typeface", FONT)


def text(slide, x, y, w, h, lines, size=18, color=INK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
         gap=8):
    """lines: str or list of str / (str, opts) ; '**' toggles bold inside a line."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap, tf.vertical_anchor = True, anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    for i, line in enumerate([lines] if isinstance(lines, str) else lines):
        opts = {}
        if isinstance(line, tuple):
            line, opts = line
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = opts.get("align", align)
        p.space_after = Pt(opts.get("gap", gap))
        if opts.get("bullet"):
            line = "・" + line  # CJK middle dot keeps the bullet in the same font
        for j, part in enumerate(line.split("**")):
            if part:
                r = p.add_run()
                r.text = part
                style(r, opts.get("size", size), bold or bool(j % 2) or opts.get("bold", False),
                      opts.get("color", ACCENT if j % 2 and not bold else color))
    return tb


def title(slide, t, sub=None):
    text(slide, 0.6, 0.45, W - 1.2, 0.8, t, size=32, bold=True)
    if sub:
        text(slide, 0.6, 1.2, W - 1.2, 0.5, sub, size=16, color=MUTED)


def box(slide, x, y, w, h, fill=TINT, line=None):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.adjustments[0] = 0.08
    s.fill.solid()
    s.fill.fore_color.rgb = RGBColor.from_string(fill)
    if line:
        s.line.color.rgb = RGBColor.from_string(line)
    else:
        s.line.fill.background()
    s.shadow.inherit = False
    return s


def arrow(slide, x, y, w=0.45):
    s = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(0.32))
    s.fill.solid()
    s.fill.fore_color.rgb = RGBColor.from_string(LINE)
    s.line.fill.background()


def picture(slide, name, x, y, w=None, h=None):
    """Fit inside w x h keeping aspect ratio, centred in that area."""
    iw, ih = Image.open(os.path.join(FIG, name)).size
    scale = min(w / iw, h / ih)
    pw, ph = iw * scale, ih * scale
    slide.shapes.add_picture(os.path.join(FIG, name), Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2),
                             Inches(pw), Inches(ph))


def table(slide, x, y, w, rows, col_w, size=14, row_h=0.42, bold_rows=()):
    shp = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(row_h * len(rows)))
    tbl = shp.table
    tbl.first_row = True
    for c, cw in enumerate(col_w):
        tbl.columns[c].width = Inches(cw)
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            cell = tbl.cell(r, c)
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor.from_string("E3E8EF" if r == 0 else ("F7F8FA" if r % 2 else "FFFFFF"))
            cell.margin_left = cell.margin_right = Inches(0.08)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER
            run = p.add_run()
            run.text = str(val)
            style(run, size, r == 0 or r in bold_rows)
    return tbl


def notes(slide, t):
    slide.notes_slide.notes_text_frame.text = t


def new():
    return prs.slides.add_slide(BLANK)


# 1 title
s = new()
text(s, 0.9, 2.2, W - 1.8, 1.2, "視覺 Token 壓縮下知識蒸餾的效果與極限", size=40, bold=True)
text(s, 0.9, 3.35, W - 1.8, 0.6, "以 LDP-v2 壓縮 PaliGemma2-3B（448）為例", size=22, color=MUTED)
text(s, 0.9, 5.3, W - 1.8, 0.9, ["報告人：【　　　　】　　指導教授：【　　　　】", "2026 年 12 月 23 日"], size=16, color=MUTED)
notes(s, "開場：這個專題研究的是，把視覺 token 壓縮之後，能不能用知識蒸餾把損失補回來。")

# 2 motivation: big numbers
s = new()
title(s, "研究動機：解析度越高，token 越多")
for i, (big, label, sub) in enumerate((("256", "個影像 token", "224 解析度"), ("1,024", "個影像 token", "448 解析度"),
                                       ("2.7×", "首字延遲", "448 vs 224（67 → 183 ms）"))):
    x = 0.8 + i * 4.0
    box(s, x, 2.0, 3.6, 2.6)
    text(s, x, 2.25, 3.6, 1.2, big, size=60, bold=True, color=ACCENT if i else INK, align=PP_ALIGN.CENTER)
    text(s, x, 3.45, 3.6, 0.5, label, size=20, align=PP_ALIGN.CENTER)
    text(s, x, 3.95, 3.6, 0.5, sub, size=15, color=MUTED, align=PP_ALIGN.CENTER)
text(s, 0.8, 5.1, W - 1.6, 1.6, [
    "高解析度才看得清小字（文件、場景文字），但 token 變 4 倍，延遲與記憶體都上升",
    "想法：用 **LDP-v2** 把 448 的 1,024 個 token 壓成 256 個，再讓**未壓縮的模型當教師**做知識蒸餾，補回損失",
], size=18)
notes(s, "PaliGemma 2 論文指出文字與文件任務最受益於高解析度。但 448 的 token 是 224 的四倍。"
         "我們想在 224 的 token 成本下，保留 448 的好處。")

# 3 research questions
s = new()
title(s, "研究問題")
qs = (("Q1", "同樣 256 個 token，「448 + LDP-v2」比直接用 224 好嗎？"),
      ("Q2", "知識蒸餾能補回多少壓縮損失？教師強度、初始化、資料量的影響？"),
      ("Q3", "補不回來的話，瓶頸在哪裡？"),
      ("Q4", "蒸餾對沒訓練過的任務有什麼影響？"),
      ("Q5", "補上論文的兩層 MLP 後，結論會改變嗎？"))
for i, (q, t) in enumerate(qs):
    y = 1.6 + i * 1.08
    c = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(0.9), Inches(y), Inches(0.85), Inches(0.85))
    c.fill.solid()
    c.fill.fore_color.rgb = RGBColor.from_string(ACCENT)
    c.line.fill.background()
    tf = c.text_frame
    tf.paragraphs[0].alignment = PP_ALIGN.CENTER
    r = tf.paragraphs[0].add_run()
    r.text = q
    style(r, 18, True, "FFFFFF")
    text(s, 2.0, y + 0.12, 10, 0.7, t, size=22)

# 4 method: LDP-v2 flow
s = new()
title(s, "方法一：LDP-v2 投影層", "取代 PaliGemma2 原本的一層線性投影")
steps = (("SigLIP", "1,024 × 1,152"), ("線性投影", "1,152 → 2,304"), ("2×2 平均池化", "32×32 → 16×16"),
         ("PEG", "3×3 卷積＋殘差"), ("Gemma2", "256 個 token"))
for i, (a, b) in enumerate(steps):
    x = 0.6 + i * 2.5
    box(s, x, 2.2, 2.0, 1.4, fill="FFFFFF" if i in (0, 4) else TINT, line=LINE)
    text(s, x, 2.35, 2.0, 0.5, a, size=20, bold=True, align=PP_ALIGN.CENTER)
    text(s, x, 2.95, 2.0, 0.5, b, size=15, color=MUTED, align=PP_ALIGN.CENTER)
    if i < 4:
        arrow(s, x + 2.02, 2.75)
text(s, 0.8, 4.2, W - 1.6, 2.6, [
    ("**暖啟動**：線性層複製原廠投影層權重，PEG 初始化為 0", {"bullet": True}),
    ("→ 訓練第 0 步，輸出＝原本 token 的 2×2 平均，Gemma2 一開始就看得懂", {"color": MUTED, "size": 16}),
    ("論文用隨機初始化＋數百萬筆資料；我們只有 11 萬筆，所以以暖啟動為主（另做隨機對照）", {"bullet": True}),
    ("變體：pixel unshuffle（2×2 串接成 4,608 維再投影，理論上不丟資訊）", {"bullet": True}),
], size=18)

# 5 method: KD
s = new()
title(s, "方法二：特權資訊蒸餾", "教師與學生共用同一個 Gemma2，只差在看到的影像 token 數")
box(s, 0.8, 1.9, 4.6, 2.0, line=LINE)
text(s, 0.8, 2.05, 4.6, 1.8, ["教師（看 1,024 個 token）", ("B：同樣資料微調的 448", {"size": 16, "color": MUTED}),
                              ("mix：Google 多任務微調版（強教師）", {"size": 16, "color": MUTED})],
     size=20, bold=True, align=PP_ALIGN.CENTER)
arrow(s, 5.55, 2.75, 0.8)
box(s, 6.5, 1.9, 4.6, 2.0, line=LINE)
text(s, 6.5, 2.05, 4.6, 1.8, ["學生（看 256 個 token）", ("448 + LDP-v2 或 224", {"size": 16, "color": MUTED})],
     size=20, bold=True, align=PP_ALIGN.CENTER)
text(s, 0.8, 4.3, W - 1.6, 2.6, [
    ("**Logit KD**：答案位置，對教師 top-64 機率做 KL（T = 2）", {"bullet": True}),
    ("**Hidden KD**：第 6/13/19/25 層、文字位置的 cosine 距離（token 數不同也能對齊）", {"bullet": True}),
    ("總損失 = 0.5 × CE + 0.5 × KL + 1.0 × hidden；教師輸出離線抽取一次（約 80 GB）", {"bullet": True}),
    ("訓練：LoRA r=16（約 2,342 萬參數）＋整個投影層，114,065 筆，1 epoch，2× RTX 6000", {"bullet": True}),
], size=18)

# 6 experiment design
s = new()
title(s, "實驗設計：20 餘組，配對 bootstrap 檢定顯著性")
table(s, 0.8, 1.6, W - 1.6, [
    ["組別", "設定", "回答的問題"],
    ["A / B", "224 / 448 不壓縮", "對照組、上界"],
    ["C / D2 / D3", "LDP-v2；+B 教師；+mix 教師", "主要方法、教師強度"],
    ["A-KD / A-mixKD", "224 + 同樣的蒸餾", "2×2 比較"],
    ["C-rand、F、C576、E2", "隨機初始化、unshuffle、576 token、多訓練一輪", "瓶頸在哪裡"],
    ["H2 / I2", "兩階段訓練（先只訓練投影層）", "照論文流程"],
    ["C10 / D2-10 / D3-10", "只用 10% 資料", "資料少時蒸餾的價值"],
    ["M / M-KD", "LDP-v2 + 論文的兩層 MLP；+mix 教師", "補上原文架構"],
], [3.2, 5.6, 2.93], size=16, row_h=0.56)
text(s, 0.8, 6.15, W - 1.6, 0.6, "評測：TextVQA、DocVQA、COCO（訓練過）；POPE、ChartQA、GQA、OK-VQA、長輸出 OCR（沒訓練過）",
     size=16, color=MUTED)

# 7 Q1 results
s = new()
title(s, "Q1：同樣 256 個 token，LDP-v2 在文字任務明顯勝出")
picture(s, "fig2_2x2.png", 0.5, 1.5, 8.4, 5.4)
text(s, 9.2, 1.9, 3.7, 4.8, [
    ("C − A", {"bold": True, "size": 20}),
    ("TextVQA **+8.9**", {"bullet": True}), ("DocVQA **+8.0**", {"bullet": True}),
    ("ChartQA（沒訓練過）**+5.8**", {"bullet": True}),
    ("代價", {"bold": True, "size": 20}),
    ("COCO −1.8、POPE −1.5", {"bullet": True}),
    ("POPE：漏看物件（recall 低），不是捏造", {"bullet": True, "color": MUTED, "size": 15}),
], size=18)

# 8 cost
s = new()
title(s, "推論成本：延遲是 448 的一半，但比 224 貴")
picture(s, "fig4_batch_scaling.png", 0.5, 1.5, 8.6, 5.3)
table(s, 9.4, 1.9, 3.4, [["模型", "首字延遲"], ["A（224）", "67 ms"], ["C（LDP-v2）", "90 ms"],
                         ["C576", "117 ms"], ["B（448）", "183 ms"]], [1.9, 1.5], size=15, row_h=0.5, bold_rows=(2,))
text(s, 9.4, 4.7, 3.4, 2.0, "SigLIP 仍要處理 448 影像，大 batch 時記憶體主要花在視覺編碼器", size=15, color=MUTED)

# 9 Q2 KD effect
s = new()
title(s, "Q2：蒸餾只補回 1～2 分，而且只對壓縮過的學生有效")
picture(s, "fig3_kd_effect.png", 0.5, 1.5, 7.6, 5.3)
table(s, 8.4, 1.7, 4.4, [["比較", "DocVQA"], ["D2 − C（B 教師）", "+1.02*"], ["D3 − C（mix 教師）", "+0.71"],
                         ["A-KD − A（224）", "+0.57"], ["C − C-rand（暖啟動）", "+2.19*"],
                         ["C − C10（資料 ×10）", "+9.54*"]], [2.9, 1.5], size=15, row_h=0.5)
text(s, 8.4, 5.0, 4.4, 1.8, ["更強的教師沒有更好", "暖啟動、資料量的影響都比蒸餾大"], size=16, color=MUTED)

# 10 Q3 why not
s = new()
title(s, "Q3：DocVQA 落差 25 分，逐一排除假設")
table(s, 0.6, 1.6, 7.4, [
    ["假設", "實驗", "結果"],
    ["蒸餾程式寫錯", "教師比自己", "對齊正確 ✗"],
    ["平均池化丟資訊", "pixel unshuffle", "−2.08 ✗"],
    ["token 不夠", "576 個 token", "+5.14 只補 21%"],
    ["訓練不夠", "多訓練一輪", "+0.44 ✗"],
    ["投影層沒對齊", "兩階段訓練", "−2.5～−3.2 ✗"],
    ["教師不夠強", "mix 教師", "無顯著差異 ✗"],
], [2.5, 2.5, 2.4], size=16, row_h=0.62)
picture(s, "fig5_token_cliff.png", 8.2, 1.6, 4.7, 3.2)
text(s, 8.2, 5.0, 4.7, 1.9, ["結論：池化後細節已不在輸入中",
                             ("蒸餾能教「怎麼用看得到的資訊」，補不回看不到的資訊", {"color": MUTED, "size": 16})],
     size=18, bold=True)

# 11 Q4 refusal
s = new()
title(s, "Q4：沒訓練過的 GQA，蒸餾 +9 分，從哪裡來？")
picture(s, "fig6_heldout_refusal.png", 0.5, 1.5, 8.9, 4.2)
text(s, 0.6, 5.85, 12, 1.4, [
    "C 有 **31.5%** 題目回答 TextVQA 的標註「answering does not require reading text」（不需讀字就拒答）",
    "蒸餾把拒答率降到 **8.6%**；在沒有拒答的題目上只多約 1.7 分 → 進步主要來自**減少拒答**",
], size=17)
text(s, 9.7, 1.8, 3.2, 3.6, ["拒答率", ("GQA：C 32% → D3 9%", {"size": 16}), ("OK-VQA：C 38% → D3 16%", {"size": 16})],
     size=20, bold=True)

# 12 Q4 tradeoff
s = new()
title(s, "蒸餾讓模型兼顧訓練任務與泛化能力")
picture(s, "fig7_indomain_vs_heldout.png", 0.5, 1.5, 7.6, 5.3)
text(s, 8.5, 1.9, 4.4, 4.8, [
    ("只用 CE 訓練越多，越容易染上標註習慣", {"bullet": True}),
    ("C10（10% 資料）泛化反而比 C 好", {"bullet": True, "color": MUTED, "size": 16}),
    ("D3 同時保有：", {"bullet": True}),
    ("TextVQA 67.7（C10 只有 63.0）", {"size": 16, "color": MUTED}),
    ("OK-VQA 41.7（C 只有 32.3）", {"size": 16, "color": MUTED}),
    ("類似 Learning without Forgetting：蒸餾保留原本的行為", {"bullet": True}),
], size=18)

# 13 MLP method
s = new()
title(s, "補上論文的兩層 MLP（M）", "LDP-v2 原文：Linear → GELU → Linear；先前版本只用一層 Linear")
box(s, 0.8, 1.9, 5.7, 2.3, line=LINE)
text(s, 1.0, 2.05, 5.3, 2.1, [("為什麼要補", {"bold": True, "size": 20}),
                              "一層線性與平均池化可交換：", ("W · 平均(x) = 平均(W · x)", {"bold": True, "color": ACCENT}),
                              ("→ 先投影再池化，等於直接平均原始特徵，投影層沒辦法「挑」要保留的細節", {"size": 15, "color": MUTED})],
     size=17, gap=6)
box(s, 6.8, 1.9, 5.7, 2.3, line=LINE)
text(s, 7.0, 2.05, 5.3, 2.1, [("怎麼補（保留暖啟動）", {"bold": True, "size": 20}),
                              "輸出 = 原廠 Linear(x) + MLP(x)", "MLP 最後一層初始化為 0 → 第 0 步輸出不變",
                              ("投影層 268 萬 → 1,065 萬參數", {"size": 15, "color": MUTED})], size=17, gap=6)
table(s, 0.8, 4.5, 7.4, [["M − C（* 顯著）", "差距"], ["DocVQA", "+2.04*"], ["GQA（未訓練）", "+1.72*"],
                         ["長輸出 OCR（ROUGE-L）", "+2.32*"], ["ChartQA（未訓練）", "+1.32（p = 0.07）"],
                         ["POPE", "−1.60*"]], [4.6, 2.8], size=15, row_h=0.4)
text(s, 8.6, 4.6, 4.0, 2.4, [("成本幾乎為零", {"bold": True, "size": 20}),
                             ("首字延遲 91 → 92 ms", {"bullet": True}), ("記憶體 +0.02 GB", {"bullet": True}),
                             ("MLP 只在讀圖時跑一次", {"bullet": True, "color": MUTED, "size": 15})], size=17)
notes(s, "MLP 只作用在影像 token 上，而且只在 prefill 跑一次，所以解碼速度不受影響。")

# 14 MLP 2x2
s = new()
title(s, "MLP 版的 2×2：蒸餾補回了壓縮造成的幻覺劣勢")
picture(s, "fig8_mlp_2x2.png", 0.4, 1.35, W - 0.8, 4.3)
table(s, 0.8, 5.75, W - 1.6, [["比較（* 顯著）", "TextVQA", "DocVQA", "ChartQA", "GQA", "POPE", "OK-VQA"],
                              ["M − A（不蒸餾）", "+8.85*", "+10.04*", "+7.16*", "+0.12", "−3.10*", "−2.08"],
                              ["M-KD − A-mixKD（都蒸餾）", "+9.80*", "+10.38*", "+7.68*", "−0.20", "−1.20", "−2.52*"]],
      [3.9, 1.3, 1.3, 1.3, 1.3, 1.3, 1.33], size=14, row_h=0.4)
notes(s, "M 的 POPE 比 224 低 3.1 分且顯著，加上蒸餾後差距縮小為 1.2 且不顯著。"
         "同樣有蒸餾時，MLP 版在 DocVQA 領先 224 達 10.4 分（單層版 D3 − A-mixKD 為 8.5）。")

# 15 score table
s = new()
title(s, "總成績（所有模型用同一批題目重新計分）")
table(s, 0.6, 1.5, W - 1.2, [
    ["模型", "token", "TextVQA", "DocVQA", "ChartQA", "GQA", "COCO", "POPE", "OK-VQA", "長輸出 OCR"],
    ["A（224）", "256", "59.76", "40.56", "27.64", "36.44", "141.69", "88.21", "34.76", "24.04"],
    ["A-mixKD", "256", "58.90", "40.76", "29.16", "44.32", "143.05", "88.67", "43.50", "23.13"],
    ["C（LDP-v2）", "256", "68.65", "48.57", "33.48", "34.84", "138.93", "86.04", "31.00", "36.02"],
    ["D3（C + KD）", "256", "67.73", "49.28", "33.52", "43.80", "140.11", "87.21", "40.30", "28.26"],
    ["M（+ MLP）", "256", "68.61", "50.60", "34.80", "36.56", "139.13", "83.64", "32.68", "38.34"],
    ["M-KD（M + KD）", "256", "68.69", "51.14", "36.84", "44.12", "140.30", "86.99", "40.98", "25.29"],
    ["B（448）", "1,024", "74.24", "73.27", "44.68", "36.40", "142.13", "87.11", "34.28", "68.80"],
    ["mix-448（教師）", "1,024", "—", "—", "49.16", "65.32", "—", "89.06", "60.74", "68.17"],
    ["題數", "", "5,000", "5,349", "2,500", "2,500", "1,000", "1,000", "1,000", "500"],
], [2.4, 0.9, 1.1, 1.1, 1.1, 1.0, 1.1, 1.0, 1.1, 1.23], size=14, row_h=0.46, bold_rows=(6,))
text(s, 0.6, 6.3, W - 1.2, 0.8, "ChartQA、GQA、POPE、OK-VQA、長輸出 OCR 皆未訓練過；COCO、POPE、OK-VQA 為 1,000 題子集，"
     "數字與先前完整資料集的結果不能混用", size=14, color=MUTED)

# 16 long OCR
s = new()
title(s, "長輸出 OCR：蒸餾讓模型「讀得更準，但提早停筆」", "DocVQA 驗證集 500 頁，提示「ocr」，參考答案取前 200 字元")
table(s, 0.6, 1.8, 8.0, [
    ["模型", "ROUGE-L", "precision", "recall", "平均輸出", "寫不到一半"],
    ["C", "36.0", "40.7", "33.9", "67 tok", "10%"],
    ["D3（C + KD）", "28.3", "52.8", "23.2", "35 tok", "56%"],
    ["M", "38.3", "42.7", "36.3", "67 tok", "9%"],
    ["M-KD", "25.3", "58.0", "20.0", "29 tok", "65%"],
    ["B（448）", "68.8", "71.4", "67.0", "71 tok", "1%"],
    ["mix-448（教師）", "68.2", "—", "—", "71 tok", "—"],
], [2.2, 1.3, 1.3, 1.0, 1.1, 1.1], size=15, row_h=0.5)
text(s, 8.9, 1.9, 3.9, 5.0, [
    ("蒸餾後寫出的字更準", {"bullet": True}), ("precision 42.7 → 58.0", {"size": 15, "color": MUTED}),
    ("但 65% 的頁面寫不到一半就停", {"bullet": True}),
    ("教師自己寫得夠長（71 tok）", {"bullet": True}),
    ("→ 不是模仿教師，而是蒸餾只在短答案資料上做，學生學到「答完就結束」", {"size": 15, "color": MUTED}),
    ("448 與 256 token 差 30 分：讀整頁字最需要解析度", {"bullet": True}),
], size=17)

# 17 final cost
s = new()
title(s, "推論成本（最終量測）", "fp16、50 次平均、單張 RTX 6000；蒸餾不改變架構，M-KD 成本與 M 相同")
table(s, 0.8, 1.9, W - 1.6, [
    ["模型", "視覺 token", "首字延遲 b1", "首字延遲 b8", "KV cache b8", "記憶體峰值 b8", "吞吐量 b8"],
    ["A（224）", "256", "82 ms", "280 ms", "217 MB", "6.06 GB", "127 tok/s"],
    ["C（LDP-v2）", "256", "91 ms", "548 ms", "217 MB", "6.78 GB", "136 tok/s"],
    ["M（LDP-v2 + MLP）", "256", "92 ms", "566 ms", "217 MB", "6.80 GB", "135 tok/s"],
    ["B（448）", "1,024", "189 ms", "1,415 ms", "841 MB", "7.31 GB", "93 tok/s"],
], [2.6, 1.3, 1.4, 1.4, 1.5, 1.7, 1.83], size=15, row_h=0.6, bold_rows=(3,))
text(s, 0.8, 5.3, W - 1.6, 2.0, [
    ("M 相對 B：首字延遲快 **2.1～2.5 倍**、KV cache **1/4**、batch 8 吞吐量 **+46%**", {"bullet": True}),
    ("MLP 的成本可以忽略（延遲 +2～3%、記憶體 +0.02 GB）", {"bullet": True}),
    ("A 和 C 都是 256 token，首字延遲仍差一倍：SigLIP 要處理 448 影像，LDP-v2 只省語言模型那一段", {"bullet": True}),
], size=17)
notes(s, "蒸餾不改變模型架構，M-KD 的推論成本與 M 相同。評測時順便記錄的效率數字是 fp32 權重、輸出長度不同，不拿來比較。")

# 18 conclusion
s = new()
title(s, "結論")
cards = (("LDP-v2 優於降解析度", "同 token 數下 DocVQA +10、ChartQA +7；補上兩層 MLP 再 +2，成本不變；延遲為 448 的一半"),
         ("蒸餾補不回細節", "DocVQA 只補回 0.5～1 分，與 448 仍差 22 分；強教師、兩階段、unshuffle、多訓練都無法縮小"),
         ("蒸餾的價值是保留泛化", "拒答率 29% → 8%，GQA、OK-VQA +8；MLP 版還補回 POPE +2.4、ChartQA +2.0"),
         ("蒸餾的代價", "只用短答案資料蒸餾，長輸出 OCR 會提早停筆（−13）；暖啟動比蒸餾更重要"))
for i, (a, b) in enumerate(cards):
    x, y = 0.7 + (i % 2) * 6.1, 1.6 + (i // 2) * 2.7
    box(s, x, y, 5.8, 2.4)
    text(s, x + 0.25, y + 0.2, 5.3, 0.6, a, size=22, bold=True, color=ACCENT)
    text(s, x + 0.25, y + 0.9, 5.3, 1.4, b, size=17)

# 19 future
s = new()
title(s, "限制與改進方向")
text(s, 0.7, 1.6, 5.8, 5.4, [("限制", {"bold": True, "size": 22}),
                             ("11 萬筆、1 epoch、LoRA r=16（論文：數百萬筆＋全參數）", {"bullet": True}),
                             ("每組只跑一個隨機種子", {"bullet": True}),
                             ("mix 教師看過較多資料，可能包含評測任務", {"bullet": True}),
                             ("GQA 只抽 2,500 題；COCO、POPE、OK-VQA 部分模型用 1,000 題子集", {"bullet": True})], size=20, gap=16)
text(s, 6.9, 1.6, 5.8, 5.4, [("改進方向", {"bold": True, "size": 22}),
                             ("**清理標註**：移除 TextVQA 的拒答標籤（成本最低）", {"bullet": True}),
                             ("**教師產生資料**：讓 mix 標註大量無標註文件、圖表", {"bullet": True}),
                             ("**依內容壓縮**：token 留給文字區域（VisionZip、H-Reducer）", {"bullet": True}),
                             ("**視覺編碼器適應壓縮**：SigLIP 加 LoRA", {"bullet": True}),
                             ("**蒸餾資料加入長輸出任務**：避免學生學到提早停筆", {"bullet": True}),
                             ("**更大規模**：全參數微調、更多 OCR 資料", {"bullet": True})], size=20, gap=16)

# 20 thanks
s = new()
text(s, 0.9, 2.8, W - 1.8, 1.2, "謝謝聆聽", size=44, bold=True, align=PP_ALIGN.CENTER)
text(s, 0.9, 4.0, W - 1.8, 0.6, "Q & A", size=24, color=MUTED, align=PP_ALIGN.CENTER)

out = os.path.join(HERE, "專題簡報.pptx")
prs.save(out)
print("wrote", out, len(prs.slides), "slides")
