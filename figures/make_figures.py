"""Slide figures from the final results (numbers copied from outputs/*/eval, significance.txt, bench_batch.log).

    python figures/make_figures.py        # needs matplotlib; writes figures/*.png

Colors follow entity, never rank: LDP-v2 = blue, 224 = orange, 448 (no compression) = aqua, LDP-v2 576 = yellow.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, GRID, SURFACE, ZERO = "#0b0b0b", "#52514e", "#e4e3de", "#fcfcfb", "#9a9890"

for name in ("Noto Sans CJK TC", "Noto Sans CJK JP", "Noto Sans CJK SC"):
    if any(name in f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 12, "axes.titlesize": 14,
    "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left", "legend.frameon": False,
})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


# 1. Cost vs accuracy (batch 1 TTFT), one panel per task: no dual axis.
models = [  # name, color, TTFT ms (bs1, fixed bench), TextVQA, DocVQA
    ("224 (A)", ORANGE, 67.4, 59.76, 40.56),
    ("LDP-v2 256 (C)", BLUE, 90.1, 68.65, 48.57),
    ("LDP-v2 + KD (D2)", BLUE, 90.1, 68.34, 49.59),
    ("LDP-v2 576", YELLOW, 116.6, 69.86, 53.71),
    ("448 不壓縮 (B)", AQUA, 182.7, 74.24, 73.27),
]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, col, title in ((axes[0], 3, "TextVQA"), (axes[1], 4, "DocVQA")):
    c_val, d2_val = models[1][col], models[2][col]
    for m in models:
        hollow = "KD" in m[0]
        ax.scatter(m[2], m[col], s=90, color=SURFACE if hollow else m[1], edgecolor=m[1], linewidth=2, zorder=3)
        if m is models[2]:
            continue  # C and D2 overlap: one combined label below-right (drawn with C)
        text, dy = m[0], 0
        if m is models[1]:
            text = f"LDP-v2 256：C {c_val:.1f}（實心）/ D2 {d2_val:.1f}（空心，+KD）"
            dy = -16
        ax.annotate(text, (m[2], m[col]), xytext=(8, dy), textcoords="offset points", va="center",
                    fontsize=10.5, color=INK)
    ax.set_title(title)
    ax.set_xlabel("首字延遲 TTFT（ms，batch 1，越左越快）")
    ax.set_xlim(55, 235)
axes[0].set_ylabel("分數")
axes[0].set_ylim(55, 78)
axes[1].set_ylim(36, 78)
fig.suptitle("成本與精度：LDP-v2 以約一半延遲保留 TextVQA 92%，DocVQA 落差大", x=0.01, ha="left",
             fontsize=15, fontweight="bold", color=INK)
fig.tight_layout()
save(fig, "fig1_cost_vs_accuracy.png")

# 2. The 2x2: {224, LDP-v2} x {CE, KD}.
groups = ["TextVQA", "DocVQA", "POPE F1"]
bars = [  # label, color, hatch, values
    ("224", ORANGE, None, [59.76, 40.56, 86.69]),
    ("224 + KD", ORANGE, "//", [59.50, 41.13, 86.92]),
    ("LDP-v2", BLUE, None, [68.65, 48.57, 84.44]),
    ("LDP-v2 + KD", BLUE, "//", [68.34, 49.59, 85.53]),
]
fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1, 1, 1]})
for gi, (ax, g) in enumerate(zip(axes, groups)):
    for bi, (lab, color, hatch, vals) in enumerate(bars):
        ax.bar(bi, vals[gi], width=0.78, color=SURFACE if hatch else color, edgecolor=color, hatch=hatch,
               linewidth=2, label=lab)
        ax.text(bi, vals[gi] + 0.4, f"{vals[gi]:.1f}", ha="center", va="bottom", fontsize=10, color=INK)
    ax.set_title(g)
    ax.set_xticks([])
    lo = {0: 50, 1: 30, 2: 80}[gi]
    ax.set_ylim(lo, max(b[3][gi] for b in bars) + 4)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.93), ncol=4, fontsize=10.5)
fig.suptitle("2×2 比較：同樣 256 個視覺 token，LDP-v2 在文字任務領先 8～9 分（p < 0.001）", x=0.01, ha="left",
             fontsize=15, fontweight="bold", color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.text(0.01, -0.02, "注意：縱軸不從 0 開始，以呈現差距；POPE 上 224 反而略好（−1.5，p < 0.001）。",
         fontsize=10, color=INK2)
save(fig, "fig2_2x2.png")

# 3. KD effect per student, with 95% bootstrap CIs (paired). Two panels, same x scale.
kd_doc = [  # label, diff, lo, hi, significant
    ("224（A-KD − A）", 0.57, -0.13, 1.30, False),
    ("448 不壓縮（自我蒸餾）", 0.74, 0.05, 1.44, True),
    ("LDP-v2 暖啟動（D2 − C）", 1.02, 0.16, 1.87, True),
    ("LDP-v2 隨機初始化", 1.78, 0.93, 2.63, True),
    ("LDP-v2 pixel unshuffle", 1.97, 1.11, 2.83, True),
]
kd_pope = [
    ("224（A-KD − A）", -0.11, -0.51, 0.30, False),
    ("448 不壓縮（自我蒸餾）", 0.13, -0.18, 0.44, False),
    ("LDP-v2 暖啟動（D2 − C）", 0.71, 0.28, 1.14, True),
]


def color_of(label):
    return ORANGE if label.startswith("224") else AQUA if label.startswith("448") else BLUE


fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharex=True)
for ax, rows, title in ((axes[0], kd_doc, "DocVQA（ANLS 差距）"), (axes[1], kd_pope, "POPE（準確率差距）")):
    for i, (lab, d, lo, hi, sig) in enumerate(reversed(rows)):
        c = color_of(lab)
        ax.plot([lo, hi], [i, i], color=c, linewidth=2.5, solid_capstyle="round")
        ax.scatter(d, i, s=80, color=c if sig else SURFACE, edgecolor=c, linewidth=2, zorder=3)
        ax.text(hi + 0.08, i, f"{d:+.2f}" + ("" if sig else "（不顯著）"), va="center", fontsize=10, color=INK)
    ax.axvline(0, color=ZERO, linestyle="--", linewidth=1)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in reversed(rows)], fontsize=10.5, color=INK)
    ax.set_title(title)
    ax.set_xlim(-1, 3.6)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("蒸餾 − 不蒸餾")
fig.suptitle("蒸餾的效果集中在 LDP-v2 學生：補回的是壓縮造成的損失", x=0.01, ha="left", fontsize=15,
             fontweight="bold", color=INK)
fig.tight_layout()
fig.text(0.01, -0.03, "點 = 差距，線 = 配對 bootstrap 95% 信賴區間；空心 = 不顯著（p ≥ 0.05）。"
         "POPE 只評測了三組。", fontsize=10, color=INK2)
save(fig, "fig3_kd_effect.png")

# 4. Batch scaling: throughput and peak memory as two panels (never a dual axis). OOM marked.
bs = [1, 8, 16, 32, 64]
series = {  # name: color, throughput tok/s per batch (None = OOM), peak GB
    "224 (A)": (ORANGE, [23.7, 160.1, 272.2, 403.1, 505.0], [5.72, 6.06, 6.45, 7.22, 8.76]),
    "LDP-v2 256 (C)": (BLUE, [23.3, 137.8, 212.1, 259.4, 326.0], [5.81, 6.78, 7.90, 10.13, 14.59]),
    "LDP-v2 576": (YELLOW, [23.0, 118.1, 165.2, 195.4, None], [5.81, 6.78, 7.90, 10.13, None]),
    "448 不壓縮 (B)": (AQUA, [17.2, 93.2, 113.8, 125.6, None], [5.88, 7.31, 8.94, 12.21, None]),
}
fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
for ax, idx, title, ylab in ((axes[0], 1, "吞吐量（tok/s，越高越好）", "tok/s"),
                             (axes[1], 2, "記憶體峰值（GB，越低越好）", "GB")):
    for name, (c, thr, mem) in series.items():
        ys = (thr, mem)[idx - 1]
        xs = [b for b, y in zip(bs, ys) if y is not None]
        vals = [y for y in ys if y is not None]
        ax.plot(xs, vals, color=c, linewidth=2, marker="o", markersize=7, markeredgecolor=SURFACE,
                markeredgewidth=1.5)
        label = name + ("（batch 64 OOM）" if len(xs) < len(bs) else "")
        ax.annotate(label, (xs[-1], vals[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=10, color=INK)
    ax.set_xscale("log", base=2)
    ax.set_xticks(bs)
    ax.set_xticklabels([str(b) for b in bs])
    ax.set_xlabel("batch size")
    ax.set_ylabel(ylab)
    ax.set_title(title)
    ax.set_xlim(0.8, 260)
axes[1].axhline(24, color=ZERO, linestyle="--", linewidth=1)
axes[1].text(1, 23.2, "單卡 24 GB", fontsize=9, color=INK2, va="top")
axes[1].set_ylim(4, 25)
fig.suptitle("大 batch：LDP-v2 吞吐量為 448 的 2 倍以上，且 batch 64 不會 OOM；但比 224 貴", x=0.01, ha="left",
             fontsize=15, fontweight="bold", color=INK)
fig.tight_layout()
save(fig, "fig4_batch_scaling.png")

# 5. Token count vs DocVQA: the pooling cliff (four hypotheses context).
fig, ax = plt.subplots(figsize=(7.5, 4.4))
tok = [256, 576, 1024]
doc = [48.57, 53.71, 73.27]
ax.plot(tok[:2], doc[:2], color=BLUE, linewidth=2, marker="o", markersize=8, markeredgecolor=SURFACE)
ax.plot(tok[1:], doc[1:], color=ZERO, linewidth=2, linestyle="--")
ax.scatter([1024], [73.27], s=80, color=AQUA, zorder=3, edgecolor=SURFACE, linewidth=1.5)
ax.scatter([256], [40.56], s=80, color=ORANGE, zorder=3, edgecolor=SURFACE, linewidth=1.5)
for x, y, t in ((256, 48.57, "LDP-v2 256"), (576, 53.71, "LDP-v2 576（+5.1）"), (1024, 73.27, "448 不壓縮（+19.6）"),
                (256, 40.56, "224")):
    ax.annotate(t, (x, y), xytext=(8, -4), textcoords="offset points", fontsize=10.5, color=INK)
ax.set_xticks(tok)
ax.set_xlabel("送進 LLM 的視覺 token 數")
ax.set_ylabel("DocVQA（ANLS）")
ax.set_ylim(35, 80)
ax.set_xlim(150, 1250)
ax.set_title("DocVQA 的落差不是 token 數，而是「有沒有池化」")
fig.tight_layout()
save(fig, "fig5_token_cliff.png")

# 6. Held-out tasks: fine-tuning makes the model refuse with TextVQA's label; KD keeps it answering.
#    One hue (blue) light -> dark = no KD -> stronger teacher; gray = untouched pt-448.
GRAY, B1, B2, B3 = "#a3a19b", "#9cc3ef", "#5b9be3", "#1c5aa6"
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
names = ["pt-448 原廠", "C（無 KD）", "D2（B 教師）", "D3（mix 教師）"]
cols = [GRAY, B1, B2, B3]
panels = (("GQA 全部題目", [38.28, 34.84, 39.84, 43.80]), ("GQA 無拒答題目（1664 題）", [47.36, 51.56, 52.40, 53.25]))
for ax, (title, vals) in zip(axes, panels):
    bars = ax.bar(range(4), vals, color=cols, width=0.62, edgecolor=SURFACE, linewidth=2)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}", ha="center", fontsize=10.5, color=INK)
    ax.set_xticks(range(4), names, fontsize=10)
    ax.set_ylim(0, 60)
    ax.set_title(title)
refusal = [0.0, 31.5, 19.4, 8.6]
for i, r in enumerate(refusal):
    axes[0].text(i, 3, f"拒答 {r:.0f}%", ha="center", fontsize=9.5, color=SURFACE if i == 3 else INK)
fig.suptitle("沒訓練過的 GQA：KD 的進步主要來自「不再拒答」，真正答題能力只多約 1.7 分", x=0.01, ha="left",
             fontsize=15, fontweight="bold", color=INK)
fig.tight_layout()
save(fig, "fig6_heldout_refusal.png")

# 7. Fine-tuning amount vs held-out ability: in-domain TextVQA vs held-out OK-VQA.
fig, ax = plt.subplots(figsize=(7.5, 4.6))
pts = [("C10（10% 資料）", B1, 63.01, 42.54), ("C（100%，無 KD）", B1, 68.65, 32.29),
       ("D2（100%，B 教師）", B2, 68.34, 37.71), ("D3（100%，mix 教師）", B3, 67.73, 41.71)]
for name, c, x, y in pts:
    ax.scatter(x, y, s=110, color=c, edgecolor=INK2 if c == B1 else SURFACE, linewidth=1.2, zorder=3)
    left = x < 65  # C10 sits near the y axis: label to its right
    ax.annotate(name, (x, y), xytext=(10 if left else -10, 9), textcoords="offset points", fontsize=10.5, color=INK,
                ha="left" if left else "right")
ax.axhline(32.17, color=ZERO, linestyle="--", linewidth=1)
ax.text(62.3, 32.6, "pt-448 原廠 32.2", fontsize=9.5, color=INK2)
ax.set_xlabel("TextVQA（訓練過的任務）")
ax.set_ylabel("OK-VQA（沒訓練過的任務）")
ax.set_xlim(62, 70)
ax.set_ylim(28, 46)
ax.set_title("KD 讓模型同時保有訓練任務的成績與泛化能力")
fig.tight_layout()
save(fig, "fig7_indomain_vs_heldout.png")

# 8. The 2x2 with the paper's two-layer MLP: {224, LDP-v2 + MLP} x {CE, mix-teacher KD}. Bars start at 0.
groups = ["DocVQA", "ChartQA（未訓練）", "GQA（未訓練）", "POPE F1（1,000 題）"]
bars = [
    ("224（A）", ORANGE, None, [40.56, 27.64, 36.44, 88.21]),
    ("224 + KD（A-mixKD）", ORANGE, "//", [40.76, 29.16, 44.32, 88.67]),
    ("LDP-v2 + MLP（M）", BLUE, None, [50.60, 34.80, 36.56, 83.64]),
    ("LDP-v2 + MLP + KD（M-KD）", BLUE, "//", [51.14, 36.84, 44.12, 86.99]),
]
kd_gain = [("+0.2", "+0.5"), ("+1.5*", "+2.0*"), ("+7.9*", "+7.6*"), ("+0.5", "+3.4*")]
fig, axes = plt.subplots(1, 4, figsize=(14, 4.6))
for gi, (ax, g) in enumerate(zip(axes, groups)):
    for bi, (lab, color, hatch, vals) in enumerate(bars):
        ax.bar(bi, vals[gi], width=0.78, color=SURFACE if hatch else color, edgecolor=color, hatch=hatch,
               linewidth=2, label=lab)
        ax.text(bi, vals[gi] + 1, f"{vals[gi]:.1f}", ha="center", va="bottom", fontsize=10, color=INK)
    for x, label in ((0.5, kd_gain[gi][0]), (2.5, kd_gain[gi][1])):
        ax.text(x, -0.1, f"KD {label}", ha="center", fontsize=10, color=INK2, transform=ax.get_xaxis_transform())
    ax.set_title(g)
    ax.set_xticks([])
    ax.set_ylim(0, 100 if gi == 3 else 62)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.92), ncol=4, fontsize=10.5)
fig.suptitle("加上論文的兩層 MLP 後：蒸餾對 LDP-v2 的幫助不小於 224，且在 ChartQA、POPE 顯著", x=0.01, ha="left",
             fontsize=15, fontweight="bold", color=INK)
fig.tight_layout(rect=(0, 0.04, 1, 0.88))
fig.text(0.01, -0.01, "下方數字為 KD 帶來的差距（* p < 0.05，配對 bootstrap）；POPE 以 1,000 題子集的 F1 呈現、以逐題準確率檢定。單一隨機種子。",
         fontsize=10, color=INK2)
save(fig, "fig8_mlp_2x2.png")
