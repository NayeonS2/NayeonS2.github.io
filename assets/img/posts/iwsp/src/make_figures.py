"""iWSP 리뷰 글의 차트를 만든다.

실행: .venv/bin/python assets/img/posts/iwsp/src/make_figures.py
수치 출처: Mehta et al., 2026, "Interpretable weight-space programming builds transparent
transformers and brain encoding models" (arXiv:2611.18114v1)
  - compression.png : Table A2 (median smallest model at 100% visible accuracy)
  - vision_nsd.png  : 4.1절 본문과 부록 A.2. 초기 시각 피질의 결합 기준선 0.414와 AlexNet 0.444는
                      PDF 본문에 숫자로 나오지 않아 LaTeX 소스 tables/vision_numbers.tex의 매크로 값을 썼다
  - story_jump.png  : Table A6 (story-listening fMRI, iteration별 visible/hidden 상관)
  - ecog_variance.png : 4.3절 본문 (Fig. 5c의 고유·공유 분산 비율)
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parent.parent
BLUE, ORANGE, GREEN, PURPLE, GRAY, INK = "#2563eb", "#ea580c", "#16a34a", "#7c3aed", "#6b7280", "#1f2937"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.edgecolor": GRAY,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight", pad_inches=0.25, facecolor="white")
    plt.close(fig)
    print("saved", name)


# 1. LLM별로 100% visible 정확도를 낸 가장 작은 모델의 파라미터 수 (Table A2, 중앙값)
names = ["Haiku 5.5", "Sonnet 5.5", "Opus 5.5"]
params = [100_000, 41_600, 166]
fig, ax = plt.subplots(figsize=(7.4, 2.9))
bars = ax.barh(names, params, color=[GRAY, PURPLE, BLUE], height=0.55)
ax.set_xscale("log")
ax.set_xlim(50, 600_000)
ax.set_xlabel("parameters (log scale)")
for bar, v in zip(bars, params):
    ax.text(v * 1.25, bar.get_y() + bar.get_height() / 2, f"{v:,}", va="center", color=INK, fontsize=11)
ax.set_title("Smallest model reaching 100% visible accuracy (median, algorithmic tasks)",
             fontsize=11.5, color=INK, loc="left")
save(fig, "compression.png")


# 2. NSD(탐색에 쓰지 않은 데이터셋)에서의 encoding 성능 (4.1절, 부록 A.2)
groups = ["Early visual cortex", "Ventral visual cortex"]
series = [
    ("iWSP (written by agent)", [0.443, 0.317], BLUE),
    ("Best single interpretable baseline", [0.400, 0.256], GRAY),
    ("All 7 baselines combined", [0.414, 0.283], PURPLE),
    ("AlexNet (pretrained, black box)", [0.444, 0.391], ORANGE),
]
fig, ax = plt.subplots(figsize=(8.2, 4.2))
w = 0.19
for i, (label, vals, color) in enumerate(series):
    xs = [g + (i - 1.5) * w for g in range(len(groups))]
    bs = ax.bar(xs, vals, width=w * 0.92, color=color, label=label)
    for b, v in zip(bs, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.006, f"{v:.3f}", ha="center", fontsize=9, color=INK)
ax.set_xticks(range(len(groups)))
ax.set_xticklabels(groups)
ax.set_ylim(0, 0.5)
ax.set_ylabel("Pearson correlation")
ax.legend(frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
save(fig, "vision_nsd.png")


# 3. story-listening fMRI: 한 번에 뛰어오른 성능 (Table A6)
iters = [1, 40, 76, 152, 192, 238, 239, 242]
visible = [0.031, 0.040, 0.044, 0.044, 0.056, 0.067, 0.104, 0.114]
hidden = [0.016, 0.020, 0.022, 0.022, 0.026, 0.032, 0.043, 0.048]
hidden_trim = [0.017, 0.021, 0.023, 0.023, 0.027, 0.030, 0.023, 0.026]
fig, ax = plt.subplots(figsize=(8.2, 4.3))
ax.plot(iters, visible, "-o", color=BLUE, ms=4.5, label="visible stories")
ax.plot(iters, hidden, "-o", color=GREEN, ms=4.5, label="hidden stories")
ax.plot(iters, hidden_trim, "--o", color=ORANGE, ms=4.5, label="hidden stories, scan edges removed")
ax.axhline(0.079, color=BLUE, lw=1, ls=":")
ax.text(4, 0.0805, "GPT-2 XL, visible (0.079)", color=BLUE, fontsize=9, va="bottom")
ax.axhline(0.046, color=GREEN, lw=1, ls=":")
ax.text(4, 0.0475, "GPT-2 XL, hidden (0.046)", color=GREEN, fontsize=9, va="bottom")
ax.axvspan(237.5, 239.5, color=GRAY, alpha=0.15, lw=0)
ax.annotate("238 -> 239:\nstory-position\nfeatures added", xy=(239, 0.104), xytext=(150, 0.098),
            fontsize=9.5, color=INK, arrowprops=dict(arrowstyle="->", color=GRAY))
ax.set_xlabel("iWSP iteration")
ax.set_ylabel("mean voxel correlation")
ax.set_xlim(-5, 255)
ax.set_ylim(0, 0.125)
ax.legend(frameon=False, fontsize=9.5, loc="upper left")
save(fig, "story_jump.png")


# 4. ECoG: iWSP 특징과 Whisper 특징이 설명하는 분산의 몫 (4.3절, Fig. 5c)
parts = [("iWSP only", 6, BLUE), ("shared", 69, GRAY), ("Whisper only", 25, ORANGE)]
fig, ax = plt.subplots(figsize=(8.2, 1.9))
left = 0
for label, v, color in parts:
    ax.barh([0], [v], left=left, color=color, height=0.5)
    if v < 10:  # 좁은 막대는 글자가 넘치므로 막대 위에 쓴다
        ax.text(left + v / 2, 0.33, f"{label} {v}%", ha="left", va="bottom", fontsize=10, color=color)
    else:
        ax.text(left + v / 2, 0, f"{label}\n{v}%", ha="center", va="center", fontsize=10, color="white")
    left += v
ax.set_xlim(0, 100)
ax.set_ylim(-0.35, 0.6)
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.set_xlabel("share of the combined model's explained variance (%)")
save(fig, "ecog_variance.png")
