"""GPT-1 리뷰 글의 차트를 만든다.

실행: .venv/bin/python assets/img/posts/gpt1/src/make_figures.py
수치 출처: Radford et al., 2018, "Improving Language Understanding by Generative Pre-Training" Table 2, 3, 4, 5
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


# 1. 이전 최고 기록 대비 차이 (Table 2, 3, 4). (데이터셋, GPT-1 점수, 이전 최고 점수, 지표)
#    이전 최고는 각 표에서 GPT-1 행을 뺀 나머지 중 가장 높은 값이다(앙상블 포함).
rows = [
    ("CoLA (mc)", 45.4, 35.0),
    ("Story Cloze", 86.5, 77.6),
    ("QNLI", 88.1, 82.3),
    ("RACE", 59.0, 53.3),
    ("SciTail", 88.3, 83.3),
    ("QQP (F1)", 70.3, 66.1),
    ("GLUE score", 72.8, 68.9),
    ("MNLI-m", 82.1, 80.6),
    ("MNLI-mm", 81.4, 80.1),
    ("STS-B (pc)", 82.0, 81.0),
    ("SNLI", 89.9, 89.3),
    ("SST-2", 91.3, 93.2),
    ("MRPC (F1)", 82.3, 86.0),
    ("RTE", 56.0, 61.7),
]
rows.sort(key=lambda r: r[1] - r[2])
names = [r[0] for r in rows]
delta = [round(r[1] - r[2], 1) for r in rows]
fig, ax = plt.subplots(figsize=(8.2, 5.6))
colors = [GREEN if d > 0 else GRAY for d in delta]
bars = ax.barh(names, delta, color=colors, height=0.62)
for b, d in zip(bars, delta):
    x = b.get_width()
    ax.text(x + (0.25 if d > 0 else -0.25), b.get_y() + b.get_height() / 2, f"{d:+.1f}",
            va="center", ha="left" if d > 0 else "right", fontsize=10, color=INK)
ax.axvline(0, color=INK, linewidth=1)
ax.set_xlim(-8, 13)
ax.set_xlabel("GPT-1 score minus previous best (points)")
ax.set_title("Fine-tuned GPT-1 vs. previous state of the art", color=INK, loc="left", fontsize=12)
ax.grid(True, axis="x", color="#e5e7eb", linewidth=0.8)
ax.set_axisbelow(True)
save(fig, "sota_delta.png")

# 2. 구성 요소 제거 실험 (Table 5): 평균 점수
abl = [
    ("Transformer\nw/o pre-training", 59.9, GRAY),
    ("LSTM\nw/ aux LM", 69.1, PURPLE),
    ("Transformer\nw/ aux LM (full)", 74.7, BLUE),
    ("Transformer\nw/o aux LM", 75.0, ORANGE),
]
fig, ax = plt.subplots(figsize=(7.6, 3.9))
bars = ax.bar([a[0] for a in abl], [a[1] for a in abl], color=[a[2] for a in abl], width=0.58)
for b, a in zip(bars, abl):
    ax.text(b.get_x() + b.get_width() / 2, a[1] + 0.8, f"{a[1]:.1f}", ha="center", fontsize=11, color=INK)
ax.set_ylim(50, 80)
ax.set_ylabel("Avg. score over 8 GLUE tasks")
ax.set_title("Ablations: pre-training matters most", color=INK, loc="left", fontsize=12)
ax.grid(True, axis="y", color="#e5e7eb", linewidth=0.8)
ax.set_axisbelow(True)
save(fig, "ablation.png")
