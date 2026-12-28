"""BERT 리뷰 글의 차트를 만든다.

실행: .venv/bin/python assets/img/posts/bert/src/make_figures.py
수치 출처: Devlin et al., 2019, "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding" (arXiv v2)
  - glue_compare.png: Table 1
  - size_ablation.png: Table 6
  - steps_mlm_ltr.png: 부록 C.1 Figure 5 (LaTeX 소스 steps_ablation_fig.tex의 좌표값)
  - attention_masks.png: 수치 없음. 3.1절과 부록 A.4의 설명(양방향 attention과 왼쪽만 보는 attention)을 행렬로 그린 것
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = Path(__file__).resolve().parent.parent
BLUE, ORANGE, GREEN, PURPLE, GRAY, INK = "#2563eb", "#ea580c", "#16a34a", "#7c3aed", "#6b7280", "#1f2937"
LIGHT_BLUE = "#93c5fd"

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


# 1. attention이 볼 수 있는 위치: GPT(왼쪽만) vs BERT(양쪽 모두)
tokens = ["[CLS]", "my", "dog", "is", "[MASK]", "[SEP]"]
n = len(tokens)
fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.3))
for ax, (title, allowed, color) in zip(axes, [
    ("OpenAI GPT: left-to-right", np.tril(np.ones((n, n))), ORANGE),
    ("BERT: bidirectional", np.ones((n, n)), BLUE),
]):
    for q in range(n):
        for k in range(n):
            ok = allowed[q, k] > 0
            hot = q == 4 and ok
            face = color if hot else (("#fed7aa" if color == ORANGE else "#bfdbfe") if ok else "#f3f4f6")
            ax.add_patch(plt.Rectangle((k, q), 0.92, 0.92, facecolor=face, edgecolor="white"))
    ax.set_xlim(-0.08, n)
    ax.set_ylim(n, -0.08)
    ax.set_xticks(np.arange(n) + 0.46, tokens, rotation=40, ha="right", fontsize=10)
    ax.set_yticks(np.arange(n) + 0.46, tokens, fontsize=10)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, color=INK, fontsize=12, loc="left")
    ax.set_xlabel("attends to (key)", fontsize=10, color=GRAY)
axes[0].set_ylabel("token being encoded (query)", fontsize=10, color=GRAY)
fig.tight_layout(w_pad=3)
save(fig, "attention_masks.png")

# 2. GLUE Test (Table 1): OpenAI GPT, BERT-base, BERT-large
#    (과제, GPT, BERT-base, BERT-large). MNLI는 matched 점수만 쓴다.
glue = [
    ("MNLI-m", 82.1, 84.6, 86.7),
    ("QQP (F1)", 70.3, 71.2, 72.1),
    ("QNLI", 87.4, 90.5, 92.7),
    ("SST-2", 91.3, 93.5, 94.9),
    ("CoLA", 45.4, 52.1, 60.5),
    ("STS-B", 80.0, 85.8, 86.5),
    ("MRPC (F1)", 82.3, 88.9, 89.3),
    ("RTE", 56.0, 66.4, 70.1),
    ("Average", 75.1, 79.6, 82.1),
]
glue.sort(key=lambda r: r[3] - r[1])
fig, ax = plt.subplots(figsize=(8.2, 5.2))
for y, (name, gpt, base, large) in enumerate(glue):
    ax.plot([gpt, large], [y, y], color="#d1d5db", linewidth=3, zorder=1)
    ax.scatter(gpt, y, s=70, color=GRAY, zorder=2, label="OpenAI GPT" if y == 0 else None)
    ax.scatter(base, y, s=70, color=LIGHT_BLUE, zorder=3, label="BERT-base" if y == 0 else None)
    ax.scatter(large, y, s=80, color=BLUE, zorder=4, label="BERT-large" if y == 0 else None)
    ax.text(large + 1.0, y, f"+{large - gpt:.1f}", va="center", fontsize=10, color=BLUE)
ax.set_yticks(range(len(glue)), [g[0] for g in glue])
for t in ax.get_yticklabels():
    if t.get_text() == "Average":
        t.set_fontweight("bold")
ax.set_xlim(40, 102)
ax.set_xlabel("GLUE test score")
ax.set_title("GLUE test: BERT vs. OpenAI GPT (gain = BERT-large minus GPT)", color=INK, loc="left", fontsize=12)
ax.grid(True, axis="x", color="#e5e7eb", linewidth=0.8)
ax.set_axisbelow(True)
ax.legend(loc="upper right", frameon=False, fontsize=10)
save(fig, "glue_compare.png")

# 3. 모델 크기 (Table 6): (L, H, A, LM ppl, MNLI-m, MRPC, SST-2)
size = [
    (3, 768, 12, 5.84, 77.9, 79.8, 88.4),
    (6, 768, 3, 5.24, 80.6, 82.2, 90.7),
    (6, 768, 12, 4.68, 81.9, 84.8, 91.3),
    (12, 768, 12, 3.99, 84.4, 86.7, 92.9),
    (12, 1024, 16, 3.54, 85.7, 86.9, 93.3),
    (24, 1024, 16, 3.23, 86.6, 87.8, 93.7),
]
labels = [f"L={s[0]}\nH={s[1]}\nA={s[2]}" for s in size]
x = np.arange(len(size))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.0, 4.2), gridspec_kw={"width_ratios": [1, 1.35]})
a1.plot(x, [s[3] for s in size], marker="o", color=PURPLE, linewidth=2)
for xi, s in zip(x, size):
    a1.text(xi, s[3] + 0.12, f"{s[3]:.2f}", ha="center", fontsize=9.5, color=INK)
a1.set_ylim(3.0, 6.3)
a1.set_ylabel("masked LM perplexity (held-out)")
a1.set_title("Pre-training perplexity", color=INK, loc="left", fontsize=12)
for name, idx, color in (("SST-2", 6, GREEN), ("MRPC", 5, ORANGE), ("MNLI-m", 4, BLUE)):
    a2.plot(x, [s[idx] for s in size], marker="o", color=color, linewidth=2, label=name)
    a2.text(x[-1] + 0.12, size[-1][idx], f"{size[-1][idx]:.1f}", va="center", fontsize=9.5, color=color)
a2.set_ylim(76, 96)
a2.set_ylabel("dev accuracy (mean of 5 restarts)")
a2.set_title("Fine-tuned dev accuracy", color=INK, loc="left", fontsize=12)
a2.legend(loc="lower right", frameon=False, fontsize=10)
for ax in (a1, a2):
    ax.set_xticks(x, labels, fontsize=8.5)
    ax.grid(True, axis="y", color="#e5e7eb", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.axvspan(2.6, 3.4, color="#eff6ff", zorder=0)
a2.set_xlim(-0.3, 5.6)
a1.text(3, 6.05, "BERT-base", ha="center", fontsize=9, color=BLUE)
a2.text(3, 94.9, "BERT-base", ha="center", fontsize=9, color=BLUE)
fig.tight_layout(w_pad=2.5)
save(fig, "size_ablation.png")

# 4. 사전학습 스텝 수 (부록 C.1, Figure 5): MNLI Dev 정확도
steps = [30, 50, 100, 200, 400, 600, 800, 1000]
mlm = [78.6, 79.6, 80.5, 82.2, 83.2, 84.0, 84.3, 84.4]
ltr = [79.4, 79.8, 80.3, 81.0, 81.7, 81.9, 82.1, 82.2]
fig, ax = plt.subplots(figsize=(7.6, 4.2))
ax.plot(steps, mlm, marker="o", color=BLUE, linewidth=2, label="BERT-base, masked LM")
ax.plot(steps, ltr, marker="s", color=ORANGE, linewidth=2, label="BERT-base, left-to-right LM")
ax.annotate("LTR ahead at 30k and 50k steps", xy=(40, 79.5), xytext=(150, 77.6), fontsize=10, color=INK,
            arrowprops=dict(arrowstyle="->", color=GRAY))
for s, a, b in ((1000, 84.4, 82.2),):
    ax.text(s + 15, a, f"{a}", va="center", fontsize=10, color=BLUE)
    ax.text(s + 15, b, f"{b}", va="center", fontsize=10, color=ORANGE)
ax.set_xlim(0, 1080)
ax.set_ylim(76.5, 85.5)
ax.set_xlabel("pre-training steps (thousands)")
ax.set_ylabel("MNLI dev accuracy after fine-tuning")
ax.set_title("Masked LM converges later but ends higher", color=INK, loc="left", fontsize=12)
ax.grid(True, color="#e5e7eb", linewidth=0.8)
ax.set_axisbelow(True)
ax.legend(loc="lower right", frameon=False, fontsize=10)
save(fig, "steps_mlm_ltr.png")
