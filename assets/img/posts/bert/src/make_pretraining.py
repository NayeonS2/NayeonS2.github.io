"""BERT 사전학습 예시 그림(pretraining.svg)을 만든다.

부록 A.1의 NSP 예시 문장 쌍 하나를 입력으로 놓고, 아래에서 위로
입력 행(토큰·세그먼트·위치) -> 양방향 인코더 -> 출력 벡터 -> MLM·NSP 예측 순서로 그린다.
가린 단어 "the", "of"는 원문 예시에서 [MASK]로 바뀐 두 자리를 그대로 따랐다.
본문 폭에서 글자가 줄지 않도록 가로 860 단위로 그린다.
사용법: python make_pretraining.py  ->  ../pretraining.svg
"""

from pathlib import Path

BLUE, ORANGE, GREEN, GRAY, INK = "#2563eb", "#ea580c", "#16a34a", "#6b7280", "#1f2937"
FILL = {BLUE: "#eff6ff", ORANGE: "#fff7ed", GREEN: "#dcfce7", GRAY: "#f3f4f6"}
out = []

ORIG = "[CLS] the man went to the store [SEP] he bought a gallon of milk [SEP]".split()
MASKED = {5: "the", 12: "of"}  # 위치 -> 가리기 전 단어
SEG_B_FROM = 8  # 8번 위치(he)부터 문장 B

W, H = 860, 430
X0, CW, GAP = 82, 47, 3  # 첫 칸의 x, 칸 너비, 칸 사이 간격
cx = lambda i: X0 + i * (CW + GAP) + CW / 2  # i번 칸의 가운데 x


def text(x, y, s, size=13, color=INK, anchor="middle", bold=False, mono=False):
    w = ' font-weight="bold"' if bold else ""
    f = ' font-family="Menlo, Consolas, monospace"' if mono else ""
    s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    out.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" fill="{color}"{w}{f}>{s}</text>')


def rect(x, y, w, h, color, fill=None, rx=6, width=1.4, dash=""):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill or FILL[color]}" '
               f'stroke="{color}" stroke-width="{width}"{d}/>')


def arrow(x1, y1, x2, y2, color=GRAY, marker="arr", width=1.6):
    out.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}" '
               f'marker-end="url(#{marker})"/>')


out.append(f'<rect x="3" y="3" width="{W - 6}" height="{H - 6}" rx="18" fill="#ffffff" stroke="#e5e7eb" stroke-width="2"/>')

# ---------------- 입력 세 줄 (아래쪽) ----------------
Y_TOK, Y_SEG, Y_POS = 300, 338, 370
text(20, Y_TOK + 19, "input", 12.5, GRAY, "start")
text(20, Y_SEG + 16, "segment", 12.5, GRAY, "start")
text(20, Y_POS + 16, "position", 12.5, GRAY, "start")
for i, w in enumerate(ORIG):
    x = X0 + i * (CW + GAP)
    if i in MASKED:
        rect(x, Y_TOK, CW, 28, ORANGE, width=2)
        text(cx(i), Y_TOK + 18.5, "[MASK]", 10.5, ORANGE, bold=True, mono=True)
    else:
        rect(x, Y_TOK, CW, 28, GRAY, fill="#ffffff")
        text(cx(i), Y_TOK + 18.5, w, 11.5 if w.startswith("[") else 12.5, INK, mono=w.startswith("["))
    seg_color = GREEN if i >= SEG_B_FROM else BLUE
    rect(x, Y_SEG, CW, 22, seg_color, rx=5, width=1)
    text(cx(i), Y_SEG + 15.5, "B" if i >= SEG_B_FROM else "A", 12, seg_color, bold=True)
    text(cx(i), Y_POS + 16, str(i), 12, GRAY)
    arrow(cx(i), Y_TOK - 2, cx(i), 252)

text(X0 + 4 * (CW + GAP), 412, "sentence A", 12.5, BLUE, bold=True)
text(X0 + 11 * (CW + GAP) + CW / 2, 412, "sentence B (50% real next, 50% random)", 12.5, GREEN, bold=True)

# ---------------- 양방향 인코더 ----------------
EX, EW = X0 - 6, len(ORIG) * (CW + GAP) - GAP + 12
rect(EX, 186, EW, 64, BLUE, rx=12, width=2)
text(EX + EW / 2, 212, "Bidirectional Transformer encoder  ×  L layers", 16, INK, bold=True)
text(EX + EW / 2, 234, "no causal mask: every position attends to every position, left and right", 13, GRAY)

# ---------------- 출력 벡터 ----------------
Y_OUT = 130
for i in range(len(ORIG)):
    x = X0 + i * (CW + GAP)
    arrow(cx(i), 184, cx(i), Y_OUT + 30)
    hot = i == 0 or i in MASKED
    rect(x, Y_OUT, CW, 26, GREEN if i == 0 else (ORANGE if i in MASKED else GRAY),
         fill=None if hot else "#f9fafb", width=1.8 if hot else 1)
    label = "C" if i == 0 else f"T{i}"
    text(cx(i), Y_OUT + 17.5, label, 12.5, INK if hot else GRAY, bold=hot)

# ---------------- 예측 머리 ----------------
rect(X0 - 2, 44, 128, 52, GREEN, rx=10, width=2)
text(X0 + 62, 66, "NSP head", 14, GREEN, bold=True)
text(X0 + 62, 85, "IsNext / NotNext", 12.5, INK)
arrow(cx(0), Y_OUT - 2, cx(0), 98, GREEN, "arrG", 2)

for i, word in MASKED.items():
    rect(cx(i) - 62, 44, 124, 52, ORANGE, rx=10, width=2)
    text(cx(i), 66, "MLM head", 14, ORANGE, bold=True)
    text(cx(i), 85, f'softmax → "{word}"', 12.5, INK)
    arrow(cx(i), Y_OUT - 2, cx(i), 98, ORANGE, "arrO", 2)

text(W - 24, 28, "loss = mean MLM loss + mean NSP loss", 13, GRAY, "end")

defs = "".join(
    f'<marker id="{mid}" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" '
    f'markerWidth="{sz}" markerHeight="{sz}" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>'
    for mid, c, sz in (("arr", GRAY, 8), ("arrG", GREEN, 10), ("arrO", ORANGE, 10))
)
svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
       f'font-family="\'Helvetica Neue\', Helvetica, Arial, sans-serif">\n<defs>{defs}</defs>\n'
       + "\n".join(out) + "\n</svg>\n")
Path(__file__).resolve().parent.parent.joinpath("pretraining.svg").write_text(svg)
print("wrote pretraining.svg")
