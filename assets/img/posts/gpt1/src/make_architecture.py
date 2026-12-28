"""GPT-1의 2단계 학습(사전학습 -> 미세조정) 흐름도(pipeline.svg)를 만든다.

위 줄은 라벨 없는 텍스트로 다음 토큰을 예측하는 사전학습, 아래 줄은 같은 가중치로 시작해
과제 라벨을 맞히는 미세조정이다. 본문 폭에서 글자가 줄지 않도록 가로 860 단위로 그린다.
사용법: python make_architecture.py  ->  ../pipeline.svg
"""

from pathlib import Path

BLUE, ORANGE, GREEN, PURPLE, GRAY, INK = "#2563eb", "#ea580c", "#16a34a", "#7c3aed", "#6b7280", "#1f2937"
FILL = {BLUE: "#eff6ff", ORANGE: "#fff7ed", GREEN: "#dcfce7", PURPLE: "#ede9fe", GRAY: "#f3f4f6"}
out = []


def text(x, y, s, size=15, color=INK, anchor="middle", bold=False):
    w = ' font-weight="bold"' if bold else ""
    s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    out.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" fill="{color}"{w}>{s}</text>')


def box(x, y, w, h, color, lines, sub=None, stroke=1.6):
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{FILL[color]}" stroke="{color}" stroke-width="{stroke}"/>')
    rows = [(s, 15, INK) for s in lines] + [(s, 12.5, GRAY) for s in (sub or [])]
    y0 = y + h / 2 - (len(rows) - 1) * 9 + 5
    for i, (s, size, c) in enumerate(rows):
        text(x + w / 2, y0 + i * 18, s, size, c)


def sublayer(x, y, w, color, lines):
    h, r, band = 66, 8, 20
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{FILL[color]}"/>')
    yb = y + h - band
    out.append(f'<path d="M{x},{yb} H{x + w} V{y + h - r} Q{x + w},{y + h} {x + w - r},{y + h} '
               f'H{x + r} Q{x},{y + h} {x},{y + h - r} Z" fill="#e5e7eb"/>')
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="none" stroke="{color}" stroke-width="1.6"/>')
    out.append(f'<line x1="{x}" y1="{yb}" x2="{x + w}" y2="{yb}" stroke="{color}" stroke-width="1"/>')
    y0 = y + (h - band) / 2 - (len(lines) - 1) * 8.5 + 5
    for i, s in enumerate(lines):
        text(x + w / 2, y0 + i * 17, s, 14.5)
    text(x + w / 2, yb + 14.5, "Add & Norm", 11.5, "#4b5563")


def decoder_stack(x, y, color):
    out.append(f'<rect x="{x}" y="{y}" width="300" height="112" rx="12" fill="#f8fafc" stroke="{color}" stroke-width="1.6" stroke-dasharray="7 5"/>')
    text(x + 288, y + 19, "× 12 layers", 13.5, color, "end", bold=True)
    sublayer(x + 16, y + 32, 132, GREEN, ["Masked", "Self-Attention"])
    sublayer(x + 172, y + 32, 112, PURPLE, ["Feed-Forward", "(GELU)"])
    arrow(x + 148, y + 62, x + 170, y + 62)


def arrow(x1, y1, x2, y2, color=GRAY, marker="arr", width=2, dash=""):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    out.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}"{d} marker-end="url(#{marker})"/>')


W, H = 860, 492
out.append(f'<rect x="3" y="3" width="{W - 6}" height="{H - 6}" rx="18" fill="#ffffff" stroke="#e5e7eb" stroke-width="2"/>')

# ---------------- stage 1: unsupervised pre-training (row center y=116) ----------------
text(24, 40, "STAGE 1", 17, BLUE, "start", bold=True)
text(104, 40, "unsupervised pre-training on unlabeled text", 14, GRAY, "start")
box(24, 76, 140, 80, BLUE, ["Unlabeled text"], ["BooksCorpus", "7,000+ books"])
box(194, 82, 118, 68, BLUE, ["Token +", "Position emb."])
decoder_stack(342, 60, BLUE)
box(672, 76, 164, 80, BLUE, ["Next token"], ["softmax(h W_e^T)", "L1: language modeling"])
arrow(164, 116, 192, 116)
arrow(312, 116, 356, 116)
arrow(642, 116, 670, 116)

# ---------------- stage 2: supervised fine-tuning (row center y=340) ----------------
box(24, 292, 140, 96, ORANGE, ["Labeled input"], ["<s> x1 ... xm <e>", "task-specific", "format"])
box(194, 306, 118, 68, ORANGE, ["Token +", "Position emb."])
decoder_stack(342, 284, ORANGE)
box(672, 284, 164, 62, ORANGE, ["Linear W_y"], ["L2: task label y"], stroke=2.4)
box(672, 354, 164, 46, GRAY, ["LM head (aux)"], ["+ λ·L1,  λ = 0.5"])
arrow(164, 340, 192, 340)
arrow(312, 340, 356, 340)
out.append(f'<path d="M642,330 L656,330 L656,315 L670,315" fill="none" stroke="{GRAY}" stroke-width="2" marker-end="url(#arr)"/>')
out.append(f'<path d="M642,350 L656,350 L656,377 L670,377" fill="none" stroke="{GRAY}" stroke-width="2" marker-end="url(#arr)"/>')

# pre-trained weights initialize stage 2 (drawn after the boxes so it stays on top)
arrow(492, 172, 492, 282, GREEN, "arrG", 2.6)
arrow(253, 150, 253, 304, GREEN, "arrG", 2.0, "6 5")
# stage 2 제목은 화살표 위에 흰 바탕을 깔고 쓴다 (점선 화살표가 글자를 가로지르지 않게)
out.append('<rect x="18" y="246" width="392" height="26" fill="#ffffff"/>')
text(24, 264, "STAGE 2", 17, ORANGE, "start", bold=True)
text(104, 264, "supervised fine-tuning on each target task", 14, GRAY, "start")
text(504, 222, "same weights,", 14, GREEN, "start", bold=True)
text(504, 240, "initialized from stage 1", 14, GREEN, "start", bold=True)

text(430, 452, "new parameters in stage 2: only W_y and the embeddings of <s>, $, <e>", 13.5, GRAY)

defs = "".join(
    f'<marker id="{mid}" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" '
    f'markerWidth="{sz}" markerHeight="{sz}" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>'
    for mid, c, sz in (("arr", GRAY, 10), ("arrG", GREEN, 12))
)
svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
       f'font-family="\'Helvetica Neue\', Helvetica, Arial, sans-serif">\n<defs>{defs}</defs>\n'
       + "\n".join(out) + "\n</svg>\n")
Path(__file__).resolve().parent.parent.joinpath("pipeline.svg").write_text(svg)
print("wrote pipeline.svg")
