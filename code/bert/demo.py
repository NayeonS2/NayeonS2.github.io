import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)  # 난수를 고정해서 실행할 때마다 같은 결과가 나오게 한다

# ---- 0. 장난감 언어 만들기 ----
# 문장 모양: "[CLS] i <loved|hated> the <명사> because it was <강조어> <형용사> . [SEP]"
# loved/hated는 문장 뒤쪽 형용사가 긍정이면 loved, 부정이면 hated로 정해진다.
# 즉 2번 위치의 빈칸을 맞힐 단서는 '오른쪽 문맥'에만 있다. 왼쪽만 보는 모델에게는 불리한 언어다.
POS = "good great fun lovely brilliant sweet superb charming delightful amazing wonderful excellent".split()
NEG = "bad awful boring dull terrible poor weak messy painful bland horrible lame".split()
NOUN, INTENS = "movie book song show".split(), "very really quite".split()
SPECIAL = ["[CLS]", "[SEP]", "[MASK]"]
WORDS = SPECIAL + ["i", "loved", "hated", "the", "because", "it", "was", "."] + NOUN + INTENS + POS + NEG
ID = {w: i for i, w in enumerate(WORDS)}  # 단어 -> 토큰 번호 (어휘 크기 V = 42)
enc = lambda ws: torch.tensor([ID[w] for w in ws])
VERB, ADJ = 2, 9  # 문장 안에서 loved/hated의 위치와 형용사의 위치


def sentence(adj):  # 라벨 없는 말뭉치에서 문장 하나를 뽑는다 (명사·강조어는 무작위)
    return ["[CLS]", "i", "loved" if adj in POS else "hated", "the", NOUN[torch.randint(4, ())],
            "because", "it", "was", INTENS[torch.randint(3, ())], adj, ".", "[SEP]"]


def mask_tokens(x, p=0.15):  # 논문 3.1절의 마스킹 규칙. x: (B, T) 토큰 번호
    chosen = (torch.rand(x.shape) < p) & (x >= len(SPECIAL))  # 특수 토큰을 뺀 위치 중 15%를 예측 대상으로 고른다
    r = torch.rand(x.shape)
    inp = x.clone()
    inp[chosen & (r < 0.8)] = ID["[MASK]"]  # 고른 위치의 80%는 [MASK]로 바꾼다
    rnd = chosen & (r >= 0.8) & (r < 0.9)  # 10%는 무작위 단어로 바꾼다 (나머지 10%는 원래 단어 그대로 둔다)
    inp[rnd] = torch.randint(len(SPECIAL), len(WORDS), (int(rnd.sum()),))
    return inp, chosen


class MiniBERT(nn.Module):
    """BERT-base(L=12, H=768, A=12)를 2층·64차원·4헤드로 줄인 인코더. causal=True면 왼쪽만 보는 LTR 모델이 된다."""

    def __init__(self, causal=False, V=len(WORDS), d=64, L=2, T=12):
        super().__init__()
        self.causal = causal
        self.tok, self.seg, self.pos = nn.Embedding(V, d), nn.Embedding(2, d), nn.Embedding(T, d)
        layer = nn.TransformerEncoderLayer(d, 4, 4 * d, dropout=0.1, activation="gelu", batch_first=True)  # FFN 4H, GELU
        self.blocks = nn.TransformerEncoder(layer, L)

    def forward(self, x):  # x: (B, T)
        T = x.size(1)
        # 입력 표현 = 토큰 임베딩 + 세그먼트 임베딩(여기서는 전부 문장 A=0) + 위치 임베딩 (논문 그림 2) -> (B, T, d)
        h = self.tok(x) + self.seg(torch.zeros_like(x)) + self.pos(torch.arange(T))
        mask = nn.Transformer.generate_square_subsequent_mask(T) if self.causal else None  # BERT는 마스크 없이 양방향
        h = self.blocks(h, mask=mask, is_causal=self.causal)  # (B, T, d)
        return h, h @ self.tok.weight.T  # 이 데모에서는 출력층에 입력 임베딩을 재사용한다 -> (B, T, V)


def batch(n=64):
    return torch.stack([enc(sentence((POS + NEG)[i])) for i in torch.randint(24, (n,))])  # (n, 12)


# ---- 1. 마스킹 규칙 확인: 15%를 고르고, 그중 80% [MASK] / 10% 무작위 / 10% 그대로 ----
x = batch(20000)
inp, chosen = mask_tokens(x)
got, orig = inp[chosen], x[chosen]  # 예측 대상 위치에서 실제로 들어간 입력과 원래 단어
is_mask, is_same = got == ID["[MASK]"], got == orig  # 무작위로 뽑은 단어가 우연히 원래 단어와 같으면 '그대로'로 센다
print(f"예측 대상 비율 {chosen.sum() / (x >= len(SPECIAL)).sum():.3f}  [MASK] {is_mask.float().mean():.3f}  "
      f"무작위 {(~is_mask & ~is_same).float().mean():.3f}  그대로 {is_same.float().mean():.3f}")
assert abs(chosen.sum() / (x >= len(SPECIAL)).sum() - 0.15) < 0.01 and abs(is_mask.float().mean() - 0.8) < 0.01

# ---- 2. 사전학습: BERT는 MLM, 비교용 LTR 모델은 다음 토큰 예측 ----
bert, ltr = MiniBERT(), MiniBERT(causal=True)
for name, model in (("BERT (MLM)", bert), ("LTR (다음 토큰)", ltr)):
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)  # 논문은 Adam, L2 weight decay 0.01
    for step in range(400):
        x = batch()
        if model.causal:  # LTR: 0..T-2 위치에서 1..T-1 위치의 토큰을 맞힌다
            logits, target, keep = model(x[:, :-1])[1], x[:, 1:], torch.ones_like(x[:, 1:], dtype=torch.bool)
        else:  # MLM: 바꾼 입력을 넣고, 예측 대상으로 고른 위치에서만 원래 단어를 맞힌다
            inp, keep = mask_tokens(x)
            logits, target = model(inp)[1], x
        loss = F.cross_entropy(logits[keep], target[keep])
        opt.zero_grad(); loss.backward(); opt.step()
    print(f"{name:14s} 사전학습 끝 loss {loss.item():.3f}")
bert.eval(); ltr.eval()  # dropout을 끈다

# ---- 3. 양방향 확인: 뒤쪽 형용사를 바꾸면 BERT의 앞쪽 위치 출력은 바뀌고, LTR의 출력은 그대로다 ----
a = enc(sentence("good")); a[VERB] = ID["[MASK]"]  # loved 자리를 가려서 단서가 형용사에만 남게 한다
b = a.clone(); b[ADJ] = ID["awful"]  # 9번 위치의 형용사만 바꾼다
with torch.no_grad():
    d_bert = (bert(a[None])[0] - bert(b[None])[0])[0, VERB].abs().max().item()
    d_ltr = (ltr(a[None])[0] - ltr(b[None])[0])[0, VERB].abs().max().item()
print(f"형용사를 바꿨을 때 2번 위치 출력 변화  BERT {d_bert:.2f}   LTR {d_ltr:.1e}")
assert d_bert > 0.1 and d_ltr < 1e-5, "BERT는 오른쪽 문맥을 보고, LTR은 보지 못해야 한다"

# ---- 4. 빈칸 채우기: loved/hated 자리를 가리고, 형용사 24개 전부에 대해 맞히는지 본다 ----
x = torch.stack([enc(sentence(w)) for w in POS + NEG])  # (24, 12)
truth = x[:, VERB] == ID["loved"]
inp = x.clone(); inp[:, VERB] = ID["[MASK]"]
with torch.no_grad():
    lb = bert(inp)[1][:, VERB]  # BERT: [MASK] 위치의 출력으로 원래 단어를 예측한다
    ll = ltr(x[:, :VERB])[1][:, -1]  # LTR: "[CLS] i"까지만 보고 다음 단어를 예측한다
acc_b = ((lb[:, ID["loved"]] > lb[:, ID["hated"]]) == truth).float().mean().item()
acc_l = ((ll[:, ID["loved"]] > ll[:, ID["hated"]]) == truth).float().mean().item()
print(f"loved/hated 빈칸 정확도  BERT {acc_b:.2f}   LTR {acc_l:.2f}")
assert acc_b == 1.0 and acc_l == 0.5, "단서가 오른쪽에만 있으면 LTR은 찍기 수준에 머문다"
print("모든 검사를 통과했다.")
