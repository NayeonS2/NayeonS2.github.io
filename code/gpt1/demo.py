import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)  # 난수를 고정해서 실행할 때마다 같은 결과가 나오게 한다

# ---- 0. 장난감 언어 만들기 ----
# 문장 모양: "<s> the <명사> was <강조어> <형용사> and i <loved|hated> it ."
# 형용사가 긍정 단어면 반드시 "loved", 부정 단어면 "hated"가 뒤따른다.
# 라벨은 없지만, 다음 단어를 맞히려면 모델이 형용사의 감성을 스스로 알아내야 한다.
POS = "good great fun lovely brilliant sweet superb charming delightful amazing wonderful excellent".split()
NEG = "bad awful boring dull terrible poor weak messy painful bland horrible lame".split()
NOUN, INTENS = "movie book song show".split(), "very really quite".split()
WORDS = ["<s>", "<e>", "the", "was", "and", "i", "loved", "hated", "it", "."] + NOUN + INTENS + POS + NEG
ID = {w: i for i, w in enumerate(WORDS)}  # 단어 -> 토큰 번호 (어휘 크기 V = 41)
enc = lambda ws: torch.tensor([ID[w] for w in ws])


def sentence(adj):  # 라벨 없는 말뭉치 U에서 문장 하나를 뽑는다 (명사·강조어는 무작위)
    return ["<s>", "the", NOUN[torch.randint(4, ())], "was", INTENS[torch.randint(3, ())], adj,
            "and", "i", "loved" if adj in POS else "hated", "it", "."]


class GPT(nn.Module):
    """GPT-1을 12층·768차원·12헤드에서 2층·64차원·4헤드로 줄인 모델 (논문 식 (2), 4.1절)"""

    def __init__(self, V=len(WORDS), d=64, L=2, T=16):
        super().__init__()
        self.W_e, self.W_p = nn.Embedding(V, d), nn.Embedding(T, d)  # 토큰 임베딩 W_e, 학습되는 위치 임베딩 W_p
        nn.init.normal_(self.W_e.weight, std=0.02); nn.init.normal_(self.W_p.weight, std=0.02)  # N(0, 0.02) 초기화
        # 한 블록 = masked self-attention + 피드포워드(4d, GELU). 인과 마스크를 주면 decoder-only 블록이 된다.
        layer = nn.TransformerEncoderLayer(d, 4, 4 * d, dropout=0.1, activation="gelu", batch_first=True)
        self.blocks = nn.TransformerEncoder(layer, L)
        self.W_y = nn.Linear(d, 2)  # 미세조정 때 새로 붙이는 분류층 W_y (식 (3)). 사전학습에서는 쓰지 않는다.

    def forward(self, u):  # u: (B, T) 토큰 번호
        T = u.size(1)
        h = self.W_e(u) + self.W_p(torch.arange(T))  # h_0 = U W_e + W_p            -> (B, T, d)
        mask = nn.Transformer.generate_square_subsequent_mask(T)  # (T, T), 대각선 위(미래)가 -inf
        h = self.blocks(h, mask=mask, is_causal=True)  # h_l = transformer_block(h_{l-1}) -> (B, T, d)
        return h, h @ self.W_e.weight.T  # P(u) = softmax(h_n W_e^T): 입력 임베딩을 출력층에 재사용 -> (B, T, V)


def lm_loss(model, u):  # L1 (식 (1)): 앞 토큰들만 보고 다음 토큰을 맞히는 음의 로그우도
    logits = model(u[:, :-1])[1]  # 0..T-2 위치의 예측이 1..T-1 위치의 정답과 짝을 이룬다
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), u[:, 1:].reshape(-1))


# ---- 1. 사전학습: 라벨 없이 다음 토큰 예측(L1)만 학습한다 ----
gpt = GPT()
opt = torch.optim.AdamW(gpt.parameters(), lr=3e-3, weight_decay=0.01)  # 논문은 Adam + 수정된 L2(w=0.01)
for step in range(300):
    u = torch.stack([enc(sentence((POS + NEG)[i])) for i in torch.randint(24, (32,))])  # (32, 11) 미니배치
    loss = lm_loss(gpt, u)
    opt.zero_grad(); loss.backward(); opt.step()
    if step in (0, 299):  # 처음 perplexity는 어휘 크기(41) 근처, 학습 뒤에는 남은 무작위성만큼으로 내려간다
        print(f"사전학습 step {step:3d}  LM loss {loss.item():.3f}  perplexity {loss.exp().item():5.2f}")

# ---- 2. 인과 마스크 확인: 뒤쪽 토큰을 바꿔도 앞쪽 위치의 출력은 그대로여야 한다 ----
gpt.eval()  # dropout을 끈다
a = enc(sentence("good")); b = a.clone(); b[8:] = enc(["hated", "it", "."])  # 같은 문장에서 8번 위치부터만 바꾼다
with torch.no_grad():
    diff = (gpt(a[None])[0] - gpt(b[None])[0])[0, :8].abs().max().item()
print(f"인과 마스크 확인: 0~7번 위치 출력 변화 = {diff:.1e}")
assert diff < 1e-5, "미래 토큰 정보가 과거 위치로 새면 안 된다"

# ---- 3. 제로샷 (논문 5절): 미세조정 없이 다음 토큰 확률만으로 감성을 맞힌다 ----
# 논문은 SST-2에서 문장 뒤에 "very"를 붙이고 "positive"와 "negative" 중 확률이 높은 쪽을 골랐다.
# 여기서는 "... and i" 다음에 "loved"와 "hated" 중 어느 쪽 logit이 큰지로 판단한다.
seen, unseen = POS[:3] + NEG[:3], POS[3:] + NEG[3:]  # 미세조정 라벨로 보여 줄 6개 / 처음 보는 18개
truth = torch.tensor([int(w in POS) for w in unseen])
with torch.no_grad():
    nxt = gpt(torch.stack([enc(["<s>", "the", "movie", "was", "very", w, "and", "i"]) for w in unseen]))[1][:, -1]
zs_acc = ((nxt[:, ID["loved"]] > nxt[:, ID["hated"]]).long() == truth).float().mean().item()
print(f"제로샷 정확도 (처음 보는 형용사 18개): {zs_acc:.2f}")


# ---- 4. 미세조정: 형용사 6개만 라벨로 보여 주고, 처음 보는 형용사 18개로 평가한다 ----
def finetune(model, lam=0.5, steps=60):  # L3 = L2 + λ·L1 (식 (5)), 논문의 λ = 0.5
    cls = lambda ws: torch.stack([enc(["<s>", "the", "movie", "was", "very", w, "<e>"]) for w in ws])
    x, y = cls(seen), torch.tensor([int(w in POS) for w in seen])  # (6, 7) 입력과 감성 라벨
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01); model.train()
    for _ in range(steps):
        L2 = F.cross_entropy(model.W_y(model(x)[0][:, -1]), y)  # 마지막 토큰 <e>의 표현 h_l^m으로 분류 (식 (3), (4))
        loss = L2 + lam * lm_loss(model, x)  # 보조 언어 모델 목적함수를 함께 최소화
        opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        return (model.W_y(model(cls(unseen))[0][:, -1]).argmax(-1) == truth).float().mean().item()


torch.manual_seed(1); acc_pre = finetune(gpt)  # 사전학습한 모델을 미세조정
accs = []
for seed in range(5):  # 같은 구조를 사전학습 없이 처음부터 학습 (Table 5의 "w/o pre-training"), 5번 평균
    torch.manual_seed(seed); accs.append(finetune(GPT(), lam=0.0))
acc_scratch = sum(accs) / len(accs)
print(f"처음 보는 형용사 정확도  사전학습 O: {acc_pre:.2f}   사전학습 X(5회 평균): {acc_scratch:.2f}")
assert acc_pre > acc_scratch + 0.2, "사전학습한 모델이 처음 보는 단어에서도 훨씬 잘 맞혀야 한다"
print("모든 검사를 통과했다.")
