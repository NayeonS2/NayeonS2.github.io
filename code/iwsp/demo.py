import math

import torch

# 정수를 오차 없이 실어 나르려고 float64를 쓴다. 이 코드에는 난수가 없지만 관례대로 시드를 고정한다.
torch.set_default_dtype(torch.float64)
torch.manual_seed(0)


# 과제: "084,036=" 처럼 세 자리 수 A, B를 받아 최대공약수(GCD)를 "012" 처럼 세 자리로 답한다.
# 토큰 값은 숫자 그대로(0~9)이고 쉼표는 0으로 둔다. 위치 7개 = A의 세 자리, 쉼표, B의 세 자리.
def encode(a, b):
    digits = lambda n: torch.stack([n // 100, n // 10 % 10, n % 10], dim=-1)
    comma = torch.zeros_like(a)[:, None]
    return torch.cat([digits(a), comma, digits(b)], dim=-1).double()  # (N,) (N,) -> (N, 7)


class HandWrittenGCD(torch.nn.Module):
    """학습 없이 사람이 값을 정해 넣는 작은 신경망. 어텐션 1층 + ReLU 블록 1개(반복) + 읽기 층."""

    def __init__(self, rounds=1000):
        super().__init__()
        self.rounds = rounds
        # 모든 가중치는 학습하지 않으므로 requires_grad=False로 만든다.
        self.key = torch.nn.Parameter(torch.zeros(2, 7), requires_grad=False)  # 헤드 2개 x 위치 7개
        self.W1 = torch.nn.Parameter(torch.zeros(3, 2), requires_grad=False)   # [A, B] -> ReLU 3개
        self.W2 = torch.nn.Parameter(torch.zeros(2, 3), requires_grad=False)   # ReLU 3개 -> 잔차 [A, B]

    @torch.no_grad()
    def write_weights(self):
        # 데이터를 인자로 받지 않는다. 가중치는 오직 "알고리즘을 어떻게 짤지"에서 나온다.
        ln10 = math.log(10)
        k = torch.full((2, 7), -1e9)                 # 다른 수의 자리는 아주 작은 key로 가린다
        k[0, 0:3] = torch.tensor([2., 1., 0.]) * ln10  # 헤드 0은 A의 세 자리만 본다
        k[1, 4:7] = torch.tensor([2., 1., 0.]) * ln10  # 헤드 1은 B의 세 자리만 본다
        self.key.copy_(k)  # softmax를 거치면 가중치가 100/111, 10/111, 1/111이 된다
        # ReLU 세 개: r1 = relu(A - B), r2 = relu(B - A), r3 = relu(A) = A (A >= 0)
        self.W1.copy_(torch.tensor([[1., -1.], [-1., 1.], [1., 0.]]))
        # 새 A = |A - B| = r1 + r2  ->  A에 (r1 + r2 - r3)을 더한다
        # 새 B = min(A, B) = B - r2  ->  B에 (-r2)를 더한다
        self.W2.copy_(torch.tensor([[1., 1., -1.], [0., -1., 0.]]))

    def parse(self, x):
        # query가 상수라서 attention 점수는 key 그 자체다. (2, 7) 가중치로 (N, 7) 숫자를 가중 평균한다.
        w = torch.softmax(self.key, dim=-1)
        return x @ w.T * 111  # (N, 7) -> (N, 2): 100a + 10b + c = 가중 평균 x 111

    def euclid_round(self, s):
        # 잔차 연결이 있는 MLP 한 층. (A, B) -> (|A - B|, min(A, B)): 뺄셈형 유클리드 호제법 한 단계
        return s + torch.relu(s @ self.W1.T) @ self.W2.T  # (N, 2) -> (N, 3) -> (N, 2)

    def readout(self, g):
        # 남은 값 x를 자리 단위로 재고, x - 0.495에 가장 가까운 숫자를 고르면 floor(x)가 된다.
        out, done = [], torch.zeros_like(g)
        for place in (100, 10, 1):
            x = (g - done) / place
            logits = -(x[:, None] - torch.arange(10.) - 0.495) ** 2  # (N,) -> (N, 10)
            d = logits.argmax(-1)
            out.append(d)
            done = done + d * place  # 이미 쓴 자리 값을 빼서 다음 자리로 넘어간다
        return torch.stack(out, dim=-1)  # (N, 3) 자릿수 토큰

    def forward(self, x):
        s = self.parse(x)
        for _ in range(self.rounds):
            s = self.euclid_round(s)  # 같은 블록(같은 가중치)을 1,000번 반복한다
        return self.readout(s[:, 0])  # (g, 0)에 도착하면 A 자리에 g가 남는다


model = HandWrittenGCD()
model.write_weights()

# ---- 1. 가중치는 데이터 없이 정해지고, 전부 합쳐 26개다 ----
# 논문의 감사(audit)처럼, 가중치를 쓰는 코드를 다시 돌려도 값이 바뀌지 않는지 확인한다.
before = [p.clone() for p in model.parameters()]
model.write_weights()
assert all(torch.equal(a, b) for a, b in zip(before, model.parameters()))
assert not any(p.requires_grad for p in model.parameters())
n_params = sum(p.numel() for p in model.parameters())
print(f"파라미터 수: {n_params}  (key 14 + W1 6 + W2 6), 학습 단계 0회")

# ---- 2. 어텐션 한 층이 자릿수 토큰을 정수로 읽는다 ----
a, b = torch.meshgrid(torch.arange(1000), torch.arange(1000), indexing="ij")
a, b = a.flatten(), b.flatten()  # 세 자리 수 쌍 1,000 x 1,000 = 100만 개 전부
x = encode(a, b)
parsed = model.parse(x)
err = (parsed - torch.stack([a, b], dim=-1)).abs().max().item()
assert err < 1e-9
print(f"어텐션 파싱: 100만 쌍 최대 오차 {err:.1e}")

# ---- 3. ReLU 3개짜리 블록 한 번은 유클리드 호제법 한 단계와 같다 ----
s = parsed[:5000]
step = model.euclid_round(s)
expect = torch.stack([(s[:, 0] - s[:, 1]).abs(), torch.minimum(s[:, 0], s[:, 1])], dim=-1)
assert (step - expect).abs().max().item() < 1e-9
print("블록 1회 = (A, B) -> (|A-B|, min(A,B)) 확인")

# ---- 4. 가장 오래 걸리는 입력은 정확히 1,000번이 필요하다 ----
# (999, 1)은 1을 998번 빼서 (1, 1), 다시 (0, 1), (1, 0)이 되어야 멈춘다.
# float64 계산이라 B가 정확히 0이 아니라 1e-15 수준으로 남을 수 있어서, 0.5보다 작아지면 도착으로 본다.
s, rounds = model.parse(encode(torch.tensor([999]), torch.tensor([1]))), 0
while s[0, 1].item() > 0.5:
    s, rounds = model.euclid_round(s), rounds + 1
assert rounds == 1000 and abs(s[0, 0].item() - 1) < 1e-9
print(f"(999, 1)이 (g, 0) = (1, 0)에 닿기까지 {rounds}번")

# ---- 5. 무작위 2만 쌍과 경계 사례에서 정답과 똑같은 세 자리를 낸다 ----
# 100만 쌍 전부를 1,000번씩 돌리면 CPU에서 몇 분이 걸려서, 무작위 표본에 0과 999가 섞인 경계 사례를 더한다.
a = torch.cat([torch.randint(0, 1000, (20000,)), torch.tensor([0, 0, 7, 999, 1, 999, 512])])
b = torch.cat([torch.randint(0, 1000, (20000,)), torch.tensor([0, 7, 0, 1, 999, 999, 256])])
pred = model(encode(a, b))
truth = torch.gcd(a, b)  # PyTorch 내장 gcd를 정답으로 쓴다
target = torch.stack([truth // 100, truth // 10 % 10, truth % 10], dim=-1)
acc = (pred == target).all(-1).double().mean().item()
assert acc == 1.0
print(f"정확도: {acc:.4f}  ({len(a):,}쌍)")
ex = model(encode(torch.tensor([84]), torch.tensor([36])))[0].tolist()
print("예시: 084,036= ->", "".join(map(str, ex)))
print("모든 검사를 통과했다.")
