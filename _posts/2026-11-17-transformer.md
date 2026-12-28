---
title: "[LLM Foundations #1] Attention Is All You Need 논문 리뷰"
description: "트랜스포머(Transformer) 논문 Attention Is All You Need 리뷰. 셀프 어텐션, 멀티헤드 어텐션, 위치 인코딩을 수식과 그림, 직접 돌려 본 PyTorch 코드로 정리한다."
date: 2026-11-17 02:30:00 +0900
categories: [Foundations, LLM]
tags: [transformer, attention, self-attention, multi-head-attention, positional-encoding, paper-review]
math: true
mermaid: true
image:
  path: /assets/img/posts/transformer/cover.png
  alt: Attention Is All You Need 리뷰 표지
series: llm-foundations
series_order: 1
paper:
  title: "Attention Is All You Need"
  arxiv: "1706.03762"
  year: 2017
  authors: "Ashish Vaswani et al."
---

> **TL;DR**
> 2017년까지만 해도 기계 번역 모델은 RNN으로 단어를 하나씩 순서대로 읽어야 했기 때문에 학습 병렬화가 어려웠다.
> 이 논문은 순환(recurrence)과 합성곱(convolution)을 과감히 덜어내고, attention만으로 인코더와 디코더를 구성한 **Transformer**를 제안했다.
> 그 결과 WMT 2014 영→독 번역에서 기존 최고 기록을 BLEU 2.0 이상 끌어올렸고, 학습 비용도 훨씬 적게 들었다.

LLM Foundations 시리즈의 첫 글이다. 지금 쓰이는 GPT, LLaMA, Claude 같은 대규모 언어 모델은 모두 이 논문의 구조에서 출발했다. 앞으로 이어질 글에서도 여기서 정리하는 개념들을 계속 꺼내 쓰게 될 것이다.

## 이 논문이 나온 배경

2017년 당시 기계 번역과 언어 모델링의 주류는 RNN과 그 변형인 LSTM, GRU였다. RNN은 문장을 앞에서부터 한 토큰씩 읽으며 은닉 상태(hidden state) $$h_t$$를 갱신하는 구조다. 문제는 $$h_t$$를 구하려면 바로 직전의 $$h_{t-1}$$이 먼저 계산되어야 한다는 데 있다.

이런 순차적 의존성은 두 가지 뚜렷한 한계를 만들었다.

- **병렬화가 안 된다.** 100개짜리 문장을 처리하려면 100단계를 차례로 밟아야 한다. 대규모 행렬 연산을 한꺼번에 처리할 때 진가를 발휘하는 GPU의 장점을 제대로 쓰지 못하는 셈이다. 논문에서도 메모리 제약 때문에 여러 문장을 배치로 묶는 것마저 제한되어, 문장이 길어질수록 이 문제가 치명적이라고 짚고 있다.
- **장거리 의존성을 잡기 어렵다.** 문장 맨 앞 단어의 정보가 끝까지 전달되려면 은닉 상태를 수십 번 거쳐야 한다. 단계가 쌓일수록 앞쪽 정보는 자연스레 희미해진다.

물론 입력의 여러 위치 중 필요한 곳에 가중치를 두는 attention 자체는 2014년 Bahdanau 등이 이미 번역 모델에 도입한 상태였다. 거리와 무관하게 두 위치를 직접 이어 주니 두 번째 문제는 꽤 해소됐다. 하지만 당시 attention은 대부분 RNN 위에 얹어 쓰는 보조 장치였기 때문에, 순차 계산이라는 첫 번째 병목은 그대로 남아 있었다.

ConvS2S나 ByteNet처럼 CNN으로 순차 계산을 없애려는 시도도 있었다. 다만 합성곱은 한 번에 주변 몇 칸만 볼 수 있어서, 멀리 떨어진 두 단어를 연결하려면 층을 여러 겹 쌓아야 하는 부담이 따랐다.

이 논문은 여기서 한 발 더 나아가 RNN과 CNN을 아예 빼 버리고 attention만으로 모델을 짜는 선택을 했다.

## 핵심 아이디어

Transformer는 같은 문장 안의 단어끼리 서로 attention을 계산하는 **self-attention**을 기본 연산으로 삼는 인코더-디코더 모델이다. 문장의 모든 위치가 다른 모든 위치를 한 번에 직접 참조한다.

RNN이 단어를 하나씩 읽으며 기억을 덮어쓰는 방식이라면, Transformer는 모든 단어가 동시에 서로를 둘러보고 필요한 정보를 끌어오는 방식에 가깝다. 각 위치의 계산이 서로 독립적이라 행렬 곱셈 몇 번으로 한꺼번에 처리할 수 있고, 아무리 멀리 떨어진 두 단어라도 attention 한 번이면 바로 연결된다.

대신 치러야 할 대가가 하나 있다. 모든 단어를 동시에 처리하다 보니 모델이 단어의 순서를 알 길이 사라진다. "고양이가 개를 쫓았다"와 "개가 고양이를 쫓았다"를 구분하지 못하게 되는 것이다. Transformer는 이 문제를 해결하기 위해 위치 정보를 별도의 벡터로 만들어 입력에 더해 준다. 구체적인 방식은 뒤의 위치 인코딩 절에서 다룬다.

## 구조와 방법

### 전체 구조

Transformer는 기존 번역 모델과 마찬가지로 원문을 읽어 표현으로 바꾸는 인코더(encoder)와, 그 표현을 참고해 번역문을 생성하는 디코더(decoder)로 나뉜다.

![Transformer 전체 구조](/assets/img/posts/transformer/architecture.svg){: width="860" }
_Transformer의 데이터 흐름. 위쪽 인코더가 원문 전체를 한 번에 읽어 표현 z를 만들고 아래쪽 디코더는 z를 참조하면서 번역문을 한 토큰씩 만든다._

인코더는 동일한 구조의 층 $$N=6$$개를 쌓아 만든다. 각 층은 멀티헤드 self-attention으로 단어 간 정보를 주고받은 뒤, 피드포워드 신경망으로 각 위치의 표현을 개별적으로 가공하는 두 단계로 구성된다.

디코더 역시 6개 층을 쌓지만, 내부에 단계가 하나 더 들어간다. 디코더 자체의 self-attention과 피드포워드 신경망 사이에 인코더의 최종 출력을 참조하는 cross-attention이 추가되는 구조다.

모든 하위 층(sublayer)에는 입력을 출력에 그대로 더해 주는 잔차 연결(residual connection)과 층 정규화(layer normalization)가 따라붙는다. 논문 표기대로 쓰면 다음과 같다.

$$
\mathrm{LayerNorm}(x + \mathrm{Sublayer}(x))
$$

여기서 $$\mathrm{Sublayer}(x)$$는 attention이나 피드포워드 신경망 같은 각 단계의 연산을 뜻한다. 잔차 연결로 입력과 출력을 더하려면 차원이 같아야 하므로, 임베딩을 포함한 모든 층의 출력 차원을 $$d_{\text{model}}=512$$로 맞췄다.

한편 디코더에서 번역문의 $$i$$번째 단어를 예측할 때는 $$i$$번째 이후 단어를 미리 봐서는 안 된다. 그래서 디코더의 self-attention에는 마스킹(masking)이 추가된다. 학습 시에는 정답 문장 전체를 한 번에 넣어 병렬로 계산하되, 마스킹으로 미래 위치를 가려 버리는 방식이다. 덕분에 디코더도 학습 단계만큼은 병렬 처리가 가능하다.

### Scaled Dot-Product Attention

attention은 query(정보를 찾는 쪽), key(각 위치가 가진 표지), value(실제 전달될 정보) 세 요소로 정의된다. query와 각 key가 얼마나 잘 맞는지 내적으로 점수를 매기고, 그 점수를 가중치로 삼아 value를 가중 평균하는 식이다.

논문에서는 이를 Scaled Dot-Product Attention이라 부르며, 여러 query를 행렬 $$Q$$로 묶어 한 번에 계산한다.

$$
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
$$

| 기호 | 의미 | 기본 모델의 크기 |
|---|---|---|
| $$Q$$ | query 행렬. 위치마다 query 벡터가 한 행씩 들어간다 | 문장 길이 × $$d_k$$ |
| $$K$$ | key 행렬 | 문장 길이 × $$d_k$$ |
| $$V$$ | value 행렬 | 문장 길이 × $$d_v$$ |
| $$d_k$$ | query·key 벡터의 차원 | 64 |
| $$QK^\top$$ | 모든 query와 key의 내적. 위치 쌍마다 관련도 점수가 된다 | 길이 × 길이 |

결국 각 위치가 문장 전체를 훑어보고, 관련도가 높은 위치의 정보를 더 큰 비중으로 가져오는 연산이다. 전체 흐름은 아래 그림과 같다.

```mermaid
flowchart TD
    Q[Q] --> M1["MatMul<br/>Q·Kᵀ"]
    K[K] --> M1
    M1 --> S["÷ √d_k"]
    S --> Mask["Mask<br/>(decoder only)"]
    Mask --> SM[Softmax]
    SM --> M2["MatMul<br/>weights·V"]
    V[V] --> M2
    M2 --> O[Output]
```

수식에서 눈여겨볼 부분은 분모의 $$\sqrt{d_k}$$다. 논문 각주에 그 이유가 짧게 적혀 있다. query와 key의 각 성분이 평균 0, 분산 1인 독립 확률변수라고 가정하면, 두 벡터의 내적 $$q \cdot k = \sum_{i=1}^{d_k} q_i k_i$$는 평균 0, 분산 $$d_k$$를 따른다. 차원이 커질수록 내적 값의 스케일도 덩달아 커진다는 뜻이다.

내적 값이 지나치게 커지면 softmax 출력이 특정 위치 하나에 거의 1로 쏠리고 나머지는 0에 가까워진다. 이 구간에서는 softmax의 기울기(gradient)가 극도로 작아져 학습이 멈추다시피 한다. $$\sqrt{d_k}$$로 나눠 주는 것은 내적의 분산을 다시 1 근처로 되돌리기 위한 장치다. 아래 '직접 해보기' 코드에서도 $$d_k=512$$일 때 500을 넘던 분산이 $$\sqrt{d_k}$$로 나눈 뒤 1 근처로 안정되는 것을 바로 확인할 수 있다.

논문은 작은 신경망으로 점수를 구하는 덧셈 방식(additive attention, Bahdanau 방식)과도 비교했다. 이론상 계산량은 비슷하지만, 내적 방식은 이미 고도로 최적화된 행렬 곱셈 라이브러리를 그대로 탈 수 있어 실제 속도가 훨씬 빠르고 메모리도 덜 쓴다고 설명한다.

### Multi-Head Attention

attention을 한 번만 수행하면 문장 안의 여러 관계가 하나의 가중 평균으로 뭉개져 버린다. 어떤 단어는 문법적으로 걸리는 단어와 의미적으로 이어지는 단어를 동시에 참고해야 할 텐데, 가중치 분포 하나에 두 관점을 따로 담기는 어렵다.

그래서 논문은 attention을 여러 개의 헤드(head)로 쪼개 병렬로 계산하는 방식을 택했다.

$$
\mathrm{MultiHead}(Q, K, V) = \mathrm{Concat}(\mathrm{head}_1, \dots, \mathrm{head}_h)\,W^O
$$

$$
\mathrm{head}_i = \mathrm{Attention}(QW_i^Q,\; KW_i^K,\; VW_i^V)
$$

각 헤드는 저마다의 투영 행렬 $$W_i^Q, W_i^K, W_i^V$$를 거쳐 입력을 더 낮은 차원($$d_k = d_v = 64$$)으로 줄인 뒤 attention을 계산한다. 이렇게 하면 헤드마다 서로 다른 표현 공간에서 관계를 포착할 수 있다. 마지막에는 모든 헤드의 출력을 이어 붙이고(Concat) $$W^O$$를 곱해 다시 $$d_{\text{model}}$$ 차원으로 맞춘다.

기본 모델은 헤드 $$h=8$$개를 쓰며, 헤드당 차원은 $$d_{\text{model}}/h = 512/8 = 64$$다. 헤드마다 차원을 줄여 놓았기 때문에 전체 계산량은 512차원짜리 단일 헤드 attention과 거의 같다. **계산 비용은 유지하면서 관점만 여러 개로 늘린 셈이다.**

Transformer 내부에서 멀티헤드 attention이 쓰이는 곳은 세 군데다.

| 위치 | query 출처 | key·value 출처 | 역할 |
|---|---|---|---|
| 인코더 self-attention | 인코더 이전 층 | 인코더 이전 층 | 원문 단어끼리 정보 교환 |
| 디코더 self-attention (마스킹) | 디코더 이전 층 | 디코더 이전 층 (현재 위치까지만) | 지금까지 생성한 번역문 단어끼리 정보 교환 |
| 인코더-디코더 attention | 디코더 이전 층 | 인코더 최종 출력 | 번역 시 원문의 어느 부분을 참조할지 결정 |

### Position-wise Feed-Forward Network

attention이 위치끼리 정보를 섞는 단계라면, 피드포워드 신경망(FFN)은 각 위치의 표현을 독립적으로 가공하는 단계다. 모든 위치에 똑같은 신경망을 개별 적용한다.

$$
\mathrm{FFN}(x) = \max(0,\; xW_1 + b_1)\,W_2 + b_2
$$

선형 변환 두 개 사이에 ReLU를 끼운 단순한 구조다. 입출력은 512차원이고, 중간 은닉층은 $$d_{ff} = 2048$$차원으로 4배 넓혔다. 같은 층 안에서는 모든 위치가 가중치를 공유하지만, 층이 달라지면 별도의 가중치를 쓴다.

### 임베딩과 출력층

입력과 출력 토큰은 학습되는 임베딩 테이블을 거쳐 512차원 벡터로 변환된다. 논문은 인코더 임베딩, 디코더 임베딩, 그리고 디코더 마지막의 출력 선형층(softmax 직전)이 하나의 가중치 행렬을 공유하도록 설계했다. 단, 임베딩 층에서는 이 가중치에 $$\sqrt{d_{\text{model}}}$$을 곱해 사용한다.

### 위치 인코딩

앞서 짚었듯 attention은 입력 순서를 구분하지 못하는 연산이다. 단어 순서를 뒤섞어도 각 단어가 받는 attention 결과는 동일하다. 이를 보완하기 위해 Transformer는 위치마다 고유한 벡터를 만들어 임베딩에 더해 주는데, 이를 위치 인코딩(positional encoding)이라 한다.

논문은 학습 파라미터 대신 고정된 사인·코사인 함수를 사용했다.

$$
PE_{(pos,\,2i)} = \sin\!\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right), \qquad
PE_{(pos,\,2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)
$$

$$pos$$는 단어의 위치, $$i$$는 차원 인덱스다. 차원마다 진동 주기가 달라서 앞쪽 차원은 위치에 따라 빠르게 변하고, 뒤쪽 차원은 완만하게 변한다. 논문에 따르면 파장은 $$2\pi$$에서 $$10000 \cdot 2\pi$$까지 등비수열을 이룬다.

![사인 위치 인코딩 시각화](/assets/img/posts/transformer/positional_encoding.png){: width="700" }
_위치 64개 × 128차원의 위치 인코딩 값. 왼쪽(앞쪽 차원)은 위치에 따라 빠르게 바뀌고 오른쪽(뒤쪽 차원)은 천천히 바뀐다._

저자들이 이 함수를 고른 이유는 고정된 거리 $$k$$에 대해 $$PE_{pos+k}$$를 $$PE_{pos}$$의 선형 함수로 표현할 수 있기 때문이다. 모델이 상대적인 위치 관계를 쉽게 익힐 것이고, 학습 때 보지 못한 더 긴 문장에도 일반화될 수 있으리라 기대했다.

재미있는 점은 학습 가능한 위치 임베딩으로 바꿔 실험해도 성능이 거의 같았다는 것이다. 논문 Table 3 (E) 행을 보면 BLEU가 25.7로, 기본 모델(25.8)과 유의미한 차이가 없었다.

### 왜 self-attention인가

논문은 self-attention을 RNN, CNN과 세 가지 축으로 비교한다. 층당 계산량, 병렬화를 가로막는 순차 연산 수, 그리고 두 위치 사이 신호가 통과해야 하는 최대 경로 길이다. 경로가 짧을수록 멀리 떨어진 단어 간의 관계를 배우기 유리하다.

| 층 종류 | 층당 계산량 | 순차 연산 수 | 최대 경로 길이 |
|---|---|---|---|
| Self-Attention | $$O(n^2 \cdot d)$$ | $$O(1)$$ | $$O(1)$$ |
| Recurrent | $$O(n \cdot d^2)$$ | $$O(n)$$ | $$O(n)$$ |
| Convolutional | $$O(k \cdot n \cdot d^2)$$ | $$O(1)$$ | $$O(\log_k n)$$ |

_수치 출처: 원 논문 Table 1. $$n$$은 문장 길이, $$d$$는 표현 차원, $$k$$는 합성곱 커널 크기다._

self-attention은 순차 연산과 최대 경로 길이가 모두 $$O(1)$$이다. 대신 계산량이 문장 길이의 제곱($$n^2$$)에 비례한다는 약점이 있다. 번역처럼 문장 길이 $$n$$이 표현 차원 $$d$$보다 짧은 경우가 많을 때는 RNN보다 빠르지만, **이 $$n^2$$ 항은 훗날 긴 문맥을 다루는 LLM 시대에 가장 큰 병목으로 돌아온다.** (이 문제는 이후 FlashAttention 편에서 본격적으로 다룰 예정이다.)

### 학습 설정

이 논문의 학습 레시피는 이후 수많은 Transformer 모델의 기본값처럼 쓰였다. 주요 설정은 다음과 같다.

| 항목 | 설정 | 출처 |
|---|---|---|
| 데이터 (영→독) | WMT 2014, 약 450만 문장 쌍, BPE 공유 어휘 약 37,000개 | 5.1절 |
| 데이터 (영→불) | WMT 2014, 3,600만 문장, word-piece 어휘 32,000개 | 5.1절 |
| 배치 | 원문 약 25,000 토큰 + 번역문 약 25,000 토큰 | 5.1절 |
| 하드웨어 | NVIDIA P100 GPU 8개 1대 | 5.2절 |
| 학습 시간 | base 10만 스텝(약 12시간), big 30만 스텝(3.5일) | 5.2절 |
| 옵티마이저 | Adam, $$\beta_1=0.9$$, $$\beta_2=0.98$$, $$\epsilon=10^{-9}$$ | 5.3절 |
| 정규화 | dropout 0.1 (base), label smoothing 0.1 | 5.4절 |

학습률은 고정하지 않고 스텝에 따라 조절하는 스케줄을 썼다.

$$
lrate = d_{\text{model}}^{-0.5} \cdot \min\left(step^{-0.5},\; step \cdot warmup^{-1.5}\right)
$$

초반 $$warmup = 4000$$ 스텝 동안 학습률을 선형으로 끌어올린 뒤, 이후에는 스텝 수의 제곱근에 반비례해 서서히 낮춘다. 이 식대로라면 4000스텝에서 최댓값 약 $$7.0 \times 10^{-4}$$를 찍는다.

![학습률 스케줄](/assets/img/posts/transformer/lr_schedule.png){: width="650" }
_논문 5.3절 식에 따른 학습률 곡선. warmup을 8000으로 늘리면 최고점이 낮아지고 늦게 온다._

정답 확률을 1 대신 0.9처럼 조금 낮춰 학습하는 label smoothing에 대해서는 논문도 꽤 솔직한 코멘트를 남겼다. 모델이 예측에 덜 확신을 갖도록 만들기 때문에 perplexity는 오히려 나빠지지만, 최종 정확도와 BLEU 점수는 올라간다는 것이다.

## 실험 결과

### 번역 성능과 학습 비용

![BLEU와 학습 비용 비교](/assets/img/posts/transformer/bleu_vs_cost.png){: width="700" }
_영→독 번역 BLEU와 학습 비용(FLOPs). 왼쪽 위로 갈수록 적은 비용으로 높은 성능을 낸 모델이다. 수치 출처: 원 논문 Table 2._

| 모델 | BLEU 영→독 | BLEU 영→불 | 학습 비용 영→독 (FLOPs) |
|---|---|---|---|
| GNMT + RL | 24.6 | 39.92 | $$2.3 \times 10^{19}$$ |
| ConvS2S | 25.16 | 40.46 | $$9.6 \times 10^{18}$$ |
| MoE | 26.03 | 40.56 | $$2.0 \times 10^{19}$$ |
| ConvS2S 앙상블 | 26.36 | 41.29 | $$7.7 \times 10^{19}$$ |
| **Transformer (base)** | **27.3** | 38.1 | $$3.3 \times 10^{18}$$ |
| **Transformer (big)** | **28.4** | **41.8** | $$2.3 \times 10^{19}$$ |

_수치 출처: 원 논문 Table 2 (newstest2014)._

표에서 가장 먼저 눈이 가는 쪽은 base 모델이다. 학습 비용이 $$3.3 \times 10^{18}$$ FLOPs로 비교군 중 가장 적게 들었는데도, **영→독 번역에서 앙상블 모델까지 포함한 기존 모든 기록을 27.3으로 넘어섰다.** big 모델은 28.4를 기록하며 기존 최고치와 BLEU 2.0 이상의 격차를 벌렸다.

영→불 번역에서도 big 모델이 단일 모델 최고점을 찍었다. 참고로 원문을 읽다 보면 작은 불일치가 하나 보이는데, Table 2에는 영→불 big 모델의 BLEU가 41.8로 나와 있지만 본문 6.1절에는 41.0으로 적혀 있다. 위 표는 Table 2 기준이다.

### 어떤 구성 요소가 중요했나

논문은 base 모델에서 구성 요소를 하나씩 바꿔 가며 영향을 재는 ablation study(Table 3)도 함께 실었다. 여기서 챙겨 볼 만한 결과는 네 가지다.

![헤드 수에 따른 BLEU](/assets/img/posts/transformer/heads_ablation.png){: width="650" }
_전체 계산량을 고정한 채 헤드 수와 헤드당 차원을 바꿨을 때의 BLEU (개발 세트 newstest2013). 수치 출처: 원 논문 Table 3 (A) 행._

- **헤드 수는 너무 적어도, 너무 많아도 손해다.** 헤드가 1개일 때는 최적 설정보다 BLEU가 0.9 낮았고, 반대로 32개까지 늘려도 25.4로 다시 떨어졌다. 헤드가 지나치게 많아지면 헤드당 차원이 16까지 쪼그라들기 때문으로 보인다.
- **key 차원 $$d_k$$를 줄이면 성능이 하락한다.** 저자들은 이를 두고 query와 key의 호환성을 판단하는 일이 생각보다 까다로우며, 단순 내적보다 정교한 함수가 도움이 될 수 있다고 해석했다.
- **모델이 클수록 좋고, dropout의 영향이 크다.** dropout을 끄면 BLEU가 24.6으로 기본 모델(25.8) 대비 1.2나 떨어진다.
- **위치 인코딩 방식의 차이는 미미했다.** 앞서 본 것처럼 고정된 사인 함수와 학습형 위치 임베딩이 거의 같은 점수를 냈다.

### 번역 밖에서도 통하나

저자들은 Transformer가 번역 전용 구조가 아님을 보이기 위해 영어 구문 분석(constituency parsing)에도 적용해 봤다. 출력이 입력보다 훨씬 길고 문법적 제약이 까다로워 당시 RNN 기반 seq2seq 모델이 애를 먹던 과제다.

과제에 맞춘 튜닝을 거의 하지 않았는데도 4층 Transformer는 WSJ 데이터만으로 F1 91.3, 추가 데이터를 활용한 준지도 학습에서 F1 92.7을 기록했다(Table 4). 논문은 RNN Grammar 하나를 제외하면 기존에 보고된 모델들보다 앞선 수치이며, 특히 4만 문장뿐인 WSJ 데이터만으로 당시 널리 쓰이던 BerkeleyParser를 넘었다는 점을 강조한다.

## 이 논문이 바꾼 것

논문 결론에서 저자들은 Transformer를 텍스트 너머 이미지, 오디오, 비디오로 확장하고 싶다는 포부를 적었다. 돌이켜 보면 실제 파급력은 그 이상이었다.

가장 큰 흐름은 **인코더와 디코더가 쪼개져 각자의 갈래로 진화한 것**이다. 이듬해인 2018년, 디코더만 떼어 낸 GPT와 인코더만 떼어 낸 BERT가 나란히 등장했다. 그중 GPT 계열은 GPT-3와 LLaMA를 거쳐 지금의 대규모 언어 모델 표준으로 자리 잡았다.

```mermaid
flowchart LR
    T["Transformer<br/>2017"] --> E["Encoder only<br/>BERT (2018)"]
    T --> D["Decoder only<br/>GPT (2018)"]
    T --> ED["Encoder-Decoder<br/>T5 (2019)"]
    T --> V["Vision<br/>ViT (2020)"]
    D --> G3["GPT-3 (2020)"]
    G3 --> L["LLaMA (2023)<br/>and today's LLMs"]
```

세부 모듈도 꽤 많이 바뀌었다. 지금의 LLM은 큰 뼈대는 유지하되 내부 부품을 여럿 교체한 형태다. 사인 위치 인코딩 대신 회전 위치 임베딩(RoPE)을, ReLU 피드포워드 대신 SwiGLU를 쓰는 경우가 흔하다. 층 정규화 위치도 달라졌다. 원 논문은 잔차를 더한 뒤 정규화하는 Post-LN 방식을 썼지만, 모델이 깊어질수록 학습 안정성이 떨어져 이후에는 정규화를 먼저 하는 Pre-LN이 대세가 됐다. (이 변화들은 뒤이은 RoPE 편과 LLaMA 편에서 자세히 짚어 볼 예정이다.)

모델 규모가 커지면서 효율성 연구도 쏟아졌다. 문장 길이의 제곱으로 커지는 attention 비용과, 추론 시 토큰을 하나씩 뽑아야 하는 디코더의 구조적 한계가 가장 비싼 병목이 되었기 때문이다. FlashAttention, KV cache, GQA, PagedAttention 같은 기법들이 모두 이 지점을 파고든 결과물이다.

## 한계와 다음 편

이 논문은 번역 과제에서 Transformer의 가능성을 확실히 증명했지만, 몇 가지 숙제를 남겨 둔 채 마무리됐다.

우선 문장 길이의 제곱에 비례하는 계산량이다. 저자들도 이를 의식해 주변 $$r$$개 위치만 보는 제한된 self-attention을 향후 과제로 언급했다. 디코더의 순차적 생성 역시 그대로 남았다. 학습은 병렬로 처리해도 실제 추론 때는 토큰을 하나씩 만들어야 하므로, 논문 결론에도 "생성을 덜 순차적으로 만드는 것"이 다음 목표로 적혀 있다.

마지막으로 이 모델은 번역이라는 단일 과제를 위해 처음부터 학습한 모델이었다. 대량의 텍스트로 사전학습(pre-training)을 거친 뒤 여러 과제에 적용하는 패러다임은 아직 나오기 전이었다. 다음 편에서는 바로 이 지점에 답을 내놓은 GPT-1(2018)을 살펴본다. Transformer의 디코더만 떼어 내 대규모 텍스트로 먼저 학습시키면 어떤 변화가 생기는지 정리해 볼 예정이다.

## 직접 해보기

아래 코드는 논문의 핵심 모듈을 PyTorch로 직접 구현하고, 제대로 동작하는지 스스로 검증하는 스크립트다. 외부 데이터나 사전학습 가중치 없이 CPU만으로 몇 초 안에 끝난다.

버튼을 누르면 Google Colab에서 별도 설치 없이 바로 실행해 볼 수 있다.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg){: .colab-badge }](https://colab.research.google.com/github/NayeonS2/NayeonS2.github.io/blob/main/code/transformer/demo.ipynb)

스크립트가 확인하는 항목은 네 가지다.

1. 직접 구현한 attention이 PyTorch 내장 `scaled_dot_product_attention`과 같은 결과를 내는지, 마스킹이 미래 위치를 정확히 가리는지 확인한다.
2. 멀티헤드 attention의 입출력 차원이 맞고, attention 가중치의 합이 1인지 확인한다.
3. 내적의 분산이 $$d_k$$에 비례하다가 $$\sqrt{d_k}$$로 나누면 1 근처로 돌아오는지 확인한다.
4. 위치 인코딩에서 같은 거리만큼 떨어진 두 위치 쌍의 내적이 일치하는지 확인한다. 사인·코사인 덧셈 정리 덕분에 $$PE_{pos} \cdot PE_{pos+k}$$는 $$pos$$와 무관하게 거리 $$k$$에만 의존한다.

<!-- demo: transformer -->
```python
import math

import torch
import torch.nn.functional as F

torch.manual_seed(0)  # 난수를 고정해서 실행할 때마다 같은 결과가 나오게 한다


def attention(q, k, v, mask=None):
    """Scaled dot-product attention: softmax(QK^T / sqrt(d_k)) V  (논문 식 (1))

    q, k, v: (..., T, d_k) 모양. 앞쪽 차원(배치, 헤드)은 몇 개든 상관없다.
    mask: (T, T) bool 텐서. True인 칸만 볼 수 있고 False인 칸은 가린다.
    """
    d_k = q.size(-1)
    # 모든 query와 모든 key의 내적을 한 번에 계산한다 -> (..., T, T)
    # scores[i, j]는 "i번째 위치가 j번째 위치와 얼마나 관련 있는가"를 뜻한다.
    # sqrt(d_k)로 나누는 이유는 아래 3번 검사에서 직접 확인한다.
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)
    if mask is not None:
        # 가릴 칸을 -inf로 채우면 softmax를 거친 뒤 가중치가 정확히 0이 된다.
        scores = scores.masked_fill(~mask, float("-inf"))
    # 마지막 축(key 방향)으로 softmax를 하면 각 query의 가중치 합이 1이 된다.
    weights = scores.softmax(dim=-1)
    # 가중치로 value를 가중 평균한다 -> (..., T, d_k)
    return weights @ v, weights


class MultiHeadAttention(torch.nn.Module):
    """MultiHead(Q, K, V) = Concat(head_1, ..., head_h) W^O  (논문 3.2.2절)"""

    def __init__(self, d_model, h):
        super().__init__()
        assert d_model % h == 0  # d_model을 헤드 수로 나눠 떨어져야 헤드마다 같은 차원을 줄 수 있다
        self.h, self.d_k = h, d_model // h  # 논문 기본값: h=8, d_k=512/8=64
        # W^Q, W^K, W^V: 헤드 h개의 투영 행렬을 (d_model -> d_model) 하나로 묶어 둔 것이다.
        # 출력 d_model 차원을 h조각으로 자르면 헤드별 W_i^Q, W_i^K, W_i^V가 된다.
        self.w_q = torch.nn.Linear(d_model, d_model)
        self.w_k = torch.nn.Linear(d_model, d_model)
        self.w_v = torch.nn.Linear(d_model, d_model)
        self.w_o = torch.nn.Linear(d_model, d_model)  # 헤드를 이어 붙인 뒤 곱하는 W^O

    def split(self, x):
        # (B, T, d_model) -> (B, T, h, d_k) -> (B, h, T, d_k)
        # 헤드 축을 앞으로 빼면 attention()이 모든 헤드를 한 번에 병렬로 계산한다.
        B, T, _ = x.shape
        return x.view(B, T, self.h, self.d_k).transpose(1, 2)

    def forward(self, x_q, x_kv, mask=None):
        # self-attention이면 x_q와 x_kv에 같은 텐서를 넣는다.
        # cross-attention이면 x_q는 디코더 쪽, x_kv는 인코더 출력 z를 넣는다.
        q, k, v = self.split(self.w_q(x_q)), self.split(self.w_k(x_kv)), self.split(self.w_v(x_kv))
        out, weights = attention(q, k, v, mask)  # out: (B, h, T, d_k)
        B, _, T, _ = out.shape
        # (B, h, T, d_k) -> (B, T, h, d_k) -> (B, T, h*d_k): 헤드 h개의 결과를 이어 붙인다(Concat)
        out = out.transpose(1, 2).reshape(B, T, self.h * self.d_k)
        return self.w_o(out), weights  # W^O로 섞어서 다시 (B, T, d_model)로 돌려준다


def positional_encoding(max_len, d_model):
    """사인·코사인 위치 인코딩 (논문 3.5절)

    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    """
    pos = torch.arange(max_len).unsqueeze(1)  # (max_len, 1): 위치 0, 1, 2, ...
    # 1 / 10000^(2i/d_model)을 차원 쌍마다 계산한다 -> (d_model/2,)
    # exp(log(.))로 바꿔 쓴 것은 큰 거듭제곱을 직접 계산하지 않으려는 흔한 구현 방식이다.
    div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
    pe = torch.zeros(max_len, d_model)
    pe[:, 0::2] = torch.sin(pos * div)  # 짝수 번째 차원에는 sin
    pe[:, 1::2] = torch.cos(pos * div)  # 홀수 번째 차원에는 cos
    return pe


# ---- 1. 직접 구현한 attention이 PyTorch 내장 함수와 같은 값을 내는지 확인 ----
# 배치 2개, 헤드 4개, 문장 길이 6, 헤드당 차원 16인 무작위 q, k, v를 만든다.
B, h, T, d_k = 2, 4, 6, 16
q, k, v = torch.randn(B, h, T, d_k), torch.randn(B, h, T, d_k), torch.randn(B, h, T, d_k)
# 아래 삼각 행렬(대각선 포함)만 True인 causal 마스크.
# i번째 query는 0..i번째 key만 볼 수 있다. 디코더 self-attention이 쓰는 마스크다.
causal = torch.tril(torch.ones(T, T, dtype=torch.bool))

ours, w = attention(q, k, v, causal)
ref = F.scaled_dot_product_attention(q, k, v, attn_mask=causal)  # PyTorch 내장 구현(정답 기준)
print("max |ours - torch| :", f"{(ours - ref).abs().max().item():.2e}")  # 부동소수점 오차 수준이면 같은 값이다
assert torch.allclose(ours, ref, atol=1e-5)
# 대각선 위쪽(미래 위치)의 가중치가 전부 0인지 확인한다.
assert torch.all(w.triu(diagonal=1) == 0), "미래 위치에 attention이 새면 안 된다"
# 4번째 query(인덱스 3)는 앞의 네 위치만 보므로 뒤의 두 값이 0이어야 한다.
print("4번째 query의 가중치:", [round(x, 3) for x in w[0, 0, 3].tolist()])

# ---- 2. 멀티헤드 attention의 입출력 모양 확인 ----
d_model, heads = 64, 8  # 헤드당 차원은 64 / 8 = 8
mha = MultiHeadAttention(d_model, heads)
x = torch.randn(B, T, d_model)
y, w = mha(x, x)  # self-attention: query와 key·value가 같은 입력에서 나온다
print("입력", tuple(x.shape), "-> 출력", tuple(y.shape), "/ 가중치", tuple(w.shape))
# 출력은 입력과 같은 모양이어야 잔차 연결(x + Sublayer(x))로 더할 수 있다.
assert y.shape == x.shape and w.shape == (B, heads, T, T)
# 헤드마다, query마다 가중치를 key 방향으로 더하면 1이어야 한다(softmax의 성질).
assert torch.allclose(w.sum(-1), torch.ones(B, heads, T)), "가중치 합은 1이어야 한다"

# ---- 3. 왜 sqrt(d_k)로 나누는가: 내적의 분산은 d_k에 비례한다 ----
# 성분이 평균 0, 분산 1인 무작위 벡터 쌍 1만 개의 내적을 구해 분산을 잰다.
# 이론상 내적의 분산은 d_k이고 sqrt(d_k)로 나누면 1이 된다(논문 각주 4).
for d in (16, 64, 512):
    a, b = torch.randn(10000, d), torch.randn(10000, d)
    dots = (a * b).sum(-1)  # 행마다 a·b 내적 -> (10000,)
    print(f"d_k={d:>3}  내적 분산={dots.var().item():7.1f}  sqrt(d_k)로 나눈 뒤={(dots / math.sqrt(d)).var().item():.2f}")

# ---- 4. 위치 인코딩: 같은 거리만큼 떨어진 위치끼리는 내적이 같다 ----
# sin·cos 덧셈 정리 때문에 PE[p]·PE[p+k] = sum_i cos(k * w_i) 이고 p와는 상관이 없다.
# 즉 두 위치 사이의 "거리"만 내적에 남는다. 거리 3인 두 쌍(10,13), (30,33)으로 확인한다.
pe = positional_encoding(50, d_model)
d1 = (pe[10] @ pe[13]).item()
d2 = (pe[30] @ pe[33]).item()
print(f"PE[10]·PE[13] = {d1:.4f},  PE[30]·PE[33] = {d2:.4f}")
assert abs(d1 - d2) < 1e-4
print("모든 검사를 통과했다.")  # 위의 assert가 하나라도 실패하면 이 줄까지 오지 않는다
```

실제 실행 결과는 아래와 같다.

<!-- demo-output: transformer -->
```text
max |ours - torch| : 2.38e-07
4번째 query의 가중치: [0.206, 0.077, 0.132, 0.585, 0.0, 0.0]
입력 (2, 6, 64) -> 출력 (2, 6, 64) / 가중치 (2, 8, 6, 6)
d_k= 16  내적 분산=   15.5  sqrt(d_k)로 나눈 뒤=0.97
d_k= 64  내적 분산=   63.8  sqrt(d_k)로 나눈 뒤=1.00
d_k=512  내적 분산=  503.6  sqrt(d_k)로 나눈 뒤=0.98
PE[10]·PE[13] = 25.5870,  PE[30]·PE[33] = 25.5870
모든 검사를 통과했다.
```

_실행 환경: Python 3.12.16, PyTorch 2.15.0, CPU. `assert`가 하나라도 실패하면 마지막 줄이 출력되지 않는다._

4번째 query의 가중치를 보면 다섯 번째와 여섯 번째 값이 0이다. 디코더 마스킹 덕분에 4번째 위치는 자기 자신을 포함한 앞의 네 위치만 참조하고 있음을 확인할 수 있다.

## 내 생각

논문을 다시 읽으며 가장 크게 와닿은 점은 이 논문의 진짜 무기가 attention 자체가 아니었다는 것이다. attention은 Bahdanau 이후 이미 3년 가까이 번역 모델에 쓰이고 있었다. 이 논문이 실제로 해낸 일은 RNN을 걷어 내고 학습 과정 전체를 커다란 행렬 곱셈의 묶음으로 바꿔 놓은 것이다. GPU가 가장 잘하는 연산에 아키텍처를 맞춘 셈이고, base 모델이 P100 8장으로 12시간 만에 기존 앙상블을 넘어선 결과도 그 연장선에서 읽힌다. **정교한 모델링 아이디어보다 하드웨어에 잘 맞는 구조가 결국 이긴다**는 흐름은 몇 년 뒤 스케일링 법칙 논문들로 그대로 이어진다.

9년이 지난 시점에서 돌아보면 남은 것과 바뀐 것이 꽤 선명하다. query·key·value 기반의 attention, 잔차 연결, 위치별 피드포워드라는 큰 뼈대는 지금의 LLM에도 거의 그대로 남아 있다. 반면 저자들이 나름의 가설을 세워 고른 세부 부품은 대부분 교체됐다. 사인 위치 인코딩이 대표적이다. 학습 때보다 긴 문장에도 통하리라 기대했지만, 이후 ALiBi 논문은 사인 위치 인코딩이 학습 길이를 넘어가면 성능이 급격히 떨어진다는 실험 결과를 내놓았다. 가설이 틀렸다기보다는 문장 길이가 수십 토큰 수준이던 당시 번역 과제에서는 검증하기 어려웠던 문제로 보는 편이 맞겠다.

작은 디테일의 무게도 새삼 느꼈다. $$\sqrt{d_k}$$로 나누는 이유는 본문이 아니라 각주 한 줄에 불과하다. 그런데 위 코드에서 $$d_k=512$$일 때 내적 분산이 500을 넘는 걸 직접 확인하고 나니, 그 한 줄이 빠졌으면 학습 자체가 제대로 굴러가지 않았겠다는 게 단번에 납득된다.

시리즈를 이 논문으로 연 이유도 여기에 있다. 앞으로 다룰 논문들은 대부분 여기서 나온 구성 요소 하나를 갈아 끼우거나, 규모를 키우거나, 연산을 더 빠르게 만드는 이야기다. GPT는 디코더만 떼어 냈고, FlashAttention은 $$n^2$$ 연산을 메모리 관점에서 다시 짰으며, RoPE는 위치 인코딩을 교체했다. 이후 글들을 읽을 때 "Transformer의 어느 모듈을 건드린 연구인가"를 먼저 짚어 보면 전체 맥락이 훨씬 수월하게 잡힐 것이다.

## 참고 자료

- Vaswani et al., "Attention Is All You Need", NeurIPS 2017. [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
- 공식 코드: [tensorflow/tensor2tensor](https://github.com/tensorflow/tensor2tensor)
- Bahdanau et al., "Neural Machine Translation by Jointly Learning to Align and Translate", 2014. [arXiv:1409.0473](https://arxiv.org/abs/1409.0473)
- Xiong et al., "On Layer Normalization in the Transformer Architecture", 2020. [arXiv:2002.04745](https://arxiv.org/abs/2002.04745)
- Press et al., "Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation" (ALiBi), ICLR 2022. [arXiv:2108.12409](https://arxiv.org/abs/2108.12409)
