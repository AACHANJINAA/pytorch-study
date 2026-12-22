# FashionMNIST 데이터셋의 이미지를 분류하는 신경망

# =============================================================================
# [이 파일의 흐름]
#   1) 연산할 장치(GPU/CPU)를 고른다
#   2) NERALNETWORK.py 의 모델을 만들고 GPU 메모리에 올린다
#   3) 랜덤 이미지 1장을 넣어 "추론(inference)"을 한 번 해 본다 (아직 학습 전이라 결과는 랜덤)
#   4) 모델을 구성하는 레이어(Flatten, Linear, ReLU, Sequential, Softmax)를 하나씩 따로 실행해 본다
#   5) 모델 안의 가중치(파라미터)를 출력해 본다
#
# [용어 대응표]
#   Tensor            ~ GPU 버퍼/텍스처. 다차원 배열이고 어느 장치 메모리에 있는지(device) 정보를 가진다.
#   shape (3, 28, 28) ~ 28x28 이미지 3장. 맨 앞 축은 보통 "배치"(한 번에 처리하는 개수)다.
#                       인스턴싱처럼 여러 개를 한 번의 호출로 처리하려고 묶는 축이다.
#   레이어(Layer)     ~ 렌더 파이프라인의 한 단계(패스). 입력 텐서를 받아 출력 텐서를 낸다.
#   파라미터          ~ 상수 버퍼에 들어 있는 값(행렬, 벡터). 다른 점은 학습이 이 값을 자동으로 바꾼다는 것.
# =============================================================================

import os
import torch
from torch import nn
from torch.utils.data import DataLoader            # (이 파일에선 아직 안 씀) 데이터셋을 배치 단위로 꺼내 주는 로더
from torchvision import datasets, transforms        # (이 파일에선 아직 안 씀) 이미지 데이터셋과 전처리 도구

# GPU OR MPS 사용가능여부
# 연산을 어느 장치에서 할지 문자열로 고른다.
#   "cuda" : NVIDIA GPU (RTX 등)
#   "mps"  : Apple Silicon GPU (Metal 백엔드)
#   "cpu"  : 둘 다 없을 때
# D3D 에서 어댑터를 열거하고 하드웨어 디바이스가 없으면 WARP(소프트웨어)로 떨어지는 것과 같은 패턴이다.
device = (
    "cuda"
    if torch.cuda.is_available()
    else "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

#print(f"Using {device} device")


# 설명
# 모델 생성 후 .to(device) 로 GPU 메모리에 업로드한다.
# 모델 안의 모든 가중치 텐서가 VRAM 으로 복사된다.
# (CPU 에서 만든 버텍스 버퍼를 GPU 리소스로 올리는 것과 같다)
# 규칙: 모델과 입력 데이터는 반드시 같은 device 에 있어야 연산할 수 있다. 다르면 에러가 난다.

from NERALNETWORK import NeuralNetwork

model = NeuralNetwork().to(device)
#print(model)

# 설명
# 랜덤 이미지 1장으로 추론을 한 번 해 본다.
#   torch.rand(1, 28, 28) : [0, 1) 범위 랜덤 값으로 채운 (배치1, 28, 28) 텐서.
#                           device=device 로 처음부터 GPU 에 만든다 (업로드 과정 생략).
#   model(X)              : forward 실행. 결과 logits 의 shape 는 (1, 10).
#   nn.Softmax(dim=1)     : 10개 점수를 "합이 1인 확률 10개"로 바꾼다 (아래 Softmax 설명 참고).
#                           dim=1 은 "10개 클래스가 있는 축"을 따라 정규화하라는 뜻이다. (dim=0 은 배치 축)
#   .argmax(1)            : 1번 축에서 가장 큰 값의 인덱스 = 예측한 클래스 번호.
# 아직 학습을 안 했으니 가중치가 랜덤이고, 예측 결과도 의미 없는 랜덤 값이다.

X = torch.rand(1, 28, 28, device=device)
logits = model(X)
pred_probab = nn.Softmax(dim=1)(logits)
y_pred = pred_probab.argmax(1)
print(f"Predicted class: {y_pred}")

# Layer
# 여기서부터는 모델 안에 들어 있던 레이어를 하나씩 꺼내 따로 실행해 본다.
# 28x28 이미지 3장(배치 3)을 예시 입력으로 쓴다.
# device 를 지정하지 않았으므로 이 텐서와 아래 레이어들은 CPU 에서 돈다.


input_image = torch.rand(3,28,28)

# nn.Flatten
# 계층을 초기화하여 각 28x28의 2D 이미지를 784 픽셀 값을 갖는 연속된 배열로 변환합니다.
# (3, 28, 28) -> (3, 784). 배치 축(3장)은 유지하고 이미지 한 장을 1D 로 편다.
# 2D 텍스처를 row-major 1D 배열로 보는 것과 같다. 연속된 메모리라면 데이터 복사 없이 view 만 바뀔 수도 있다.
flatten = nn.Flatten()
flat_image = flatten(input_image)
#print(flat_image.size())

# nn.Linear
# 저장된 가중치(weight)와 편향(bias)을 사용하여 입력에 선형 변환(linear transformation)을 적용하는 모듈입니다.
# 식: output = input @ W^T + b
#   W: (20, 784) 행렬, b: (20,) 벡터. 둘 다 생성될 때 랜덤으로 초기화된다.
#   (3, 784) @ (784, 20) = (3, 20)  -> 이미지 3장 각각을 784차원에서 20차원으로 변환.
# 그래픽스에서 정점 하나에 4x4 행렬을 곱하듯, 여기선 이미지 하나(784차원 벡터)에 20x784 행렬을 곱한다.
# 배치 3장을 한 번의 행렬곱으로 처리하는 게 GPU 가 빠른 이유다 (수천 개 정점을 한 번의 드로우로 처리하는 것과 같다).
layer1 = nn.Linear(in_features=28*28, out_features=20)
hidden1 = layer1(flat_image)
#print(hidden1.size())

# nn.ReLU
# 비선형 활성화(activation)는 모델의 입력과 출력 사이에 복잡한 관계(mapping)를 만듭니다.
# 비선형 활성화는 선형 변환 후에 적용되어 비선형성(nonlinearity) 을 도입하고, 신경망이 다양한 현상을 학습할 수 있도록 돕습니다.
# ReLU(x) = max(0, x). HLSL 로 쓰면 max(x, 0.0) 을 원소마다 적용하는 것과 같다 (아래쪽만 자르는 saturate 같은 느낌).
# 왜 필요한가: 행렬 A, B 를 연달아 곱하면 결국 (B*A) 행렬 하나와 같다.
#   Linear 만 100개 쌓아도 행렬 하나와 표현력이 같다는 뜻이다.
#   중간에 max(0, x) 같은 "꺾이는" 함수를 끼워야 곡선 같은 복잡한 관계를 표현할 수 있다.
#print(f"Before ReLU: {hidden1}\n\n")
hidden1 = nn.ReLU()(hidden1)   # nn.ReLU() 로 레이어 객체를 만들고 바로 (hidden1) 으로 호출. shape 는 (3, 20) 그대로.
#print(f"After ReLU: {hidden1}")

# nn.Sequential
# nn.Sequential 은 순서를 갖는 모듈의 컨테이너입니다.
# 데이터는 정의된 것과 같은 순서로 모든 모듈들을 통해 전달됩니다.
# 순차 컨테이너(sequential container)를 사용하여 아래의 seq_modules 와 같은 신경망을 빠르게 만들 수 있습니다.
# 아래 체인의 shape 변화:
#   (3, 28, 28) -Flatten-> (3, 784) -Linear-> (3, 20) -ReLU-> (3, 20) -Linear-> (3, 10)
# flatten, layer1 은 위에서 만든 객체를 그대로 재사용한다. 따라서 layer1 의 가중치도 같은 것을 공유한다.
seq_modules = nn.Sequential(
    flatten,
    layer1,
    nn.ReLU(),
    nn.Linear(20, 10)
)
input_image = torch.rand(3,28,28)
logits = seq_modules(input_image)   # (3, 10): 이미지 3장 x 클래스 10개 점수

# nn.Softmax
# 신경망의 마지막 선형 계층은 nn.Softmax 모듈에 전달될 ([-infty, infty] 범위의 원시 값(raw value)인) logits 를 반환합니다.
# logits는 모델의 각 분류(class)에 대한 예측 확률을 나타내도록 [0, 1] 범위로 비례하여 조정(scale)됩니다.
# dim 매개변수는 값의 합이 1이 되는 차원을 나타냅니다.
# 식: softmax(z_i) = exp(z_i) / sum_j exp(z_j)
#   exp 로 모든 값을 양수로 만들고, 전체 합으로 나눠 합이 1이 되게 한다.
#   (블렌드 가중치를 합이 1이 되도록 정규화하는 것과 같다. 다만 exp 때문에 큰 값이 훨씬 더 강조된다)
# logits 가 (3, 10) 이므로 dim=1 이면 "각 이미지마다 10개 확률의 합 = 1" 이 된다.
# dim=0 으로 하면 클래스마다 3장에 걸친 합이 1이 되어 의미가 없어진다.

softmax = nn.Softmax(dim=1)
pred_probab = softmax(logits)

# 모델 매개변수
# 신경망 내부의 많은 계층들은 매개변수화(parameterize) 됩니다.
# 즉, 학습 중에 최적화되는 가중치와 편향과 연관지어집니다.
# nn.Module 을 상속하면 모델 객체 내부의 모든 필드들이 자동으로 추적(track)되며,
# 모델의 parameters() 및 named_parameters() 메소드로 모든 매개변수에 접근할 수 있게 됩니다.
# 위쪽의 NeuralNetwork 모델(model)을 대상으로 출력한다. 출력 예:
#   linear_relu_stack.0.weight  (512, 784)   <- 0번 레이어 = 첫 Linear 의 W
#   linear_relu_stack.0.bias    (512,)
#   linear_relu_stack.2.weight  (512, 512)   <- 1번은 ReLU(파라미터 없음)라서 번호가 2로 건너뛴다
#   linear_relu_stack.2.bias    (512,)
#   linear_relu_stack.4.weight  (10, 512)
#   linear_relu_stack.4.bias    (10,)
# 전체 파라미터 수 = 784*512+512 + 512*512+512 + 512*10+10 = 약 67만 개 (float32 기준 약 2.7MB).
# param[:2] 는 앞의 2행(또는 bias 면 앞의 2개 값)만 잘라 보여 준다.
# 이 값들은 아직 랜덤이고, 다음 튜토리얼(학습)에서 손실을 줄이는 방향으로 조금씩 업데이트된다.

print(f"Model structure: {model}\n\n")

for name, param in model.named_parameters():
    print(f"Layer: {name} | Size: {param.size()} | Values : {param[:2]} \n")
