import torch
from torchvision import datasets
from torchvision.transforms import ToTensor, Lambda

ds = datasets.FashionMNIST(
    root="data",
    train=True,
    download=True,
    transform=ToTensor(),
    target_transform=Lambda(lambda y: torch.zeros(10, dtype=torch.float).scatter_(0, torch.tensor(y), value=1))
)


img, label = ds[0]

print(img.shape, img.dtype)        # torch.Size([1, 28, 28]) torch.float32
print(img.min(), img.max())        # 0 ~ 1 사이 → ToTensor()가 0~255를 0~1로 바꿈
print(label)                       # tensor([0., 0., 0., ..., 1.]) → 원-핫 벡터
print(label.argmax().item())       # 원래 정답 숫자 (첫 샘플은 9 = Ankle Boot)

#ToTensor(): PIL 이미지(0~255 정수)를 FloatTensor로 바꾸고 값을 0~1로 스케일링해요.
#Lambda(... scatter_ ...): 정답 숫자(예: 9)를 길이 10짜리 원-핫 벡터 [0,0,0,0,0,0,0,0,0,1]로 바꿔요. 
# 크기 10인 0 텐서를 만들고, scatter_로 정답 위치에만 1을 넣는 방식이에요.