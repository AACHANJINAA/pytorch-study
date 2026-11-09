# 다음 매개변수들을 사용하여 FashionMNIST 데이터셋 을 불러옵니다:
#   root 는 학습/테스트 데이터가 저장되는 경로입니다.
#   train 은 학습용 또는 테스트용 데이터셋 여부를 지정합니다.
#   download=True 는 root 에 데이터가 없는 경우 인터넷에서 다운로드합니다.
#   transform 과 target_transform 은 특징(feature)과 정답(label) 변형(transform)을 지정합니다.

from custom_database import CustomImageDataset

import torch
from torchvision import datasets
from torchvision.transforms import ToTensor
import matplotlib.pyplot as plt


training_data = datasets.FashionMNIST(
    root="data",
    train=True,
    download=True,
    transform=ToTensor()
)

test_data = datasets.FashionMNIST(
    root="data",
    train=False,
    download=True,
    transform=ToTensor()
)

labels_map = {
     0: "T-Shirt",
    1: "Trouser",
    2: "Pullover",
    3: "Dress",
    4: "Coat",
    5: "Sandal",
    6: "Shirt",
    7: "Sneaker",
    8: "Bag",
    9: "Ankle Boot",
}
figure = plt.figure(figsize=(8, 8))
cols, rows = 3, 3
for i in range(1, cols * rows + 1):
    sample_idx = torch.randint(len(training_data), size=(1,)).item()
    img, label = training_data[sample_idx]
    figure.add_subplot(rows, cols, i)
    plt.title(labels_map[label])
    plt.axis("off")
    plt.imshow(img.squeeze(), cmap="grey")
plt.show()

from torch.utils.data import DataLoader

train_dataloader = DataLoader(training_data, batch_size=64, shuffle=True)
test_dataloader = DataLoader(test_data, batch_size=64, shuffle=True)

# 이미지와 정답(label)을 표시합니다.
train_features, train_labels = next(iter(train_dataloader))
print(f"Feature batch shape: {train_features.size()}")
print(f"Labels batch shape: {train_labels.size()}")
img = train_features[0].squeeze()
label = train_labels[0]
plt.imshow(img, cmap="gray")
plt.show()
print(f"Label: {label}")

# [메모] 실행 결과가 튜토리얼과 다른 이유
#   - shuffle=True 라서 실행할 때마다 데이터 순서가 섞인다.
#     그래서 첫 배치의 [0]번 이미지/라벨이 매번 다르다 (튜토리얼: Label 1(Trouser), 내 실행: Label 7(Sneaker)).
#   - 매번 같아야 하는 건 shape 이다:
#       Feature batch shape: torch.Size([64, 1, 28, 28])  -> [배치 64장, 채널 1(흑백), 높이 28, 너비 28]
#       Labels batch shape:  torch.Size([64])             -> 정답 64개
#   - 매번 같은 결과를 보고 싶으면 import 아래에 torch.manual_seed(0) 로 시드를 고정한다.
#     (튜토리얼과 같은 이미지가 나온다는 보장은 없음 - 튜토리얼이 쓴 시드를 모르니까)
#   - 테스트용 DataLoader 는 평가만 하므로 보통 shuffle=False 로 둔다.
