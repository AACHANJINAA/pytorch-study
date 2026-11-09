# 사용자 정의 Dataset 클래스는 반드시 3개 함수를 구현해야 합니다: 
#        __init__, __len__, and __getitem__. 
# 아래 구현을 살펴보면 FashionMNIST 이미지들은 img_dir 디렉토리에 저장되고, 
# 정답은 annotations_file csv 파일에 별도로 저장됩니다.

import os
import pandas as pd
from torch.utils.data import Dataset
from torchvision.io import read_image

class CustomImageDataset(Dataset):
    # 여기서는 이미지와 주석 파일(annotation_file)이 포함된 디렉토리와 
    # (다음 장에서 자세히 살펴볼) 두가지 변형(transform)을 초기화
    def __init__(self, annotations_file, img_dir, transform=None, target_transform=None):
        self.img_labels = pd.read_csv(annotations_file, names=['file_name', 'label'])
        self.img_dir = img_dir
        self.transform = transform
        self.target_transform = target_transform

    # 데이터셋의 샘플 개수를 반환
    def __len__(self):
        return len(self.img_labels)

    # 주어진 인덱스 idx 에 해당하는 샘플을 데이터셋에서 불러오고 반환합니다. 
    # 인덱스를 기반으로, 디스크에서 이미지의 위치를 식별하고, 
    # read_image 를 사용하여 이미지를 텐서로 변환하고, 
    # self.img_labels 의 csv 데이터로부터 해당하는 정답(label)을 가져오고, 
    # (해당하는 경우) 변형(transform) 함수들을 호출한 뒤, 
    # 텐서 이미지와 라벨을 Python 사전(dict)형으로 반환
    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.img_labels.iloc[idx, 0])
        image = read_image(img_path)
        label = self.img_labels.iloc[idx, 1]
        if self.transform:
            image = self.transform(image)
        if self.target_transform:
            label = self.target_transform(label)
        return image, label