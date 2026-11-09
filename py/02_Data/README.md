# 02_Data — Dataset과 DataLoader

참고: [PyTorch 한국어 튜토리얼 — Dataset과 DataLoader](https://tutorials.pytorch.kr/beginner/basics/data_tutorial.html)

## 파일

| 파일 | 내용 |
| --- | --- |
| `02_Dataset.py` | FashionMNIST 불러오기 → 3×3 샘플 시각화 → DataLoader로 배치 꺼내기 |
| `custom_database.py` | 사용자 정의 Dataset 클래스 `CustomImageDataset` (정의만 있음, 실행해도 출력 없음) |

실행은 저장소 맨 위 폴더(`pytorch-study`)에서 한다. `root="data"`가 현재 폴더 기준이라 거기서 실행해야 이미 받은 `data/`를 다시 쓴다.

## 튜토리얼 정리

### 1. 데이터셋 불러오기

- Fashion-MNIST: 학습 60,000장 / 테스트 10,000장, 28×28 흑백, 10개 클래스
- `datasets.FashionMNIST(root, train, download, transform)`
  - `root`: 저장 경로
  - `train`: `True`면 학습용, `False`면 테스트용
  - `download=True`: `root`에 없으면 내려받음
  - `transform` / `target_transform`: 특징(이미지) / 정답(라벨)에 적용할 변형. `ToTensor()`는 PIL 이미지를 `[0, 1]` 범위 텐서로 바꿈

### 2. 순회하고 시각화하기

- `Dataset`은 리스트처럼 인덱스로 접근한다: `img, label = training_data[i]`
- `img`는 `[1, 28, 28]` → `img.squeeze()`로 `[28, 28]`로 만들어야 `plt.imshow`로 그릴 수 있다
- `labels_map`으로 숫자 라벨을 옷 이름으로 바꿔서 제목에 표시

| 라벨 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 이름 | T-Shirt | Trouser | Pullover | Dress | Coat | Sandal | Shirt | Sneaker | Bag | Ankle Boot |

### 3. 사용자 정의 Dataset

`Dataset`을 상속하고 3개 메서드를 반드시 구현한다.

| 메서드 | 하는 일 |
| --- | --- |
| `__init__` | 객체 만들 때 한 번 실행. 라벨 CSV(`pd.read_csv`), 이미지 폴더, transform 저장 |
| `__len__` | 샘플 개수 반환 (`len(self.img_labels)`) |
| `__getitem__(idx)` | idx번 이미지 경로 → `read_image`로 텐서 → 라벨 → transform 적용 → `(image, label)` 반환 |

- 이 구조는 `img_dir`에 실제 이미지 파일들이 있고, `파일명,라벨` 형식의 CSV가 있어야 동작한다. `datasets.FashionMNIST`로 받은 데이터는 이 형식이 아니라서 지금은 구조만 익힘.
- 튜토리얼 페이지 뒤쪽에는 `{"image": ..., "label": ...}` 딕셔너리를 반환하는 버전도 있다. 둘 다 가능하지만 DataLoader에서 꺼내는 방식이 달라진다.

### 4. DataLoader로 학습 데이터 준비

`Dataset`은 샘플을 하나씩 준다. 학습할 때는 이게 필요하다.

- 여러 샘플을 **미니배치**로 묶기 → `batch_size`
- **에폭마다 섞어서** 과적합 줄이기 → `shuffle=True`
- 멀티프로세싱으로 빨리 읽기 → `num_workers`

```python
train_dataloader = DataLoader(training_data, batch_size=64, shuffle=True)
test_dataloader  = DataLoader(test_data,    batch_size=64, shuffle=True)
```

### 5. DataLoader 순회

```python
train_features, train_labels = next(iter(train_dataloader))
# Feature batch shape: torch.Size([64, 1, 28, 28])  -> [배치, 채널, 높이, 너비]
# Labels batch shape:  torch.Size([64])
```

- 한 바퀴(전체 배치)를 다 돌면 `shuffle=True`라서 다시 섞인다
- 순서를 더 세밀하게 제어하려면 `Sampler` 사용

## 하면서 막힌 것 / 알게 된 것

- **실행 결과가 튜토리얼과 다름**: `shuffle=True` 때문에 첫 배치의 `[0]`번이 매번 바뀐다 (튜토리얼은 Label 1, 내 실행은 Label 7). 같아야 하는 건 shape. 매번 같게 보려면 `torch.manual_seed(0)`. 테스트 로더는 평가용이라 보통 `shuffle=False`.
- **`NameError: name 'Dataset' is not defined`**: `from torch.utils.data import Dataset`을 빼먹음.
- **`pandas` 없음**: `.venv` 켜고 `pip install pandas`. `(.venv)`가 안 붙은 상태로 설치하면 다른 Python에 깔린다.
- **다른 파일에서 import 하려면**: 파일 이름이 숫자로 시작하면(`02_xxx.py`) `import`가 문법 에러, 확장자가 없으면 모듈로 인식 안 됨 → `custom_database.py`로 변경. 같은 폴더면 `from custom_database import CustomImageDataset`.
- **파일 나누는 기준**: 같은 흐름으로 이어지는 코드(Dataset → DataLoader)는 한 파일, 재사용할 클래스는 별도 파일.
- **Windows + `num_workers > 0`**: 실행 코드를 `if __name__ == "__main__":` 안에 넣어야 한다 (다음에 학습 루프 짤 때 주의).
