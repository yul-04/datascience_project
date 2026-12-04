# datascience_project

## 최종 결과

Amazon 의류·신발·주얼리 상호작용으로 사용자별 상품 20개를 추천합니다. 사용자 36,043명, 상품 19,547개, 학습 상호작용 615,942건이며, 평가 지표는 Recall@20입니다.

| 모델 | 로컬 검증 시드 42 | 로컬 검증 시드 43 | 로컬 검증 시드 46 | Kaggle 공개 점수 |
| --- | ---: | ---: | ---: | ---: |
| 인기 상품 기준선 | 0.0214365 | — | — | 0.02292 |
| 최종 조합 | 0.0752527 | 0.0782080 | 0.0768588 | **0.07864** |

### 최종 추천 방식

1. **후보 생성**. LightGCN·XSimGCL 그래프 점수, 구매 인증 정보를 가중한 비대칭 Item-Item CF, EASE, Ordering Artifact 등을 활용해 추천 후보를 모읍니다. 상품 텍스트 유사도와 스토어·카테고리 정보로 후보를 보강합니다.
2. **재순위화**. 후보 집합을 함께 보는 Set Transformer와 사용자 이력을 활용하는 HistoryRanker의 점수를 75:25로 결합합니다. 상호작용 이력이 20개 이하인 사용자에게는 기본 학습과 마스킹을 달리한 학습에서 얻은 Set Transformer 점수를 50:50으로 평균합니다.
3. **Top-20 생성**. 전체 학습 데이터로 만든 후보에 랭커를 적용하고, 사용자가 이미 상호작용한 상품을 제외해 20개를 제출합니다.

### 데이터와 사전학습 모델

추천 실험의 입력은 대회에서 제공한 사용자·상품 상호작용, 리뷰, 상품 메타데이터입니다. 상품 제목·카테고리·특징·설명의 벡터를 추출할 때는 외부 사전학습 모델 [`intfloat/e5-small-v2`](https://huggingface.co/intfloat/e5-small-v2)의 가중치를 고정해 사용했습니다. 외부 데이터셋을 별도로 내려받아 추천 모델의 학습 데이터에 추가한 사례는 없습니다. Ordering Artifact 활용 범위는 아래 대회 공지를 참고하세요.

### 로컬 제출 파일

최고 점수를 기록한 `submission.csv`는 `experiments/product_neighbor_set_ranker_seed46_final_history25_metadata_selective50_augmented_history20_alternate_blend50_category_transition_raw_metadata/`에 있습니다. 사용자 36,043명의 추천 결과를 담고 있습니다. `datasets/`와 `experiments/`는 Git에서 제외됩니다. 최종 제출 스크립트와 학습 산출물은 로컬 `experiments/`에 있으며, 아래 명령은 해당 스크립트와 필요한 선행 산출물이 있는 환경에서 실행할 수 있습니다.

```powershell
python .\experiments\submit_product_neighbor_seed46.py --raw-metadata-expansion
```

## 인기 상품 기준선 실행

프로젝트 루트의 `datasets/`에 데이터를 보관합니다. 첫 실행에 필요한 파일은 `train.csv`, `test.csv`이며, 같은 폴더에 `sample_submission.csv`가 있으면 사용자 목록과 컬럼도 대조합니다.

```powershell
python baseline.py --data-dir .\datasets --output-dir .\experiments\popularity
```

`baseline.py`는 Python 표준 라이브러리만 사용합니다. Gram에서 CPU로 실행할 수 있습니다.

1. 사용자별 고유 상품의 약 10%를 시드 42로 무작위 분리합니다. 두 상품 이상인 사용자는 최소 한 상품을 검증에 배정하고 학습에도 최소 한 상품을 남깁니다. 상품이 하나인 사용자는 학습에만 포함됩니다.
2. 검증용 학습 데이터에서 상품을 소비한 사용자 수를 집계해 인기순으로 추천합니다. 사용자가 학습에서 이미 본 상품은 제외합니다. 같은 인기도는 상품 ID 오름차순으로 정렬합니다.
3. 전체 적중 수를 사용자별 `min(20, 정답 상품 수)`의 합으로 나누어 Recall@20을 계산합니다.
4. 원본 학습 데이터 전체로 인기도를 다시 계산하고, `test.csv`의 순서대로 모든 사용자에게 중복 없는 상품 20개를 추천합니다. 원본 학습에서 본 상품은 제외합니다.

실행 결과는 기본적으로 `outputs/popularity`에 저장되며 Git에서 제외됩니다. `--output-dir`로 리포 밖 경로를 지정할 수도 있습니다. 같은 출력 폴더를 다시 사용하면 이전 결과를 덮어씁니다.

- `metrics.json`에 데이터 집계와 검증 Recall@20이 기록됩니다.
- `validation.csv`에 검증용으로 분리한 사용자·상품 쌍이 저장됩니다. 후속 모델도 이 쌍을 학습에서 제외해 같은 조건에서 비교합니다.
- `submission.csv`에 제출 형식의 추천 결과가 저장됩니다.

원본 파일의 행 순서는 유지됩니다. 기준선은 `(user_id, item_id)` 중복을 메모리에서 합치고, 모든 상호작용을 동일하게 취급합니다. 메타데이터와 리뷰를 활용할 때는 `train.csv`와 `train_reviews.jsonl`의 원본 행 대응을 보존해야 합니다. 타임스탬프 단위는 밀리초입니다.

## 초기 실험 순서

1. `datasets/`에 데이터를 준비하고 인기 상품 기준선을 실행합니다. 실제 데이터 집계, Recall@20, 제출 형식을 확인합니다.
2. GPU 노트북의 RTX 4060 Laptop 8GB에서 `lightgcn.py`를 실행합니다. 처음 5 epoch의 시간과 메모리를 측정한 뒤 학습량을 정합니다.
3. 동일한 검증 데이터에서 LightGCN 설정을 비교합니다. Ordering Artifact, 상품 메타데이터와 리뷰는 각각 추가했을 때의 점수 변화를 측정합니다.
4. 선택한 설정을 원본 학습 데이터 전체에 적용해 최종 제출 파일을 생성합니다.

## 초기 두 모델의 추천 방식

### 인기 상품 추천

`baseline.py`는 상품별로 상호작용한 사용자 수를 세어 전체 인기 순위를 만듭니다. 모든 사용자가 이 순위를 공유하며, 각 사용자가 이미 본 상품을 제외한 상위 20개를 추천합니다. 예를 들어 운동화를 자주 산 사용자도 전체 인기 순위에 가방이 많으면 가방을 추천받을 수 있습니다.

실행이 빠르고 이후 모델의 비교 기준이 됩니다. 이번 실행에서 로컬 검증 Recall@20은 **0.0214365**, 사용자가 보고한 Kaggle 점수는 **0.02292**였습니다.

### LightGCN

`lightgcn.py`는 사용자와 상품을 각각 그래프의 노드로 만들고, 상호작용이 있는 사용자와 상품을 선으로 연결합니다. 사용자와 상품마다 학습 가능한 숫자 벡터인 임베딩을 만들며, 기본값은 64차원입니다.

연결된 이웃의 벡터를 차수로 정규화해 모으는 연산을 기본 3회 수행합니다. 이를 통해 사용자 → 상품 → 다른 사용자의 구매 패턴이 전달됩니다. 초기 벡터와 각 단계의 벡터를 평균한 뒤, 사용자 벡터와 상품 벡터의 내적으로 추천 점수를 구합니다. 예를 들어 A와 B가 같은 운동화를 구매했고 B가 러닝 양말도 구매했다면, 이런 연결이 A에게 러닝 양말을 추천하는 데 도움이 될 수 있습니다. 이 구조와 레이어 평균은 LightGCN 논문을 따릅니다. [LightGCN 논문](https://arxiv.org/abs/2002.02126)

학습에는 BPR 손실을 사용합니다. 학습에서 관측된 상품 하나와 그 사용자의 학습에 없는 상품 하나를 뽑고, 관측된 상품의 점수가 더 높아지도록 벡터를 조정합니다. 관측되지 않은 상품은 부정 샘플로 사용하지만 실제 비선호가 확인된 상품이라는 뜻은 아닙니다. 검증 정답은 그래프와 양성 학습 쌍에서 제외합니다. 부정 샘플은 검증 정답을 참조하지 않고 학습 기록만으로 생성합니다. 손실과 초기 임베딩 정규화 방식은 저자 구현을 참고했습니다. [저자 PyTorch 구현](https://github.com/gusye1234/LightGCN-PyTorch)

이번 구현의 입력은 사용자·상품 ID와 상호작용입니다. 모든 평점은 동일한 상호작용으로 취급합니다. 사용자별 점수를 바탕으로 이미 본 상품을 제외한 상위 20개를 추천합니다. 상품 제목·이미지·리뷰와 Ordering Artifact를 활용하는 실험은 이 모델의 검증 결과를 얻은 뒤 비교할 수 있습니다.

| 항목 | 인기 상품 추천 | LightGCN |
|---|---|---|
| 점수 계산 | 상품을 소비한 사용자 수 | 학습한 사용자·상품 벡터의 내적 |
| 사용자 취향 반영 | 이미 본 상품을 제외 | 구매 연결을 통해 개인별 점수 학습 |
| 학습 방식 | 빈도 집계 | 그래프 전파와 BPR 최적화 |
| 실행 환경 | Python 표준 라이브러리, CPU | NumPy, PyTorch, GPU 권장 |

## GPU 노트북에서 LightGCN 실행

리포 폴더의 PowerShell에서 실행합니다. Python 3.12 환경에서 CPU 검증을 완료했습니다. 아래는 PyTorch 2.10.0의 CUDA 12.6 배포본을 설치하는 명령입니다. GPU용 배포본은 PyTorch 공식 설치 목록을 기준으로 선택했습니다. [PyTorch 설치 명령](https://pytorch.org/get-started/previous-versions/)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r requirements-lightgcn.txt
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__); print('CUDA available:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
```

GPU 확인 결과가 `True`와 `NVIDIA GeForce RTX 4060 Laptop GPU`인지 확인합니다. 기본 실행 장치는 `cuda`이며 CUDA를 사용할 수 없으면 설치 확인 메시지와 함께 종료합니다. 작은 CPU 확인 실행에는 `--device cpu`를 지정할 수 있습니다.

프로젝트 루트에서 아래 경로를 사용합니다. `$validationFile`은 인기 상품 기준선 실행 때 생성한 파일입니다.

```powershell
$datasetDir = ".\datasets"
$experimentDir = ".\experiments"
$validationFile = ".\experiments\popularity\validation.csv"
```

### 1. 5 epoch로 속도 확인

```powershell
.\.venv\Scripts\python.exe lightgcn.py train --data-dir "$datasetDir" --validation-file "$validationFile" --output-dir "$experimentDir\lightgcn_check" --epochs 5 --eval-every 1
```

각 epoch는 분리 후 남은 모든 고유 학습 쌍을 한 번씩 사용하며, 쌍마다 부정 상품 하나를 새로 뽑습니다. 로그의 `train_seconds`, `validation_seconds`와 마지막 GPU 최대 할당 메모리를 확인합니다. 시간 추정에는 첫 epoch를 제외한 평균을 사용합니다.

### 2. 검증 점수로 모델 선택

```powershell
.\.venv\Scripts\python.exe lightgcn.py train --data-dir "$datasetDir" --validation-file "$validationFile" --output-dir "$experimentDir\lightgcn_v1" --epochs 100
```

기본 설정은 임베딩 64차원, 레이어 3개, 학습 배치 4,096개, 학습률 0.001, 정규화 계수 0.0001입니다. 첫 epoch, 이후 5 epoch마다, 마지막 epoch에서 검증하며, 5번 연속 검증에서 최고 점수가 개선되지 않으면 종료합니다. 가장 높은 점수가 여러 번 나오면 먼저 나온 epoch를 선택합니다.

검증 점수는 인기 상품 기준선과 동일한 공식으로 계산합니다. 전체 상품 점수는 사용자 1,024명씩 계산하고 이미 본 상품의 점수를 제외합니다. 학습 메모리가 부족하면 `--batch-size 2048`로, 검증 메모리가 부족하면 `--eval-batch-size 256`으로 조절할 수 있습니다.

검증 파일을 지정하지 않으면 `baseline.py`의 분리 함수를 시드 42, 비율 0.1로 실행합니다. 같은 상호작용 데이터와 기본 설정에서는 기준선과 같은 쌍이 선택됩니다. 제공한 검증 쌍이 원본 학습 데이터에 포함되는지와 사용자별 학습 기록이 남는지도 검사합니다.

출력 폴더에는 `best.pt`, `metrics.json`, `validation.csv`가 생성됩니다. `metrics.json`의 `recall_at_20`은 최고 검증 점수이며, `best_epoch`와 epoch별 손실·시간·검증 점수도 기록됩니다. 학습 중에도 최고 모델과 지표를 저장합니다. 실행을 다시 시작하면 처음부터 학습하므로 새 실험 폴더를 지정합니다.

### 3. 전체 데이터 재학습 후 제출 파일 생성

```powershell
.\.venv\Scripts\python.exe lightgcn.py submit --data-dir "$datasetDir" --checkpoint "$experimentDir\lightgcn_v1\best.pt" --output-dir "$experimentDir\lightgcn_v1_final"
```

검증에서 선택한 설정과 `best_epoch`를 사용해 임베딩을 초기화하고 원본 `train.csv` 전체로 다시 학습합니다. 원본 학습 쌍의 해시를 비교해 모델 선택 시 사용한 데이터와 일치하는지 확인합니다. 재학습 시간은 검증 학습 시간에 추가로 필요합니다.

결과는 `final.pt`, `metrics.json`, `submission.csv`입니다. 제출 파일은 `test.csv`의 사용자 순서를 따르며, 사용자별로 중복 없는 상품 20개와 이미 본 상품 제외 여부를 검사합니다. Kaggle에는 이 단계에서 생성한 `submission.csv`를 업로드합니다. 재학습 지표의 `selection_recall_at_20`은 이전 검증에서 얻은 점수입니다.

`datasets/`와 `experiments/`는 Git에서 제외됩니다. 각 LightGCN 실행에는 빈 출력 폴더 또는 새 폴더를 지정합니다.

### 구현 검증

```powershell
.\.venv\Scripts\python.exe -m unittest -v test_lightgcn
```

작은 합성 데이터로 정규화 그래프와 레이어 평균, BPR 학습, 부정 샘플의 학습 상품 제외, 과제의 Recall@20 분모, 기존 검증 분리 재현, 학습·전체 재학습·제출 흐름을 확인합니다. 실제 데이터의 성능과 RTX 4060의 처리 시간은 GPU 노트북에서 측정합니다.

## Ordering Artifact 관련 대회 공지

아래 내용은 사용자가 공유한 대회 공지입니다.

### 1. Dataset Ordering Artifact 발견

제공된 `train_reviews.jsonl` 파일을 분석한 결과, 파일 내 사용자의 등장 순서가 완전히 무작위가 아니며, 서로 가까운 위치에 등장하는 사용자들이 동일한 아이템을 소비했을 가능성이 상대적으로 높다는 점이 확인되었습니다 (관련해서 리포트 해준 학생분들 고맙습니다). 이는 원본 Amazon Reviews 데이터가 수집될 때 수집 방식에 의해서 포착된 정보가, 전처리 과정에서 유지되면서 나타난 Dataset Ordering Artifact (데이터 저장 순서에 내재된 비의도적 특징)로 볼 수 있습니다.

이러한 특징은 일반적인 사용자·아이템 속성과 달리, 특정 데이터셋의 수집 및 저장 방식에 의존하는 정보입니다. 따라서 다른 도메인이나 데이터셋에서도 동일한 특성이 나타난다는 보장이 없으며, 이를 활용한 추천 모델의 일반화 성능 역시 보장되지 않습니다.

### 2. Ordering Artifact 활용에 관한 안내

원칙적으로 추천 모델링에서는 데이터 파일의 물리적인 저장 순서처럼 데이터셋에 종속적인 비의도적 정보를 활용하는 것은 지양하는 것이 바람직합니다.

다만, 현재 대회가 이미 진행 중이고 해당 데이터가 모든 팀에 제공된 상황을 고려하여, **이번 대회에 한해서는 Ordering Artifact를 추천 모델의 특징으로 활용하는 것을 허용하겠습니다.**

또한 모든 팀에 동일한 정보를 제공하기 위해 해당 사실을 공지하며, Ordering Artifact의 활용 여부는 각 팀이 자율적으로 결정할 수 있습니다.
