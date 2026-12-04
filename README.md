# 물방울 8조건 + DeRaindrop 실행 코드

압축을 풀면 이 README와 두 코드 폴더가 나온다. `martini-blue`는 팀 GitHub 저장소 이름이고, 이 묶음의 기능 이름은 아니다.

## 들어 있는 것

- `waterdrop_conditions/`: 공통 물방울 생성 코드 1개 + 설정 JSON 8개
- `deraindrop/`: 공식 사전학습 모델을 현재 PyTorch 환경에 맞춘 사진 복원 코드
- `requirements.txt`: 필요한 라이브러리 목록
- 각 폴더의 provenance JSON: 원본 출처·고정 커밋·변경 내용

사진, 학습 가중치, 이전 실험 결과, Git 저장소 이력은 포함하지 않는다.

## 1. 설치

Python 3.10 이상이 필요하다. Python 3.12 / CPU에서 검증했다.
터미널을 이 README가 있는 폴더에서 열고 실행한다. 별도 가상환경 사용을 권장한다.

```sh
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

## 2. 사진 한 장에서 물방울 8조건 생성

원본 사진을 이 폴더에 `photo.png`라는 이름으로 넣는다. 다른 이름이면 명령의 경로를 바꾼다.

```sh
python waterdrop_conditions/generate.py --input "photo.png" --output "output/water8" --all
```

| 설정 번호 | 면적 | 크기·개수 | 선명도 |
|---|---|---|---|
| 01 | 5% | 작고 많은 물방울 | 선명 |
| 02 | 5% | 작고 많은 물방울 | 흐림 |
| 03 | 5% | 크고 적은 물방울 | 선명 |
| 04 | 5% | 크고 적은 물방울 | 흐림 |
| 05 | 15% | 작고 많은 물방울 | 선명 |
| 06 | 15% | 작고 많은 물방울 | 흐림 |
| 07 | 15% | 크고 적은 물방울 | 선명 |
| 08 | 15% | 크고 적은 물방울 | 흐림 |

`output/water8/photo/조건이름/`에 `contaminated.png`, `mask.png`, `changed_mask.png`, `alpha.png`, `metadata.json`이 저장된다.
오염 면적·물방울 개수·위치·시드·해시가 기록된다. 입력의 각 변은 256픽셀 이상이어야 한다.

단일 조건 실행:

```sh
python waterdrop_conditions/generate.py --input "photo.png" --output "output/condition07" --config waterdrop_conditions/configs/c07_15pct_large_few_sharp.json
```

사진 폴더도 `--input`으로 지정할 수 있다. 하위 폴더는 처리하지 않는다.
스테레오용 좌우 원본에는 같은 파일명을 쓰고 각각 `--side L`, `--side R`을 지정하면 독립적인 오염 위치가 생성된다.
`--replicate 1`처럼 반복 번호를 바꾸면 새로운 배치가 생긴다. 선명/흐림 쌍은 위치·크기·마스크가 같다.

## 3. 오염 사진을 DeRaindrop으로 복원

```sh
python -m deraindrop.predict --input "dirty.png" --output "output/restored" --device cpu
```

첫 실행 때 공식 가중치 약 25MB를 인터넷에서 자동 다운로드하고 SHA-256을 검증한다.
가중치는 `artifacts/weights/deraindrop-gen.pkl`에 보관하며 다음 실행부터 재사용한다.
오프라인용 가중치를 미리 받을 때는 `python -m deraindrop.download_weights`를 실행한다.
결과는 복원 PNG와 해시·시간·상태를 기록한 `run.json`이다.

위에서 만든 01번 오염 사진을 바로 복원하려면:

```sh
python -m deraindrop.predict --input "output/water8/photo/c01_05pct_small_many_sharp/contaminated.png" --output "output/restored01" --device cpu
```

**물방울 결과 폴더에는 마스크도 있으므로 해당 폴더 전체 대신 `contaminated.png`만 입력한다.**
복원할 일반 사진만 모아 놓은 폴더는 `--input`으로 지정해 일괄 처리할 수 있다.
기존 출력 폴더는 덮어쓰지 않으므로 새 경로를 지정한다.

## 실험에서 주의할 정의

- 원본을 좌상단 4의 배수로 자른다. 1758×800은 1756×800이 된다. 평가용 깨끗한 원본도 같은 범위로 맞춘다.
- 면적은 물방울 타원 내부의 기하 마스크 비율이며 목표 오차는 0.05%p 이내다. 마스크 밖의 원본 픽셀은 유지한다.
- 1758×800 기준 작은 물방울 반지름은 9~16px, 큰 물방울은 28~44px다. 해상도에 비례하며, 마지막 물방울은 면적 맞춤 때문에 더 작을 수 있다.
- 흐림 조건은 내부의 굴절·테두리·반짝임을 흐리게 하고 경계도 부드럽게 만든다. 내부 블러와 경계 변화가 함께 포함된 조건이다.
- 선명/흐림의 기하 마스크는 같아도 실제 바뀐 픽셀 비율과 정보 손실은 다를 수 있다. `changed_mask.png`와 `alpha.png`도 제공한다.
- 면적/크기 조건 사이의 물방울 배치는 서로 다르다. 여러 장면·반복 시드로 평가해야 한다.
- 실제 렌즈 물방울을 완벽히 재현하는 물리 시뮬레이션이 아니다.
- 새 렌더러 `waterdrop_conditions_v2`는 이전 팀 렌더러와 시드·마스크 정의 등이 다르다. 이전 점수와 섞지 말고 같은 새 사진으로 AI·스테레오를 다시 평가한다.
- 이 묶음은 사진 합성과 복원 실행용이다. 새 8조건의 YOLO·스테레오 성능 평가는 아직 수행하지 않았다.

## 출처

DeRaindrop 신경망과 학습 가중치는 저자 제공본이다. 새 모델을 설계하거나 추가 학습한 것이 아니다.
공식 BGR/255 입력·4배수 크롭을 유지하고, CPU 호환 및 PNG 저장·자동 가중치 다운로드를 추가했다.
공식 저장소: https://github.com/rui1996/DeRaindrop
고정 커밋: a52440ded1c30c7755a338ffeb6945bdac2297e4
가중치 SHA-256: d3a33a82b6bad049d414833213abaf5ee45c9db168ed7bb9d105615dcf30587d

물방울 렌더러는 팀 저장소 `jpyaaa3/martini-blue`의 `tools/road_drops.py`를 바탕으로 확장했다.
출처 상세는 `waterdrop_conditions/PROVENANCE.json`과 `deraindrop/provenance.json`에 있다.
별도의 오픈소스 라이선스를 임의로 추가하지 않았다.
