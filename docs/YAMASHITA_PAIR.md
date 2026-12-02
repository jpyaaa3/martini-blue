# 공통 유리 위 오염 · 640×480 양성 대조

왼쪽의 갈색 얼룩 뒤에 금색 별무늬를 놓고, 오른쪽 관측에서 그 별의 색을 회수하는지 확인한다. 두 카메라는 평행하고 배경과 유리는 각각 한 평면이다. 복원 함수에는 오염된 좌우 RGB와 보정에서 계산한 유리 시차만 전달한다. 깨끗한 이미지와 마스크는 채점·그림에만 사용한다. 시드와 검사점은 [설정 파일](../configs/yamashita_pair_v1.json)에 고정했다.

## 실행

Python 3.10 이상과 NumPy, Pillow가 필요하다. 기록된 환경은 Python 3.12, NumPy 2.3.5, Pillow 13.0.0이다. 저장소 루트에서 실행한다. 다시 실행할 때는 아래 두 위치의 실행 ID를 함께 바꾼다.

```sh
python tools/log_run.py --id yamashita-pair-local --manifest none --config configs/yamashita_pair_v1.json -- python tools/run_yamashita_pair.py --config configs/yamashita_pair_v1.json --output artifacts/runs/yamashita-pair-local
```

원본 좌우 영상, 복원 영상, 정답, 검출 마스크, 시차 및 실제로 복사한 오른쪽 x좌표는 실행의 `artifacts/runs/<id>/`에 저장된다. `metrics.json`에는 오류, 검사점 좌표, 파일 해시를 기록한다. 오른쪽에서도 가린 경우를 포함해 실제 왼쪽 오염 전부를 따로 채점한다. 그림의 확대창은 좌측 검사점과 알고리즘이 선택한 우측 좌표를 각각 중심으로 한다.

## 원법과 이번 구현

- 2006년 Tanaka·Yamashita 등 논문의 식 (11), (12), (13) 및 §5에 따라 11×11 밝기 패치의 양방향 NCC, 왕복 신뢰도, 유리 시차 분류, 배경 시차 보간, 반대편 영상의 색 복사 순서로 처리한다. 시차는 두 영상 모두 양의 `xL−xR`로 표현한다. 좌측 출력에서 오른쪽을 조회할 때 `xR=xL−d`를 쓴다. [저자 논문](https://www.robot.t.u-tokyo.ac.jp/~yamashita/paper/A/A019Final.pdf)
- 배경 시차 보간은 Bertalmío 등의 등광도선 전달과 곡률 확산을 수치 구현했다. 스캔라인 초기화, 경계 고정, 시간 간격과 반복 종료 조건은 팀 구현의 선택이다. 평면 배경에서는 주변 시차만으로도 내부가 채워질 수 있으므로 이 한 쌍으로 PDE 보간 자체의 기여는 판별할 수 없다. [Image Inpainting](https://doi.org/10.1145/344779.344972)
- 이 장면은 질감 있는 불투명 오염을 얹은 합성 검증이다. 조명·노출 차이 없이 촬영한 평행 가상 카메라와 정수 배경 시차를 사용한다. 실제 물방울 굴절, 다양한 깊이의 주행 장면 및 Sunny 실험은 별도 조건이다.
