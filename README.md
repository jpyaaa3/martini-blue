# Martini Blue · 차량 스테레오 카메라의 오염 복원

같은 왼쪽 카메라 영상이 물방울·진흙·먼지·벌레 자국으로 손상됐을 때, 한 장으로 배경을 추정하는 단안 AI와 오른쪽 카메라에서 대응 화소를 가져오는 비학습 스테레오 보정을 비교한다. DrivingStereo Sunny 실촬영 1쌍에서 왼쪽 물방울 복원을 측정했다. [실제 사진과 결과](logs/runs/sunny-real-pair-20261202-water10/figure.png) · [주행 지표](logs/runs/sunny-real-pair-20261202-water10/metrics.json). 이전 640×480 공통 유리 양성 대조도 별도로 기록했다. [실험 그림](logs/runs/yamashita-pair-20261202-ring-v2/comparison.png) · [영역별 측정값](logs/runs/yamashita-pair-20261202-ring-v2/metrics.json)

`Lee` 브랜치에서는 비학습 스테레오 복원을 다룬다. 야마시타 방식과 컨텍스트 퓨전을 무보정·50:50 혼합과 비교하고, 오염 영역의 복원 이득과 정상 영역의 손해를 따로 기록한다.

| 팀원이 찾는 것 | 위치 |
|---|---|
| 좌우 실사진 한 쌍 복원 실행 | [스테레오 실행 및 검증](docs/STEREO.md) |
| 최근 결정, 진행 상태, 다음 실행 | [팀 작업 로그](docs/TEAM_LOG.md) |
| Sunny 물방울 채점·승패 기준 | [팀 공통 평가 기준 v2.1](docs/EVALUATION_V2.md) |
| 입력·비교군·분할·초기 실험 설계 | [실험 계획 v1](docs/EXPERIMENT.md) |
| 실행 기록과 인수인계 규칙 | [AGENTS.md](AGENTS.md) |
| 원본 다운로드·보정·시차 단위 | [데이터 안내](data/DrivingStereo/README.md) |
| 500프레임의 분할과 파일 해시 | [고정 매니페스트](manifests/sunny-v1.csv) |
| 기존 논문 조사와 인용 목록 | [문헌 조사 PDF](literature/Martini_Blue_Literature_Review.pdf) · [BibTeX](literature/Martini_Blue_Selected_References.bib) |

저장소 루트에서 Python 3.9 이상으로 실행한다. 공식 데이터 다운로드는 약 2.11 GB이며, 이미 설치된 데이터는 같은 명령이 검증한다.

```sh
python tools/prepare_sunny.py fetch
python tools/prepare_sunny.py verify
```

과거 Genesis 데모는 [dpr_live](dpr_live/README.md)에 보관한다. 문헌 조사 PDF 작성 당시 후보였던 KITTI는 현재 주 실험용 데이터인 DrivingStereo Sunny로 교체했다.
