# DrivingStereo Sunny

본 실험은 같은 차량에서 동시에 찍은 좌우 원해상도 PNG를 쓴다. `Sunny/`는 각 팀원의 로컬 데이터 디렉터리다. 공식 Sunny 폴더의 이름에 `full-size`가 붙은 세 ZIP과 아래 주행 보정 파일을 사용한다. [공식 배포 및 시차 형식](https://drivingstereo-dataset.github.io/) · [Sunny 다운로드](https://drive.google.com/drive/folders/1Fugpyu29fZABySlnF9g9s9BjiQ2MXu0O) · [해당 주행의 보정 파일](https://drive.google.com/file/d/1sbQmThsrCSQZAKBPbgz6Tq5RWJudqcsu/view)

저장소 루트에서 `python tools/prepare_sunny.py fetch`로 설치하거나 `python tools/prepare_sunny.py verify`로 오프라인 검증한다. 각 PNG의 SHA-256은 [프레임 매니페스트](../../manifests/sunny-v1.csv)와 대조하고, 보정 파일도 별도로 검사한다.

| 공식 파일 | 압축 해제 후 저장 위치 | 파일 SHA-256 |
|---|---|---|
| left-image-full-size.zip | `Sunny/left/*.png` | `d617d323b2a6e7332bc87511581e5c8e21fe4fd1c3893ccdabbcb9eff99dff14` |
| right-image-full-size.zip | `Sunny/right/*.png` | `6e3ea737d6ed44e7253997208e023c469cbdfd16a115a270fce8178e9a1ece0d` |
| disparity-map-full-size.zip | `Sunny/disparity/*.png` | `b097b634f4c24b8a893ab6776a2c7b313a8c9a027cba2d6e39a4b261d7ed0046` |
| 2018-10-19-09-30-39.txt | `Sunny/calibration/2018-10-19-09-30-39.txt` | `e1d1a24055a8d317e07aac274377691023bde59d0c865693b3bbb25e3d2fb73d` |

수동 설치 시 ZIP 안 하위 폴더에서 PNG만 지정 폴더에 꺼내고 배포 파일명은 보존한다. 좌우·시차의 파일명 집합이 같아야 한다.

2026-12-02 검사에서 동일 시각 좌우 RGB 500쌍 및 16비트 단일 채널 시차 500장을 전부 디코딩했다. 모두 1758×800이고 `S_rect_101` 및 `S_rect_103`과 일치한다. 설치된 파일은 총 1,501개, 2,112,206,124바이트다. 원해상도 시차는 저장값을 128로 나눈 픽셀 단위이며 0은 무효다. 703,200,000픽셀 중 31,758,824개(4.5163%)에 유효값이 있다.

촬영 주행은 `2018-10-19-09-30-39` 하나다. 정렬 영상의 투영행렬은 `P_rect_101`(왼쪽), `P_rect_103`(오른쪽)이다. 초점거리는 2002.991px이며, 두 투영행렬 첫 행의 마지막 열 차이에서 얻는 `fB`는 1091.469px·m이다. 배포된 RGB를 오염 합성의 깨끗한 기준 영상으로 사용한다.
