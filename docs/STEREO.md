# Sunny 비학습 스테레오 복원

입력은 원해상도의 동시 촬영된 좌우 RGB 사진 두 장이다. 출력은 왼쪽 좌표의 RGB 영상이다. 캘리브레이션이나 시야가 다른 카메라에 쓸 때에는 먼저 정렬과 수직 보정을 다시 검증해야 한다. 오른쪽 +1.5px는 Sunny 개발 장면에서 측정한 값이다.

## 실행

Python에 NumPy, OpenCV 및 Pillow가 필요하다. Linux에서는 SPS 실행 파일을 직접 호출한다. Windows에서는 기존 팀 환경인 WSL Ubuntu-22.04에서 같은 파일을 실행한다. 저장소 루트에서 다음과 같이 실행한다.

~~~sh
python tools/stereo_fusion.py --left left.png --right right.png --binary artifacts/upstream/sps-2702e4d4/spsbin --output restored.png
~~~

SPS는 [저자 배포본](https://home.ttic.edu/~dmcallester/SPS/spsstereo.zip)을 사용한다. 압축 파일 SHA-256, 실행 파일 SHA-256 및 빌드 명령은 [팀 빌드 기록](../logs/runs/sunny-sps-author12-v1/provenance.json)에 있다. GCC, libpng 및 png++ 개발 헤더가 설치된 Linux 환경에서 배포본의 CMakeLists.txt로 Release 빌드할 수 있다. 팀 검증 실행은 기록에 고정된 바이너리를 요구한다.

## 복원 규칙

1. 오른쪽 영상을 1.5px 아래로 이동한다. 저자 SPS의 왼쪽 시차로 오른쪽 RGB를 선형 보간한다. 대응점이 영상 밖이거나 시차가 무효면 왼쪽 RGB를 보존한다.
2. 유효 대응점에서 채널별 좌우 차의 중앙값으로 오른쪽 색을 보정한다. 좌우 평균 절대 색차가 작을수록 그 지점을 신뢰한다. 차이가 15/255 이상이면 주변색 표본에서 제외한다.
3. 각 픽셀을 중심으로 47×47 창에서 신뢰 표본의 채널별 색 분포를 만든다. 신뢰 표본이 드물면 분포의 지지 값도 작아진다. 양쪽 입력 색에 해당하는 지지 값을 각각 구하고 오른쪽의 우세 정도를 5×5 창에서 평균한다.
4. 오른쪽의 지지가 충분히 높고 좌우 색차가 큰 픽셀에서만 오른쪽 비율 α를 연속적으로 높인다. 각 채널의 출력은 (1−α) × 왼쪽 + α × 밝기 보정된 오른쪽이다. 학습, 정답 마스크, 공개 시차, 깨끗한 참조 영상은 추론에 필요하지 않다.

주변 분포와 가중치 규칙은 팀 구현이다. 통계적 원리는 [OpenCV 히스토그램 역투영](https://docs.opencv.org/4.8.0/d6/dc7/group__imgproc__hist.html)과 관련된다. 국소 빈도 계산에는 OpenCV의 상자 필터를 사용한다. [OpenCV 소스](https://github.com/opencv/opencv/tree/4.x/modules/imgproc/src)

두 눈의 색이 모두 틀렸거나 주변에 비교할 배경 색이 부족하면 깨끗한 배경을 보장할 수 없다. 자연 차폐 및 카메라 노출 차이도 복사 판단에 영향을 줄 수 있다. 실제 Sunny 장면에 독립적으로 합성한 물방울에서의 측정값은 [12쌍 실험](../logs/runs/sunny-context12-v1/summary.json) 및 팀 로그에 기록한다.
