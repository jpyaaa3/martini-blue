# Sunny 비학습 스테레오 복원

입력은 원해상도의 동시 촬영된 좌우 RGB 사진 두 장이다. 출력은 왼쪽 좌표의 RGB 영상이다. 캘리브레이션이나 시야가 다른 카메라에 쓸 때에는 먼저 정렬과 수직 보정을 다시 검증해야 한다. 오른쪽 +1.5px는 Sunny 개발 장면에서 측정한 값이다.

## 실행

Python에 NumPy, OpenCV 및 Pillow가 필요하다. Linux에서는 SPS 실행 파일을 직접 호출한다. Windows에서는 기존 팀 환경인 WSL Ubuntu-22.04에서 같은 파일을 실행한다. 저장소 루트에서 다음과 같이 실행한다.

~~~sh
python tools/stereo_fusion.py --left left.png --right right.png --binary artifacts/upstream/sps-2702e4d4/spsbin --output restored.png
~~~

오른쪽 복사 비율을 16비트 PNG로 얻으려면 같은 명령에 `--alpha alpha.png`를 추가한다. 0은 원래 왼쪽 유지, 65535는 오른쪽만 사용한 픽셀이다. `--aligned aligned.png`도 함께 지정할 수 있다. 검증 환경은 Python 3.12.16, NumPy 2.2.6, OpenCV 4.12.0, Pillow 13.0.0이다.

SPS는 [저자 배포본](https://home.ttic.edu/~dmcallester/SPS/spsstereo.zip)을 사용한다. 압축 파일 SHA-256, 실행 파일 SHA-256 및 빌드 명령은 [팀 빌드 기록](../logs/runs/sunny-sps-author12-v1/provenance.json)에 있다. GCC, libpng 및 png++ 개발 헤더가 설치된 Linux 환경에서 배포본의 CMakeLists.txt로 Release 빌드할 수 있다. 팀 검증 실행은 기록에 고정된 바이너리를 요구한다.

## 복원 규칙

1. 오른쪽 영상을 1.5px 아래로 이동한다. 저자 SPS의 왼쪽 시차로 오른쪽 RGB를 선형 보간한다. 대응점이 영상 밖이거나 시차가 무효면 왼쪽 RGB를 보존한다.
2. 유효 대응점에서 채널별 좌우 차의 중앙값으로 오른쪽 색을 보정한다. 좌우 평균 절대 색차가 작을수록 그 지점을 신뢰한다. 차이가 15/255 이상이면 주변색 표본에서 제외한다.
3. 각 픽셀을 중심으로 47×47 창에서 신뢰 표본의 채널별 색 분포를 만든다. 신뢰 표본이 드물면 분포의 지지 값도 작아진다. 양쪽 입력 색에 해당하는 지지 값을 각각 구하고 오른쪽의 우세 정도를 5×5 창에서 평균한다.
4. 오른쪽의 지지가 충분히 높고 좌우 색차가 큰 픽셀에서만 오른쪽 비율 α를 연속적으로 높인다. 각 채널의 출력은 (1−α) × 왼쪽 + α × 밝기 보정된 오른쪽이다. 학습, 정답 마스크, 공개 시차, 깨끗한 참조 영상은 추론에 필요하지 않다.

주변 분포와 가중치 규칙은 팀 구현이다. 통계적 원리는 [OpenCV 히스토그램 역투영](https://docs.opencv.org/4.8.0/d6/dc7/group__imgproc__hist.html)과 관련된다. 국소 빈도 계산에는 OpenCV의 상자 필터를 사용한다. [OpenCV 소스](https://github.com/opencv/opencv/tree/4.x/modules/imgproc/src)

주변에 비교할 배경색이 부족하거나 두 눈에 모두 오염이 있으면 복원이 어려워진다. 자연 차폐 및 좌우 노출 차이도 복사 판단에 영향을 준다.

## 검증된 성능

동일 주행의 별도 평가 구간 402쌍에서 좌우에 독립 물방울 10%를 합성했다. 왼쪽 오염 내부 MAE는 0.09158에서 0.07515로, 전체 MAE는 0.00914에서 0.00836으로 줄었다. 전체 MAE가 개선된 장면은 360/402쌍이다. 원래 깨끗한 영역의 MAE는 0.00095였다. 기존 야마시타 양안 규칙은 같은 시차로 내부 MAE 0.07024, 외부 MAE 0.00610을 기록했다. [평가 분할 요약](../logs/runs/sunny-context-water-test402-v4/summary.json) · [프레임별 결과](../logs/runs/sunny-context-water-test402-v4/verified-scores.csv) · [정렬 및 복원 그림](../logs/runs/sunny-context-water-test402-v4/report)

개발 12쌍의 물·진흙·먼지막·벌레 자국 근사, 두 면적, 오른쪽 두 조건을 조합한 192개 오염 조건 중 188개에서 전체 MAE가 개선됐다. 같은 12쌍의 무오염 대조 평균 MAE는 0.00048이다. [조건별 점수](../logs/runs/sunny-material-pilot12-v3/summary.csv) · [재질별 그림](../logs/runs/sunny-material-pilot12-v3/report)

## 팀 재현

검증된 저자 소스 압축 파일은 SHA-256이 2702e4d47f8a2358d7934f546d07897d7aedb7bc75c69db982dcc4f01b87ef11이다. 아래는 Linux 또는 WSL 셸에서 저장소 루트 기준으로 실행하는 빌드 예다. g++, unzip, curl, png++ 헤더 및 libpng16을 사용한다.

~~~sh
mkdir -p artifacts/upstream/sps-2702e4d4
cd artifacts/upstream/sps-2702e4d4
curl -fL https://home.ttic.edu/~dmcallester/SPS/spsstereo.zip -o spsstereo.zip
echo '2702e4d47f8a2358d7934f546d07897d7aedb7bc75c69db982dcc4f01b87ef11  spsstereo.zip' | sha256sum -c -
unzip -n spsstereo.zip
g++ -O3 -msse4.2 spsstereo/*.cpp -l:libpng16.so.16 -o spsbin
~~~

다른 컴파일러가 만든 바이너리는 해시가 달라질 수 있다. 팀 기록의 정확한 바이너리 재현에는 빌드 기록의 헤더 및 컴파일러 버전을 사용한다. 일반 사진 처리 명령은 사진과 바이너리만 받는다. 아래 평가 명령에는 매니페스트로 검증되는 Sunny 원본과 정답 파일이 필요하다.

~~~sh
python tools/validate_context.py --split dev75 --binary artifacts/upstream/sps-2702e4d4/spsbin --config configs/sunny_fusion_v1.json --out artifacts/runs/my-context-dev75 --workers 1
python tools/validate_material_grid.py --split pilot --binary artifacts/upstream/sps-2702e4d4/spsbin --config configs/sunny_fusion_v1.json --out artifacts/runs/my-material-pilot --workers 1
~~~

같은 실행을 재개할 때는 동일한 입력·설정과 기존 출력 폴더를 사용한다. 조건 또는 코드를 변경하면 새 출력 폴더를 지정한다. 재질 격자는 각 장면에 4가지 재질 × 2가지 면적 × 오른쪽 깨끗함/독립 오염의 16개 조건과 무오염 대조를 적용한다. 벌레는 신체 이미지를 합성하는 대신 충돌 자국의 중심·번짐·주변 튐을 근사한다. 측정 결과의 적용 범위는 해당 합성 조건이다.
## 한 장면의 마스크와 보고 그림 재생성

아래 명령은 지정한 프레임의 오염 좌우 입력, 정렬된 오른쪽, 복원된 왼쪽, 픽셀별 α, 2열 3행 그림을 저장한다. reference 폴더에는 깨끗한 좌우 영상과 각 눈의 평가용 mask, float32 strength, displacement_px가 들어 있다. 파일럿의 물방울 10%와 네 재질의 5%, 15% 조건을 지원한다.

~~~sh
python tools/render_stereo_condition.py --frame 2018-10-19-09-30-39_2018-10-19-09-31-02-413 --material mud --coverage 15 --right dirty --binary artifacts/upstream/sps-2702e4d4/spsbin --out artifacts/runs/mud-example
~~~
Windows에서 이 복원기를 통해 Ubuntu-22.04를 호출하면 모든 평가 프로세스가 같은 flock 잠금을 사용한다. 이 환경의 WSL 메모리는 7,787 MiB이며 SPS를 동시에 실행했을 때 커널 메모리 할당 실패와 OOM 종료가 관측됐다. 대량 검증에는 작업자 한 개를 사용한다.
