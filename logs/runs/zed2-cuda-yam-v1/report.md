# ZED 2 테스트 16장면 106쌍 · GPU 네 방법

복원은 RTX A6000, 624×336, 워밍업 후 단건 호스트 RGB 입력부터 호스트 RGB 출력까지 측정했다. 파일 저장·채점은 제외했다. 야마시타는 GPU 0에서 신규 측정했다. 나머지는 동일 서버 및 동일 입력의 기존 결과를 사용했다. 스테레오 두 방법은 같은 libSGM·수직 보정·OpenCV 워프를 쓴다. PSNR·SSIM은 전체 화면 휘도, 선 보존율은 촬영별 평균이다. YOLO는 깨끗한 영상의 검출과 대조한 합계다.

|방법|중앙값 ms|p95 ms|Y-PSNR dB|Y-SSIM|YOLO 유지/기준|신규|선 보존율|
|---|---:|---:|---:|---:|---:|---:|---:|
|야마시타 (GPU SGM)|8.68|10.25|22.47|0.8088|60/118|17|70.83%|
|컨텍스트 퓨전 (GPU SGM)|9.76|11.01|22.91|0.8183|62/118|16|72.25%|
|DeRaindrop|44.06|45.16|24.82|0.8724|69/118|12|79.84%|
|IDT|337.34|342.51|25.37|0.8958|92/118|4|84.68%|

야마시타 눈 선택 중앙값 0.96 ms. 동일한 정렬 영상을 받은 CPU 규칙과 비교한 106건의 눈 선택 지도 차이 0픽셀, 최종 RGB 차이 0픽셀.

재현 시 원격 프로젝트 루트에서 아래 명령을 사용한다.

```sh
/usr/local/cuda-12.8/bin/nvcc -arch=sm_86 -O3 --fmad=false -shared -Xcompiler=-fPIC zed_yam.cu -o zed_yam.so
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:tools LD_LIBRARY_PATH=$PWD/upstream/libSGM/build86/src:/usr/local/cuda-12.8/lib64 .venv/bin/python zed_yam_bench.py
.venv/bin/python zed_yam_table.py
```
