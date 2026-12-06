"""Join the four benchmarks by scene and capture, then generate the team table."""
import json
from pathlib import Path
import numpy as np

runs=Path('logs/runs')
dest=runs/'zed2-cuda-yam-v1'
old=runs/'zed2-four-v1'
def load(p):
    return json.loads(p.read_text())
def index(rows):
    d={(r['scene'],r['case']):r for r in rows}
    assert len(d)==len(rows)==106
    return d
yam=index(load(dest/'records.json'))
fusion=index(load(runs/'zed2-cuda-fusion-v1/records.json'))
scores=index(load(runs/'zed2-libsgm-v1/paired.json'))
cost={m:index(load(old/f'cost-{m}.json')['records']) for m in ('gan','idt')}
assert all(set(d)==set(yam) for d in [fusion,scores,*cost.values()])
assert all(r['max_diff']==0 for r in fusion.values())
assert len({s for s,k in yam})==16
methods={'야마시타 (GPU SGM)':[], '컨텍스트 퓨전 (GPU SGM)':[], 'DeRaindrop':[], 'IDT':[]}
for (s,k),r in yam.items():
    pair=s,k
    prior=load(old/'scores'/f'{s}_{k}.json')['scores']
    for label,m in zip(methods,['yam','fusion','gan','idt']):
        if m=='yam':
            metric,time=r,r['total_ms']
        elif m=='fusion':
            metric,time=scores[pair]['gpu'],fusion[pair]['total_ms']
        else:
            metric,time=prior[m],cost[m][pair]['seconds']*1000
        methods[label].append(dict(metric,ms=time))
report=['# ZED 2 테스트 16장면 106쌍 · GPU 네 방법',
'',
'복원은 RTX A6000, 624×336, 워밍업 후 단건 호스트 RGB 입력부터 호스트 RGB 출력까지 측정했다. 파일 저장·채점은 제외했다. 야마시타는 GPU 0에서 신규 측정했다. 나머지는 동일 서버 및 동일 입력의 기존 결과를 사용했다. 스테레오 두 방법은 같은 libSGM·수직 보정·OpenCV 워프를 쓴다. PSNR·SSIM은 전체 화면 휘도, 선 보존율은 촬영별 평균이다. YOLO는 깨끗한 영상의 검출과 대조한 합계다.',
'','|방법|중앙값 ms|p95 ms|Y-PSNR dB|Y-SSIM|YOLO 유지/기준|신규|선 보존율|','|---|---:|---:|---:|---:|---:|---:|---:|']
for m,rr in methods.items():
    t=[v['ms'] for v in rr]
    avg=lambda key:np.mean([v[key] for v in rr])
    total=lambda key:sum(v[key] for v in rr)
    lines=np.mean([v['line_kept']/v['line_ref'] for v in rr])*100
    report.append(f"|{m}|{np.median(t):.2f}|{np.percentile(t,95):.2f}|{avg('psnr'):.2f}|{avg('ssim'):.4f}|{total('kept')}/{total('ref')}|{total('new')}|{lines:.2f}%|")
head=np.median([v['head_ms'] for v in yam.values()])
eye=sum(v['eye_diff'] for v in yam.values())
rgb=sum(v['rgb_pixels'] for v in yam.values())
report+=['',f'야마시타 눈 선택 중앙값 {head:.2f} ms. 동일한 정렬 영상을 받은 CPU 규칙과 비교한 106건의 눈 선택 지도 차이 {eye}픽셀, 최종 RGB 차이 {rgb}픽셀.','',
'재현 시 원격 프로젝트 루트에서 아래 명령을 사용한다.','',
'```sh','/usr/local/cuda-12.8/bin/nvcc -arch=sm_86 -O3 --fmad=false -shared -Xcompiler=-fPIC zed_yam.cu -o zed_yam.so',
'CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:tools LD_LIBRARY_PATH=$PWD/upstream/libSGM/build86/src:/usr/local/cuda-12.8/lib64 .venv/bin/python zed_yam_bench.py','.venv/bin/python zed_yam_table.py','```']
(dest/'report.md').write_text('\n'.join(report)+'\n')
print('\n'.join(report[4:12]))
