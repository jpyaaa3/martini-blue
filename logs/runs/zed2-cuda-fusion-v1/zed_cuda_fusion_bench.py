"""Benchmark the unchanged GPU SGM / OpenCV warp with CUDA context fusion."""
import ctypes as ct
import json
import os
from time import perf_counter
import cv2
import numpy as np
from zed_four import ROOT, OUT, read, cases
import stereo_fusion as stereo

os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
cv2.setNumThreads(1)
cfg = json.loads((OUT/'frozen.json').read_text())
params = dict(agreement_width=15, bin_step=16, color_bandwidth=24, radius=23,
              confidence_radius=2, support_min=.025, support_ramp=.18,
              disagreement_min=9, disagreement_ramp=22)
assert all(stereo.DEFAULTS[k] == v for k,v in params.items())
shift = np.float32([[1,0,0],[0,1,cfg['right_down_px']]])
w,h=cfg['width'],cfg['height']
sgm=ct.CDLL(str(ROOT/'zed_gpu_sgm.so'))
gpu=ct.CDLL(str(ROOT/'zed_context.so'))
ptr=ct.c_void_p
for create in (sgm.create_matcher,gpu.fusion_create):
    create.argtypes=[ct.c_int,ct.c_int]
    create.restype=ptr
sgm.disparity.argtypes=[ptr]*4
gpu.fusion_run.argtypes=[ptr]*5
gpu.fusion_run.restype=None
ctx=sgm.create_matcher(w,h)
fc=gpu.fusion_create(w,h)
y,x=np.indices((h,w),dtype=np.float32)
def restore(a,b):
    start=perf_counter()
    shifted=cv2.warpAffine(b,shift,(w,h),borderMode=cv2.BORDER_REFLECT_101)
    left,right=[cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in (a,shifted)]
    raw=np.empty((h,w),np.int16)
    assert sgm.disparity(ctx,left.ctypes.data,right.ctypes.data,raw.ctypes.data)==0
    d=raw.astype(np.float32)/16
    valid=(raw>0)&(x>=d)
    aligned=cv2.remap(shifted,np.where(valid,x-d,-1),y,cv2.INTER_LINEAR)
    mid=perf_counter()
    out=np.empty_like(a)
    gpu.fusion_run(fc,a.ctypes.data,aligned.ctypes.data,valid.ctypes.data,out.ctypes.data)
    end=perf_counter()
    return out,(end-mid)*1000,(end-start)*1000

rows=cases('test')
assert len(rows)==106
dest=ROOT/'logs/runs/zed2-cuda-fusion-v1'
dest.mkdir(parents=True,exist_ok=True)
gan=json.loads((OUT/'cost-gan.json').read_text())['records']
gan_ms={(q['scene'],q['case']):q['seconds']*1000 for q in gan}
restore(read(rows[0][2]),read(rows[0][3]))
records=[]
for s,k,lp,rp,_ in rows:
    out,head,total=restore(read(lp),read(rp))
    ref=read(ROOT/'artifacts/runs/zed2-libsgm-v1'/s/k/'fusion.png')
    diff=np.abs(ref.astype(np.int16)-out)
    records.append(dict(scene=s,case=k,head_ms=head,total_ms=total,gan_ms=gan_ms[s,k],
                        different_pixels=int(diff.any(2).sum()),max_diff=int(diff.max()),
                        abs_sum=int(diff.sum()),different_channels=int(np.count_nonzero(diff))))
sgm.release_matcher.argtypes=[ptr]
gpu.fusion_free.argtypes=[ptr]
gpu.fusion_free(fc)
sgm.release_matcher(ctx)
(dest/'records.json').write_text(json.dumps(records,indent=2))
for key in ('head_ms','total_ms','gan_ms'):
    print(key,np.percentile([r[key] for r in records],[50,95,100]))
print('faster',sum(r['total_ms']<r['gan_ms'] for r in records),'under44',sum(r['total_ms']<44 for r in records))
print('exact frames',sum(r['max_diff']==0 for r in records),'max',max(r['max_diff'] for r in records),'pixels',sum(r['different_pixels'] for r in records),'abs_sum',sum(r['abs_sum'] for r in records))
