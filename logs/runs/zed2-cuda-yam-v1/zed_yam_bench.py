"""Benchmark the unchanged GPU SGM / OpenCV warp with CUDA Yamashita eye selection."""
import ctypes as ct
import json
import os
from time import perf_counter
import cv2
import numpy as np
from PIL import Image
from sunny_binocular import select_donor
from sunny_final_eval import SURFACE
from zed_four import ROOT, OUT, read, cases
import stereo_fusion as stereo

os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
cv2.setNumThreads(1)
cfg = json.loads((OUT/'frozen.json').read_text())
assert [SURFACE[k] for k in ('P','Q','R','difference','min_area')] == [800,50,200,20,12]
shift = np.float32([[1,0,0],[0,1,cfg['right_down_px']]])
w,h=cfg['width'],cfg['height']
sgm=ct.CDLL(str(ROOT/'zed_gpu_sgm.so'))
gpu=ct.CDLL(str(ROOT/'zed_yam.so'))
ptr=ct.c_void_p
for create in (sgm.create_matcher,gpu.yam_create):
    create.argtypes=[ct.c_int,ct.c_int]
    create.restype=ptr
sgm.disparity.argtypes=[ptr]*4
gpu.yam_run.argtypes=[ptr]*5
gpu.yam_run.restype=None
ctx=sgm.create_matcher(w,h)
fc=gpu.yam_create(w,h)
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
    gpu.yam_run(fc,a.ctypes.data,aligned.ctypes.data,valid.ctypes.data,out.ctypes.data)
    end=perf_counter()
    return out,(end-mid)*1000,(end-start)*1000,aligned,valid

rows=cases('test')
assert len(rows)==106
dest=ROOT/'logs/runs/zed2-cuda-yam-v1'
dest.mkdir(parents=True,exist_ok=True)
gpu.yam_eye.argtypes=[ptr,ptr]
restore(read(rows[0][2]),read(rows[0][3]))
records=[]
for s,k,lp,rp,_ in rows:
    left=read(lp)
    img,head,total,aligned,valid=restore(left,read(rp))
    eye=np.empty(valid.shape,np.uint8)
    gpu.yam_eye(fc,eye.ctypes.data)
    ref,ref_eye=select_donor(left,aligned,valid,valid,SURFACE)
    diff=np.abs(img.astype(np.int16)-ref)
    path=ROOT/'artifacts/runs/zed2-cuda-yam-v1'/s/k
    path.mkdir(parents=True,exist_ok=True)
    Image.fromarray(img).save(path/'yam.png',compress_level=1)
    records.append(dict(scene=s,case=k,head_ms=head,total_ms=total,eye_diff=int((eye!=ref_eye).sum()),
                        rgb_pixels=int(diff.any(2).sum()),max_diff=int(diff.max())))
sgm.release_matcher.argtypes=[ptr]
gpu.yam_free.argtypes=[ptr]
gpu.yam_free(fc)
sgm.release_matcher(ctx)
(dest/'times.json').write_text(json.dumps(records,indent=2))
print('timing',np.percentile([r['total_ms'] for r in records],[50,95]),'eye diff',sum(r['eye_diff'] for r in records),flush=True)
import sunny_five_eval as ev
from score_yolo_lines import objects,match,lines
ev.setup()
last=None
for (s,k,lp,rp,gp),row in zip(rows,records):
    if last!=s:
        clean=read(gp)
        ref=objects(clean,ev.model,ev.demo)
        _,cm,_=lines(clean)
        gt=np.ascontiguousarray(clean[:,:,::-1])
        last=s
    rgb=read(ROOT/'artifacts/runs/zed2-cuda-yam-v1'/s/k/'yam.png')
    boxes=objects(rgb,ev.model,ev.demo)
    matched=match(ref,boxes)
    _,_,wn=lines(rgb)
    n=int(cm.any(0).sum())
    lost=int((cm & (1-wn)).any(0).sum())
    bgr=np.ascontiguousarray(rgb[:,:,::-1])
    row.update(ref=len(ref),kept=len(matched),new=len(boxes)-len(matched),line_ref=n,line_kept=n-lost,
               psnr=float(ev.metrics.calc_psnr(bgr,gt)),ssim=float(ev.metrics.calc_ssim(bgr,gt)))
(dest/'records.json').write_text(json.dumps(records,indent=2))
print('complete',len(records),flush=True)
