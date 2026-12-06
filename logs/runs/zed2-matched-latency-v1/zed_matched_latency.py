"""Matched batch-one latency. Run in the remote ZED experiment root."""
import ctypes as ct
import json
import os
import subprocess
from time import perf_counter_ns
import cv2
import numpy as np
import torch
from zed_four import ART, OUT, ROOT, cases, read
from deraindrop.predict import load_model, restore_rgb
from sunny_five_ai import load_idt

device = subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
assert os.environ['CUDA_VISIBLE_DEVICES']==device
assert torch.cuda.device_count()==1 and 'A6000' in torch.cuda.get_device_name(0)
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
torch.set_num_threads(1)
cv2.setNumThreads(1)
cfg=json.loads((OUT/'frozen.json').read_text())
w,h=cfg['width'],cfg['height']
shift=np.float32([[1,0,0],[0,1,cfg['right_down_px']]])
y,x=np.indices((h,w),dtype=np.float32)

def init(lib,create_name,run_name,args):
    library=ct.CDLL(str(ROOT/lib))
    create=getattr(library,create_name)
    create.restype=ct.c_void_p
    create.argtypes=[ct.c_int,ct.c_int]
    run=getattr(library,run_name)
    run.argtypes=[ct.c_void_p]*args
    run.restype=ct.c_int if run_name=='disparity' else None
    return create(w,h),run

matcher,disparity=init('zed_gpu_sgm.so','create_matcher','disparity',4)
heads={'yam':init('zed_yam.so','yam_create','yam_run',5),
       'fusion':init('zed_context.so','fusion_create','fusion_run',5)}
gan=load_model(ROOT/'author/weights/gen.pkl',device='cuda')
idt=load_idt()

def restore(method,a,b):
    if method=='gan':
        padded=np.pad(a,((0,(-h)%4),(0,(-w)%4),(0,0)),mode='reflect')
        return restore_rgb(gan,padded)[:h,:w]
    if method=='idt':
        tensor=torch.from_numpy(a).permute(2,0,1)[None].cuda().float()/255
        rgb=idt(tensor)[0].permute(1,2,0).clamp(0,1).cpu().numpy()
        return np.rint(rgb*255).astype(np.uint8)
    shifted=cv2.warpAffine(b,shift,(w,h),borderMode=cv2.BORDER_REFLECT_101)
    left,right=[cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in (a,shifted)]
    raw=np.empty((h,w),np.int16)
    if disparity(matcher,left.ctypes.data,right.ctypes.data,raw.ctypes.data):
        raise RuntimeError('SGM failed')
    d=raw.astype(np.float32)/16
    valid=(raw>0)&(x>=d)
    aligned=cv2.remap(shifted,np.where(valid,x-d,-1),y,cv2.INTER_LINEAR)
    ctx,run=heads[method]
    out=np.empty_like(a)
    run(ctx,a.ctypes.data,aligned.ctypes.data,valid.ctypes.data,out.ctypes.data)
    return out

rows=cases('test')
methods=list(heads)+['gan','idt']
assert len(rows)==106 and len({r[0] for r in rows})==16
refs=dict(yam=ROOT/'artifacts/runs/zed2-cuda-yam-v1',fusion=ROOT/'artifacts/runs/zed2-libsgm-v1',gan=ART,idt=ART)
dest=ROOT/'logs/runs/zed2-matched-latency-v1'
dest.mkdir(parents=True,exist_ok=True)
records=[]
with torch.inference_mode():
    for i,(_,_,lp,rp,_) in enumerate(rows[:10]):
        a,b=read(lp),read(rp)
        for m in methods:
            restore(m,a,b)
    torch.cuda.synchronize()
    for i,(scene,case,lp,rp,_) in enumerate(rows):
        a,b=read(lp),read(rp)
        assert a.shape==b.shape==(h,w,3)
        order=methods[i%4:]+methods[:i%4]
        results={}
        for m in order:
            torch.cuda.synchronize()
            start=perf_counter_ns()
            out=restore(m,a,b)
            torch.cuda.synchronize()
            ms=(perf_counter_ns()-start)/1e6
            results[m]=(ms,out)
        for pos,m in enumerate(order):
            ms,out=results[m]
            ref=read(refs[m]/scene/case/(m+'.png'))
            assert out.shape==ref.shape
            diff=int(np.abs(out.astype(np.int16)-ref).max())
            records.append(dict(scene=scene,case=case,method=m,position=pos,ms=ms,max_rgb_diff=diff))
assert len(records)==424
summary={}
for m in methods:
    r=[v for v in records if v['method']==m]
    t=[v['ms'] for v in r]
    summary[m]=dict(median_ms=float(np.median(t)),p95_ms=float(np.percentile(t,95)),max_rgb_diff=max(v['max_rgb_diff'] for v in r))
data=dict(device=device,name=torch.cuda.get_device_name(0),warmup_per_method=10,scene_count=16,pair_count=106,summary=summary,records=records)
(dest/'timings.json').write_text(json.dumps(data,indent=2))
print(json.dumps(summary),flush=True)
