"""Validation-only reliability audit of the frozen right-eye weight."""
import ctypes as ct
import json
import os
import cv2
import numpy as np
from PIL import Image, ImageDraw
from zed_four import ROOT, OUT, ART, cases, read
from stereo_fusion import fuse


os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
cv2.setNumThreads(1)
cfg=json.loads((OUT/'frozen.json').read_text())
w,h=cfg['width'],cfg['height']
shift=np.float32([[1,0,0],[0,1,cfg['right_down_px']]])
y,x=np.indices((h,w),dtype=np.float32)
lib=ct.CDLL(str(ROOT/'zed_gpu_sgm.so'))
ptr=ct.c_void_p
lib.create_matcher.argtypes=[ct.c_int,ct.c_int]
lib.create_matcher.restype=ptr
lib.disparity.argtypes=[ptr]*4
ctx=lib.create_matcher(w,h)
def geometry(a,b):
    shifted=cv2.warpAffine(b,shift,(w,h),borderMode=cv2.BORDER_REFLECT_101)
    l,r=[cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in (a,shifted)]
    raw=np.empty((h,w),np.int16)
    assert lib.disparity(ctx,l.ctypes.data,r.ctypes.data,raw.ctypes.data)==0
    d=raw.astype(np.float32)/16
    valid=(raw>0)&(x>=d)
    return cv2.remap(shifted,np.where(valid,x-d,-1),y,cv2.INTER_LINEAR),valid
def luminance(im):
    return cv2.cvtColor(im,cv2.COLOR_RGB2YCrCb)[:,:,0].astype(np.int32)
def bgr(im):
    return np.ascontiguousarray(im[:,:,::-1])
def load(path):
    return json.loads(path.read_text())

rows=cases('val')
assert len(rows)==89 and len({s for s,*_ in rows})==13
edges=[0,.1,.25,.5,.75,1]
labels=['0','(0,.1]','(.1,.25]','(.25,.5]','(.5,.75]','(.75,1]']
records=[]
for scene,case,lp,rp,gp in rows:
    left=read(lp)
    warped,valid=geometry(left,read(rp))
    result,alpha=fuse(left,warped,valid)
    # Reconstruct the exact photometrically adjusted donor used by fuse().
    a=left.astype(np.float32)
    b=warped.astype(np.float32)
    donor=np.clip(b+np.median((a-b)[valid],axis=0),0,255)
    def blend(t):
        return np.rint(a+t[:,:,None]*(donor-a)).clip(0,255).astype(np.uint8)
    assert np.array_equal(result,blend(alpha))
    target=luminance(read(gp))
    def error(im):return (luminance(im)-target)**2
    e0=error(left)
    ed=error(blend(np.ones_like(alpha)))
    eraw=error(warped)
    ef=error(result)
    e2=error(blend(np.minimum(1,2*alpha)))
    ehalf=error(blend(np.maximum(alpha,.5)))
    bins=[]
    for j,label in enumerate(labels):
        mask=valid & ((alpha==0) if j==0 else ((alpha>edges[j-1]) & (alpha<=edges[j])))
        n=int(mask.sum())
        bins.append(dict(label=label,n=n,weight=float(alpha[mask].sum(dtype=np.float64)),
            right=int((ed[mask]<e0[mask]).sum()),tie=int((ed[mask]==e0[mask]).sum()),
            raw_right=int((eraw[mask]<e0[mask]).sum()),
            **{k:int((e0[mask]-e[mask]).sum()) for k,e in [('actual',ef),('double',e2),('full',ed),('half_floor',ehalf)]},
            positive=int(np.maximum(e0[mask]-ed[mask],0).sum()),negative=int(np.maximum(ed[mask]-e0[mask],0).sum())))
    assert sum(v['n'] for v in bins)==int(valid.sum())
    records.append(dict(scene=scene,case=case,bins=bins,valid=int(valid.sum()),pixels=int(valid.size),
        left_sse=int(e0.sum()),actual_sse=int(ef.sum()),double_sse=int(e2.sum())))
lib.release_matcher.argtypes=[ptr]
lib.release_matcher(ctx)
dest=ROOT/'logs/runs/zed2-weight-val89-v1'
dest.mkdir(parents=True,exist_ok=True)
(dest/'records.json').write_text(json.dumps(records,indent=2))
tot=[]
for j,label in enumerate(labels):
    row={k:sum(r['bins'][j][k] for r in records) for k in records[0]['bins'][j] if k!='label'}
    tot.append(row)
valid=sum(v['n'] for v in tot)
for label,row in zip(labels,tot):
    n=row['n']
    print(label,n, round(100*n/valid,2),*[round(row[k]/n*f,3) if n else None for k,f in [('right',100),('raw_right',100),('tie',100),('actual',1),('double',1),('full',1),('half_floor',1)]])
def psnr(r,k):return 10*np.log10(255**2*r['pixels']/r[k])
for k in ['left_sse','actual_sse','double_sse']:
    print(k,np.mean([psnr(r,k) for r in records]))
print('doubling wins',sum(r['double_sse']<r['actual_sse'] for r in records))
print('scene wins',sum(sum(psnr(r,'double_sse')-psnr(r,'actual_sse') for r in records if r['scene']==s)>0 for s in {r['scene'] for r in records}))
print('opportunity at zero',tot[0]['positive']/sum(v['positive'] for v in tot))
