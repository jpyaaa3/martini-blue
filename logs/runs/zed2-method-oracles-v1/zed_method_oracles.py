"""Frozen context fusion with clean disparity for the fixed GPU SGM ZED 2 test geometry."""
import ctypes as ct
import json
import os
import cv2
import numpy as np
from PIL import Image, ImageDraw
from zed_four import ROOT, OUT, ART, cases, read
import sunny_five_eval as ev
from score_yolo_lines import objects, match, lines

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
    return np.where(valid,x-d,-1),valid
def luminance(im):
    return cv2.cvtColor(im,cv2.COLOR_RGB2YCrCb)[:,:,0].astype(np.int32)
def bgr(im):
    return np.ascontiguousarray(im[:,:,::-1])
def load(path):
    return json.loads(path.read_text())

from time import perf_counter_ns
from sunny_binocular import gray,select_donor
surface=load(ROOT/'configs/sunny_surface_v1.json')
blend=ct.CDLL(str(ROOT/'zed_oracle_blend.so'))
blend.make_context.argtypes=[ct.c_int]
blend.make_context.restype=ptr
blend.apply_oracle.argtypes=[ptr]*6
blend.apply_oracle.restype=None
workspace=blend.make_context(w*h)
ellipse=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3))
def yam(a,b,v,t):
    l,r=gray(a),gray(b)
    offset=np.median(l[v].astype(float)-r[v]) if v.any() else 0
    corrected=(r.astype(float)+offset).clip(0,255).astype(np.uint8)
    m=((cv2.absdiff(l,corrected)>=surface['difference'])&v).astype(np.uint8)
    m=cv2.morphologyEx(m,cv2.MORPH_OPEN,ellipse)
    count,lab,stats,_=cv2.connectedComponentsWithStats(m,connectivity=8)
    el=(t-luminance(a))**2
    er=(t-luminance(b))**2
    gain=np.bincount(lab.ravel(),weights=(el-er).ravel(),minlength=count)
    pick=(gain>0)&(stats[:,cv2.CC_STAT_AREA]>=surface['min_area'])
    pick[0]=False
    return np.where(pick[lab,None],b,a)
def corrected_donor(a,b,v):
    a,b=a.astype(np.float32),b.astype(np.float32)
    offset=np.median((a-b)[v],axis=0) if v.any() else 0
    return np.clip(b+offset,0,255)
def fusion(a,b,v,t):
    right2=(2*corrected_donor(a,b,v)).astype(np.int16)
    target=t.astype(np.uint8)
    out=np.empty_like(a)
    blend.apply_oracle(workspace,a.ctypes.data,right2.ctypes.data,target.ctypes.data,v.ctypes.data,out.ctypes.data)
    return out
def run(method,a,b,clean,cleanr):
    mapping,v=geometry(clean,cleanr)
    shiftb=cv2.warpAffine(b,shift,(w,h),borderMode=cv2.BORDER_REFLECT_101)
    donor=cv2.remap(shiftb,mapping,y,cv2.INTER_LINEAR)
    t=luminance(clean)
    return method(a,donor,v,t),donor,v
rows=cases('test')
assert len(rows)==106 and len({q[0] for q in rows})==16
dest=ROOT/'logs/runs/zed2-method-oracles-v1'
dest.mkdir(parents=True,exist_ok=True)
arts=ROOT/'artifacts/runs/zed2-method-oracles-v1'
methods={'yam':yam,'fusion':fusion}
for row in rows[:10]:
    _,_,lp,rp,gp=row
    data=[read(f) for f in (lp,rp,gp,gp.parent/'000_1.png')]
    for m in methods.values():run(m,*data)
records=[]
for i,(s,k,lp,rp,gp) in enumerate(rows):
    a,b,clean,cleanr=[read(f) for f in (lp,rp,gp,gp.parent/'000_1.png')]
    t=luminance(clean)
    folder=arts/s/k
    folder.mkdir(parents=True,exist_ok=True)
    order=list(methods) if i%2==0 else list(reversed(methods))
    row=dict(scene=s,case=k)
    for name in order:
        start=perf_counter_ns()
        out,donor,v=run(methods[name],a,b,clean,cleanr)
        ms=(perf_counter_ns()-start)/1e6
        assert np.array_equal(out[~v],a[~v])
        error=(luminance(out)-t)**2
        if name=='yam':
            ref,eye=select_donor(a,donor,v,v,surface)
            assert np.array_equal(out[(eye==0)|(eye==3)],a[(eye==0)|(eye==3)])
            assert error.sum()<=((luminance(ref)-t)**2).sum()
        else:
            d=corrected_donor(a,donor,v)
            for alpha in [0,.25,.5,.75,1]:
                test=np.rint(a+alpha*(d-a)).astype(np.uint8)
                assert (error[v]<=((luminance(test)-t)**2)[v]).all()
            ref=read(ROOT/'artifacts/runs/zed2-clean-disparity-fusion-v1'/s/k/'fusion.png')
            assert (error<=(luminance(ref)-t)**2).all()
            aa=out.astype(np.int32)
            assert np.array_equal(luminance(out),(4899*aa[:,:,0]+9617*aa[:,:,1]+1868*aa[:,:,2]+8192)>>14)
        Image.fromarray(out).save(folder/f'{name}.png',compress_level=1)
        row[name]=dict(ms=ms)
    records.append(row)
(dest/'times.json').write_text(json.dumps(records,indent=2))
print('Completed and verified 212 restorations',flush=True)
ev.setup()
last=None
for row,(s,k,lp,rp,gp) in zip(records,rows):
    if last!=s:
        clean=read(gp)
        ref=objects(clean,ev.model,ev.demo)
        _,cm,_=lines(clean)
        gt=bgr(clean)
        last=s
    for name in methods:
        out=read(arts/s/k/f'{name}.png')
        boxes=objects(out,ev.model,ev.demo)
        pairs=match(ref,boxes)
        _,_,wn=lines(out)
        n=int(cm.any(0).sum())
        lost=int((cm & (1-wn)).any(0).sum())
        im=bgr(out)
        row[name].update(ref=len(ref),kept=len(pairs),new=len(boxes)-len(pairs),line_ref=n,line_kept=n-lost,
                          psnr=float(ev.metrics.calc_psnr(im,gt)),ssim=float(ev.metrics.calc_ssim(im,gt)))
(dest/'records.json').write_text(json.dumps(records,indent=2))
summary={}
for name in methods:
    rr=[r[name] for r in records]
    summary[name]=dict(psnr=np.mean([a['psnr'] for a in rr]),ssim=np.mean([a['ssim'] for a in rr]),
            median_ms=np.median([a['ms'] for a in rr]),p95_ms=np.percentile([a['ms'] for a in rr],95),
            kept=sum(a['kept'] for a in rr),ref=sum(a['ref'] for a in rr),new=sum(a['new'] for a in rr),
            lines=100*np.mean([a['line_kept']/a['line_ref'] for a in rr]))
(dest/'summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
