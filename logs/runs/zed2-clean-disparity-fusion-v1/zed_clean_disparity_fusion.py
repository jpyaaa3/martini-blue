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

ev.setup()
rows=cases('test')
assert len(rows)==106 and len(set(row[0] for row in rows))==16
oracle_dir=ROOT/'logs/runs/zed2-clean-disparity-oracle-v1'
prior={(r['scene'],r['case']):r for r in load(oracle_dir/'records.json')}
crop_spec=load(oracle_dir/'zoom.json')
dest=ROOT/'logs/runs/zed2-clean-disparity-fusion-v1'
gpu=ct.CDLL(str(ROOT/'zed_context.so'))
gpu.fusion_create.argtypes=[ct.c_int,ct.c_int]
gpu.fusion_create.restype=ptr
gpu.fusion_run.argtypes=[ptr]*5
gpu.fusion_run.restype=None
fc=gpu.fusion_create(w,h)
dest.mkdir(parents=True,exist_ok=True)
records=[]
last=None
for s,k,lp,rp,gp in rows:
    a,b=read(lp),read(rp)
    if last!=s:
        clean=read(gp)
        mapping,valid=geometry(clean,read(gp.parent/'000_1.png'))
        clean_y=luminance(clean)
        ref=objects(clean,ev.model,ev.demo)
        _,cm,_=lines(clean)
        gt=bgr(clean)
        last=s
    shifted=cv2.warpAffine(b,shift,(w,h),borderMode=cv2.BORDER_REFLECT_101)
    donor=cv2.remap(shifted,mapping,y,cv2.INTER_LINEAR)
    base=prior[s,k]
    assert int(valid.sum())==base['valid']
    rgb=np.empty_like(a)
    gpu.fusion_run(fc,a.ctypes.data,donor.ctypes.data,valid.ctypes.data,rgb.ctypes.data)
    assert np.array_equal(rgb[~valid],a[~valid])
    path=ROOT/'artifacts/runs/zed2-clean-disparity-fusion-v1'/s/k
    path.mkdir(parents=True,exist_ok=True)
    Image.fromarray(rgb).save(path/'fusion.png',compress_level=1)
    boxes=objects(rgb,ev.model,ev.demo)
    matched=match(ref,boxes)
    _,_,wn=lines(rgb)
    n=int(cm.any(0).sum())
    lost=int((cm & (1-wn)).any(0).sum())
    im=bgr(rgb)
    score=dict(ref=len(ref),kept=len(matched),new=len(boxes)-len(matched),line_ref=n,line_kept=n-lost,
                psnr=float(ev.metrics.calc_psnr(im,gt)),ssim=float(ev.metrics.calc_ssim(im,gt)))
    records.append(dict(scene=s,case=k,dirty_fusion=base['fusion'],clean_fusion=score,oracle=base['oracle'],idt=base['idt']))
    if (s,k)==(crop_spec['scene'],crop_spec['case']):
        u,v,cw,ch=[crop_spec[key] for key in ('x','y','width','height')]
        roi=np.s_[v:v+ch,u:u+cw]
        idt=read(ART/s/k/'idt.png')
        oracle=read(ROOT/'artifacts/runs/zed2-clean-disparity-oracle-v1'/s/k/'oracle.png')
        oldfusion=read(ROOT/'artifacts/runs/zed2-libsgm-v1'/s/k/'fusion.png')
        sheet=Image.new('RGB',(2*cw*3,3*(ch*3+28)))
        draw=ImageDraw.Draw(sheet)
        def crop_psnr(img):
            err=np.mean((luminance(img)[roi]-clean_y[roi])**2)
            return float(10*np.log10(255**2/err))
        scores={}
        for i,(label,img) in enumerate([('Clean left',clean),('Wet left',a),('Wet disparity + fusion',oldfusion),
            ('Clean disparity + fusion',rgb),('Clean disparity + oracle',oracle),('IDT',idt)]):
            xx=i%2*cw*3
            yy=i//2*(ch*3+28)
            if i:
                scores[label]=crop_psnr(img)
                label+=f'   {scores[label]:.2f} dB'
            crop=Image.fromarray(img[roi]).resize((cw*3,ch*3),Image.Resampling.NEAREST)
            sheet.paste(crop,(xx,yy+28))
            draw.text((xx+6,yy+6),label)
        sheet.save(dest/'zoom.png')
        (dest/'zoom.json').write_text(json.dumps(dict(scene=s,case=k,x=u,y=v,width=cw,height=ch,psnr=scores),indent=2))
gpu.fusion_free.argtypes=[ptr]
gpu.fusion_free(fc)
lib.release_matcher.argtypes=[ptr]
lib.release_matcher(ctx)
(dest/'records.json').write_text(json.dumps(records,indent=2))
for m in ['dirty_fusion','clean_fusion','oracle','idt']:
    rr=[r[m] for r in records]
    print(m,np.mean([a['psnr'] for a in rr]),np.mean([a['ssim'] for a in rr]),sum(a['kept'] for a in rr),sum(a['new'] for a in rr),np.mean([a['line_kept']/a['line_ref'] for a in rr]))
for m in ['dirty_fusion','idt']:
    for metric in ['psnr','ssim']:
        d=[r['clean_fusion'][metric]-r[m][metric] for r in records]
        print(m,metric,sum(x>0 for x in d),sum(x==0 for x in d),sum(x<0 for x in d))
print((dest/'zoom.json').read_text())
