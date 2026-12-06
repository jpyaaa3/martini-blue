"""Diagnostic two-choice oracle for the fixed GPU SGM ZED 2 test geometry."""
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
    return cv2.remap(shifted,np.where(valid,x-d,-1),y,cv2.INTER_LINEAR),valid
def luminance(im):
    return cv2.cvtColor(im,cv2.COLOR_RGB2YCrCb)[:,:,0].astype(np.int32)
def bgr(im):
    return np.ascontiguousarray(im[:,:,::-1])
def load(path):
    return json.loads(path.read_text())

ev.setup()
rows=cases('test')
assert len(rows)==106 and len(set(row[0] for row in rows))==16
fusion_root=ROOT/'logs/runs/zed2-libsgm-v1'
fusion={(r['scene'],r['case']):r['gpu'] for r in load(fusion_root/'paired.json')}
dest=ROOT/'logs/runs/zed2-eye-oracle-v1'
dest.mkdir(parents=True,exist_ok=True)
records=[]
last=None
for s,k,lp,rp,gp in rows:
    a,b=read(lp),read(rp)
    donor,valid=geometry(a,b)
    if last!=s:
        clean=read(gp)
        clean_y=luminance(clean)
        ref=objects(clean,ev.model,ev.demo)
        _,cm,_=lines(clean)
        gt=bgr(clean)
        last=s
    ea=(luminance(a)-clean_y)**2
    eb=(luminance(donor)-clean_y)**2
    right=valid & (eb<ea)
    rgb=np.where(right[:,:,None],donor,a)
    residual=np.where(right,eb,ea)
    assert np.array_equal((luminance(rgb)-clean_y)**2,residual)
    path=ROOT/'artifacts/runs/zed2-eye-oracle-v1'/s/k
    path.mkdir(parents=True,exist_ok=True)
    Image.fromarray(rgb).save(path/'oracle.png',compress_level=1)
    boxes=objects(rgb,ev.model,ev.demo)
    matched=match(ref,boxes)
    _,_,wn=lines(rgb)
    n=int(cm.any(0).sum())
    lost=int((cm & (1-wn)).any(0).sum())
    im=bgr(rgb)
    oracle=dict(ref=len(ref),kept=len(matched),new=len(boxes)-len(matched),line_ref=n,line_kept=n-lost,
                psnr=float(ev.metrics.calc_psnr(im,gt)),ssim=float(ev.metrics.calc_ssim(im,gt)))
    old=load(OUT/'scores'/f'{s}_{k}.json')['scores']
    records.append(dict(scene=s,case=k,input=old['input'],fusion=fusion[s,k],idt=old['idt'],oracle=oracle,
                        valid=int(valid.sum()),right=int(right.sum()),pixels=int(right.size),
                        remaining=int(residual.sum()),invalid_remaining=int(residual[~valid].sum()),input_sse=int(ea.sum())))
    if (s,k)==('013','003'):
        sheet=Image.new('RGB',(w*2,(h+24)*3))
        draw=ImageDraw.Draw(sheet)
        for i,(label,img) in enumerate([('Clean left (reference)',clean),('Wet left (input)',a),
            ('Aligned wet right (black = unavailable)',donor),('Oracle eye selection',rgb),
            ('Context fusion',read(ROOT/'artifacts/runs/zed2-libsgm-v1'/s/k/'fusion.png')),
            ('IDT',read(ART/s/k/'idt.png'))]):
            xx=i%2*w
            yy=i//2*(h+24)
            sheet.paste(Image.fromarray(img),(xx,yy+24))
            draw.text((xx+6,yy+4),label)
        sheet.save(dest/'comparison.png')
lib.release_matcher.argtypes=[ptr]
lib.release_matcher(ctx)
(dest/'records.json').write_text(json.dumps(records,indent=2))
for m in ['input','fusion','oracle','idt']:
    rr=[r[m] for r in records]
    print(m, np.mean([a['psnr'] for a in rr]),np.mean([a['ssim'] for a in rr]),sum(a['kept'] for a in rr),sum(a['new'] for a in rr),np.mean([a['line_kept']/a['line_ref'] for a in rr]))
for m in ['fusion','idt']:
    for metric in ['psnr','ssim']:
        print(m,metric,sum(r['oracle'][metric]>r[m][metric] for r in records))
def total(key):return sum(r[key] for r in records)
print('valid/all, right/all, right/valid, invalid/residual, SSE reduction',total('valid')/total('pixels'),total('right')/total('pixels'),total('right')/total('valid'),total('invalid_remaining')/total('remaining'),1-total('remaining')/total('input_sse'))
