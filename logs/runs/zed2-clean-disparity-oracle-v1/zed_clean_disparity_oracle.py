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
fusion_root=ROOT/'logs/runs/zed2-libsgm-v1'
fusion={(r['scene'],r['case']):r['gpu'] for r in load(fusion_root/'paired.json')}
prior={(r['scene'],r['case']):r for r in load(ROOT/'logs/runs/zed2-eye-oracle-v1/records.json')}
dest=ROOT/'logs/runs/zed2-clean-disparity-oracle-v1'
dest.mkdir(parents=True,exist_ok=True)
records=[]
last=None
for s,k,lp,rp,gp in rows:
    a,b=read(lp),read(rp)
    _,wet=geometry(a,b)
    assert int(wet.sum())==prior[s,k]['valid']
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
    regained=valid & ~wet
    ea=(luminance(a)-clean_y)**2
    eb=(luminance(donor)-clean_y)**2
    right=valid & (eb<ea)
    rgb=np.where(right[:,:,None],donor,a)
    residual=np.where(right,eb,ea)
    assert np.array_equal((luminance(rgb)-clean_y)**2,residual)
    path=ROOT/'artifacts/runs/zed2-clean-disparity-oracle-v1'/s/k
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
                        wetoracle=prior[s,k]['oracle'],wetvalid=int(wet.sum()),regained=int(regained.sum()),lost_valid=int((wet & ~valid).sum()),still_invalid=int((~wet & ~valid).sum()),regained_used=int((regained & right).sum()),valid=int(valid.sum()),right=int(right.sum()),pixels=int(right.size),
                        remaining=int(residual.sum()),invalid_remaining=int(residual[~valid].sum()),input_sse=int(ea.sum())))
    if (s,k)==('013','003'):
        # Zoom on the tile with most recovered coverage, without using GT or IDT for tile selection.
        cw,ch=144,96
        patches=[(int(regained[v:v+ch,u:u+cw].sum()),u,v) for v in range(0,h-ch+1,8) for u in range(0,w-cw+1,8)]
        _,u,v=max(patches)
        roi=np.s_[v:v+ch,u:u+cw]
        idt=read(ART/s/k/'idt.png')
        wetoracle=read(ROOT/'artifacts/runs/zed2-eye-oracle-v1'/s/k/'oracle.png')
        assert np.array_equal(wetoracle[~wet],a[~wet])
        mask=np.zeros_like(a)
        mask[valid & wet]=(145,145,145)
        mask[regained]=(25,190,100)
        mask[wet & ~valid]=(230,120,45)
        sheet=Image.new('RGB',(2*cw*3,3*(ch*3+28)))
        draw=ImageDraw.Draw(sheet)
        def crop_psnr(img):
            err=np.mean((luminance(img)[roi]-clean_y[roi])**2)
            return float(10*np.log10(255**2/err))
        scores={}
        for i,(label,img) in enumerate([('Clean left',clean),('Wet left',a),('Wet disparity oracle',wetoracle),
            ('Clean disparity oracle',rgb),('IDT',idt),('SGM validity change',mask)]):
            xx=i%2*cw*3
            yy=i//2*(ch*3+28)
            if i in (1,2,3,4):
                scores[label]=crop_psnr(img)
                label+=f'   {scores[label]:.2f} dB'
            crop=Image.fromarray(img[roi]).resize((cw*3,ch*3),Image.Resampling.NEAREST)
            sheet.paste(crop,(xx,yy+28))
            draw.text((xx+6,yy+6),label)
        sheet.save(dest/'zoom.png')
        (dest/'zoom.json').write_text(json.dumps(dict(scene=s,case=k,x=u,y=v,width=cw,height=ch,regained=int(regained[roi].sum()),right_regained=int((regained & right)[roi].sum()),psnr=scores),indent=2))
lib.release_matcher.argtypes=[ptr]
lib.release_matcher(ctx)
(dest/'records.json').write_text(json.dumps(records,indent=2))
for m in ['input','wetoracle','oracle','idt']:
    rr=[r[m] for r in records]
    print(m, np.mean([a['psnr'] for a in rr]),np.mean([a['ssim'] for a in rr]),sum(a['kept'] for a in rr),sum(a['new'] for a in rr),np.mean([a['line_kept']/a['line_ref'] for a in rr]))
for m in ['wetoracle','idt']:
    for metric in ['psnr','ssim']:
        print(m,metric,sum(r['oracle'][metric]>r[m][metric] for r in records))
def total(key):return sum(r[key] for r in records)
print('valid/all, right/all, right/valid, invalid/residual, SSE reduction',total('valid')/total('pixels'),total('right')/total('pixels'),total('right')/total('valid'),total('invalid_remaining')/total('remaining'),1-total('remaining')/total('input_sse'))
for key in ['wetvalid','regained','lost_valid','still_invalid','regained_used','right','valid','pixels']:
    print(key,total(key),total(key)/total('pixels'))
print('regained share of old holes',total('regained')/(total('pixels')-total('wetvalid')))
print((dest/'zoom.json').read_text())
