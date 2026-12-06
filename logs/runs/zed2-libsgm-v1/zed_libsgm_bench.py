"""Run in the ZED experiment root with tools on PYTHONPATH and one visible A6000."""
import ctypes as ct
import json
import os
from time import perf_counter
import cv2
import numpy as np
from PIL import Image, ImageDraw
from zed_four import ROOT, OUT, ART, read, cases
import stereo_fusion as stereo
import sunny_five_eval as ev
from score_yolo_lines import objects, match, lines

dest = ROOT/'logs/runs/zed2-libsgm-v1'
dest.mkdir(parents=True,exist_ok=True)
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
cv2.setNumThreads(1)
cfg = json.loads((OUT/'frozen.json').read_text())
shift = np.float32([[1,0,0],[0,1,cfg['right_down_px']]])
lib = ct.CDLL(str(ROOT/'zed_gpu_sgm.so'))
ptr = ct.c_void_p
lib.create_matcher.argtypes = [ct.c_int, ct.c_int]
lib.create_matcher.restype = ptr
lib.disparity.argtypes = [ptr]*4
lib.release_matcher.argtypes = [ptr]
w,h = cfg['width'],cfg['height']
ctx = lib.create_matcher(w,h)
y,x = np.indices((h,w),dtype=np.float32)
def restore(a,b):
    start = perf_counter()
    shifted = cv2.warpAffine(b,shift,(w,h),borderMode=cv2.BORDER_REFLECT_101)
    left,right = [cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in (a,shifted)]
    raw = np.empty((h,w),np.int16)
    assert lib.disparity(ctx,left.ctypes.data,right.ctypes.data,raw.ctypes.data)==0
    d = raw.astype(np.float32)/16
    valid = (raw>0)&(x>=d)
    aligned = cv2.remap(shifted,np.where(valid,x-d,-1),y,cv2.INTER_LINEAR)
    mid = perf_counter()
    result,_ = stereo.fuse(a,aligned,valid)
    end = perf_counter()
    return result,dict(align_ms=(mid-start)*1000,total_ms=(end-start)*1000,valid=float(valid.mean()))
rows = cases('test')
assert len(rows)==106
restore(read(rows[0][2]),read(rows[0][3]))
results = []
for s,k,lp,rp,gp in rows:
    a,b = read(lp),read(rp)
    im,row = restore(a,b)
    folder = ROOT/'artifacts/runs/zed2-libsgm-v1'/s/k
    folder.mkdir(parents=True,exist_ok=True)
    Image.fromarray(im).save(folder/'fusion.png',compress_level=1)
    results.append(dict(scene=s,case=k,**row))
    if s=='013' and k=='003':
        sheet = Image.new('RGB',(2*w,3*(h+20)))
        draw = ImageDraw.Draw(sheet)
        for i,(name,img) in enumerate(zip(['Clean left','Clean right','Wet left','Wet right','SPS + fusion','CUDA SGM + fusion'],[read(gp),read(gp.parent/'000_1.png'),a,b,read(ART/s/k/'fusion.png'),im])):
            ox,oy=i%2*w,i//2*(h+20)
            draw.text((ox+5,oy+2),name)
            sheet.paste(Image.fromarray(img),(ox,oy+20))
        sheet.save(dest/'comparison.jpg',quality=95)
lib.release_matcher(ctx)
(dest/'times.json').write_text(json.dumps(results))
ev.setup()
last=None
for (s,k,lp,rp,gp),row in zip(rows,results):
    if last!=s:
        clean = read(gp)
        ref = objects(clean,ev.model,ev.demo)
        _,cm,_=lines(clean)
        gt = np.ascontiguousarray(clean[:,:,::-1])
        last=s
    rgb=read(ROOT/'artifacts/runs/zed2-libsgm-v1'/s/k/'fusion.png')
    boxes = objects(rgb,ev.model,ev.demo)
    pairs = match(ref,boxes)
    _,_,wn = lines(rgb)
    n=int(cm.any(0).sum())
    lost=int((cm & (1-wn)).any(0).sum())
    bgr=np.ascontiguousarray(rgb[:,:,::-1])
    row['gpu']=dict(ref=len(ref),kept=len(pairs),new=len(boxes)-len(pairs),line_ref=n,line_kept=n-lost,psnr=float(ev.metrics.calc_psnr(bgr,gt)),ssim=float(ev.metrics.calc_ssim(bgr,gt)))
    row['sps']=json.loads((OUT/'scores'/f'{s}_{k}.json').read_text())['scores']['fusion']
(dest/'paired.json').write_text(json.dumps(results,indent=2))
for method in ['gpu','sps']:
    scores=[r[method] for r in results]
    print(method,[(key,np.mean([a[key] for a in scores])) for key in ['psnr','ssim']],sum(a['kept'] for a in scores),sum(a['new'] for a in scores),sum(a['line_kept'] for a in scores)/sum(a['line_ref'] for a in scores))
print('ms',np.median([r['align_ms'] for r in results]),np.percentile([r['total_ms'] for r in results],[50,95]))
