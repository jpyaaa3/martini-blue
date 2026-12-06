"""Measure warm single-frame restoration from decoded RGB to restored uint8 RGB."""
import os
import sys
import time
import json
import numpy as np
from zed_four import ROOT, OUT, ART, cases, read, write

stage=sys.argv[1]
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
if stage=='stereo':
    import cv2
    import stereo_fusion as stereo
    from sunny_final_eval import BIN,head
    cv2.setNumThreads(1)
    stereo.DEFAULTS['right_down_px']=json.loads((OUT/'frozen.json').read_text())['right_down_px']
    methods=['yam','fusion']
else:
    import torch
    torch.set_num_threads(1)
    if stage=='gan':
        from deraindrop.predict import load_model,restore_rgb
        model=load_model(ROOT/'author/weights/gen.pkl',device='cuda')
    else:
        from sunny_five_ai import load_idt
        model=load_idt()
    methods=[stage]
records=[]
rows=cases('test')
for i,(s,k,w,r,_) in enumerate([rows[0]]+rows):
    a,b=read(w),read(r)
    if stage=='stereo':
        t=time.perf_counter()
        aligned,valid,_=stereo.align_sps(a,b,BIN)
        alignment=time.perf_counter()-t
    for m in methods:
        if stage!='stereo':
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t=time.perf_counter()
        if stage=='stereo':
            result=head(m,a,aligned,valid)
        elif stage=='gan':
            h,width=a.shape[:2]
            result=restore_rgb(model,np.pad(a,((0,(-h)%4),(0,(-width)%4),(0,0)),mode='reflect'))[:h,:width]
        else:
            with torch.inference_mode():
                x=torch.from_numpy(a).permute(2,0,1)[None].cuda().float()/255
                result=np.rint(model(x)[0].permute(1,2,0).clamp(0,1).cpu().numpy()*255).astype(np.uint8)
        if stage!='stereo': torch.cuda.synchronize()
        secs=time.perf_counter()-t
        old=read(ART/s/k/(m+'.png'))
        if i:
            records.append(dict(scene=s,case=k,method=m,seconds=secs+(alignment if stage=='stereo' else 0),
                align_seconds=alignment if stage=='stereo' else None,peak_alloc_MiB=torch.cuda.max_memory_allocated()/2**20 if stage!='stereo' else 0,
                max_rgb_difference=int(abs(result.astype(np.int16)-old).max())))
summary={}
for m in methods:
    rr=[r for r in records if r['method']==m]
    assert len(rr)==106
    vals=[r['seconds'] for r in rr]
    summary[m]=dict(median=float(np.median(vals)),p95=float(np.percentile(vals,95)),total=sum(vals),
                    max_rgb_difference=max(r['max_rgb_difference'] for r in rr),peak_alloc_MiB=max(r['peak_alloc_MiB'] for r in rr))
if stage=='stereo': summary['alignment_median']=float(np.median([r['align_seconds'] for r in records]))
write('cost-'+stage+'.json',dict(summary=summary,records=records))
print(summary,flush=True)
