"""Run in the remote experiment root with tools on PYTHONPATH."""
import sys, json, subprocess
from pathlib import Path
import numpy as np
from PIL import Image

ROOT=Path.cwd()
OUT=ROOT/'logs/runs/zed2-four-v1'
ART=ROOT/'artifacts/runs/zed2-four-v1'
DATA=ROOT/'data/zed2/unpacked'
METHODS=['input','yam','fusion','gan','idt']

def write(name,obj):
    path=OUT/name
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.part')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False))
    tmp.replace(path)

def cases(split):
    rows=[]
    for l in sorted(DATA.rglob('000_0.png')):
        if split not in l.relative_to(DATA).parts: continue
        for wet in sorted(l.parent.glob('???_0.png')):
            if wet==l: continue
            right=wet.with_name(wet.name.replace('_0','_1'))
            assert right.exists() and (l.parent/'000_1.png').exists()
            rows.append((l.parent.name,wet.stem[:3],wet,right,l))
    assert len({(s,k) for s,k,*_ in rows})==len(rows)
    return rows

def read(p):
    return np.array(Image.open(p).convert('RGB'))

def freeze():
    rows=cases('val')
    gts={s:l for s,k,w,r,l in rows}
    assert (len(rows),len(gts))==(89,13)
    folder=OUT/'val-clean'
    for s,l in gts.items():
        for eye,path in [('left',l),('right',l.parent/'000_1.png')]:
            target=folder/eye/(s+'.png')
            target.parent.mkdir(exist_ok=True,parents=True)
            if not target.exists(): target.symlink_to(path)
    stats=json.loads(subprocess.check_output([sys.executable,str(ROOT/'zed2_val_alignment.py'),str(folder)]))
    assert len(stats)==13 and len({(z['height'],z['width']) for z in stats})==1
    shift=float(np.median([z['median_left_minus_right_y'] for z in stats]))
    write('frozen.json',dict(right_down_px=shift,width=stats[0]['width'],height=stats[0]['height'],validation=stats))
    print('validation 89/13, shift',shift,flush=True)

def run(stage):
    cfg=json.loads((OUT/'frozen.json').read_text())
    rows=cases('test')
    assert len(rows)==106 and len({s for s,*_ in rows})==16
    if stage=='stereo':
        import cv2,stereo_fusion as stereo
        from sunny_final_eval import BIN,head
        cv2.setNumThreads(1)
    elif stage in ('gan','idt'):
        import torch
        torch.set_num_threads(1)
        if stage=='gan':
            from deraindrop.predict import load_model,restore_rgb
            model=load_model(ROOT/'author/weights/gen.pkl',device='cuda')
        else:
            from sunny_five_ai import load_idt
            model=load_idt()
    elif stage=='score':
        import sunny_five_eval as ev
        from score_yolo_lines import objects,match,lines,gaps
        ev.setup()
        refs={}
    for s,k,w,r,l in rows:
        folder=ART/s/k
        folder.mkdir(exist_ok=True,parents=True)
        left=read(w)
        h,width=left.shape[:2]
        if stage=='stereo':
            stereo.DEFAULTS['right_down_px']=cfg['right_down_px']*h/cfg['height']
            aligned,valid,_=stereo.align_sps(left,read(r),BIN)
            images={m:head(m,left,aligned,valid) for m in ['yam','fusion']}
        elif stage=='gan':
            # Pad only if the author model requires it, then restore original extent.
            padded=np.pad(left,((0,(-h)%4),(0,(-width)%4),(0,0)),mode='reflect')
            images={stage:restore_rgb(model,padded)[:h,:width]}
        elif stage=='idt':
            with torch.inference_mode():
                x=torch.from_numpy(left).permute(2,0,1)[None].cuda().float()/255
                a=model(x)[0].permute(1,2,0).clamp(0,1).cpu().numpy()
            images={stage:np.rint(a*255).astype(np.uint8)}
        else:
            clean=read(l)
            if s not in refs:
                refs.clear()
                refs[s]=objects(clean,ev.model,ev.demo),lines(clean)
            ref,(segments,cm,cn)=refs[s]
            scores={}
            for m in METHODS:
                rgb=left if m=='input' else read(folder/(m+'.png'))
                assert rgb.shape==clean.shape
                boxes=objects(rgb,ev.model,ev.demo)
                pairs=match(ref,boxes)
                _,wm,wn=lines(rgb)
                n=int(cm.any(0).sum())
                lost=int((cm & (1-wn)).any(0).sum())
                bgr=np.ascontiguousarray(rgb[:,:,::-1])
                gt=np.ascontiguousarray(clean[:,:,::-1])
                scores[m]=dict(ref=len(ref),kept=len(pairs),new=len(boxes)-len(pairs),line_ref=n,line_kept=n-lost,
                    broken=int(sum(gaps(wn[i,y,x]==0) for i,y,x,_ in segments)),segs=len(segments),
                    psnr=float(ev.metrics.calc_psnr(bgr,gt)),ssim=float(ev.metrics.calc_ssim(bgr,gt)))
            write('scores/'+s+'_'+k+'.json',dict(scene=s,case=k,scores=scores))
            continue
        for m,rgb in images.items():
            assert rgb.shape==left.shape
            Image.fromarray(rgb).save(folder/(m+'.png'),compress_level=1)

if __name__=='__main__':
    if sys.argv[1]=='freeze': freeze()
    else: run(sys.argv[1])
