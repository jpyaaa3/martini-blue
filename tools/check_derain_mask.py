"""Frozen dongha 6809a64: replace only the fourth channel entering decoder conv1.
Usage: make dongha files importable as deraindrop and place c*.json next to generate.py.
"""
import csv
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import torch
from deraindrop import generate as renderer
from deraindrop.predict import restore_rgb, load_model
from run_sunny_pair import read_png
from sunny_binocular import ROOT, DATA


def main():
    torch.set_num_threads(4)
    model=load_model()
    runs=ROOT/"logs/runs"
    out=runs/"sunny-derain-mask-dev3-v1"
    out.mkdir(exist_ok=True)
    prior=json.loads((runs/"sunny-frozen-water-dev9b-v1/results.json").read_text())
    ids=list(dict.fromkeys(r["frame"] for r in prior["records"]))[::4]
    assert len(ids)==3
    with (ROOT/"manifests/sunny-v1.csv").open() as f:
        manifest={r["frame_id"]:r for r in csv.DictReader(f)}
    configs=sorted(Path(renderer.__file__).parent.glob("c0*.json"))
    assert len(configs)==8
    records=[]
    q=np.s_[64:-64,64:-64]
    for i,fid in enumerate(ids):
        clean=read_png(DATA/"left"/(fid+".png"),manifest[fid]["left_sha256"],rgb=True)
        h,w=clean.shape[:2]
        cx,cy=round(.55*w),round(.64*h)
        roi=np.s_[cy-192:cy+192,cx-192:cx+192]
        ref=clean[roi][q].astype(float)
        for j,cfg in enumerate(configs):
            config=json.loads(cfg.read_text())
            wet,m,_,_=renderer.generate(clean,config,fid,"L",0)
            rgb=wet[roi].copy()
            mask=m[roi].copy()
            normal=restore_rgb(model,rgb)
            mask_t=torch.from_numpy(mask.astype("float32"))[None,None]
            calls=[]
            def override(layer,args):
                features=args[0]
                assert features.shape==(1,4,384,384)
                calls.append(1)
                return (torch.cat((features[:,:3],mask_t),dim=1),)
            hook=model.conv1.register_forward_pre_hook(override)
            try:
                oracle=restore_rgb(model,rgb)
            finally:
                hook.remove()
            assert len(calls)==1
            stats={}
            inside=mask[q]
            for name,img in (("input",rgb),("normal",normal),("oracle",oracle)):
                err=abs(img[q].astype(float)-ref).mean(2)
                stats[name]=[float(err[inside].sum()),float(err[~inside].sum())]
            records.append(dict(frame=fid,condition=config["id"],inside=int(inside.sum()),outside=int((~inside).sum()),errors=stats))
            if i==0 and j==0:
                fig=Image.new("RGB",(256*3,280*2),"#1c2329")
                draw=ImageDraw.Draw(fig)
                tiles=[("Clean",ref.astype("uint8")),("Input",rgb[q]),("GT mask",inside.astype("uint8")*255),
                       ("Default",normal[q]),("GT attention",oracle[q]),("Output change x4",np.clip(abs(normal[q].astype(float)-oracle[q])*4,0,255).astype("uint8"))]
                for n,(label,tile) in enumerate(tiles):
                    x,y=n%3*256,n//3*280
                    draw.text((x+5,y+4),label)
                    fig.paste(Image.fromarray(tile),(x,y+22))
                fig.save(out/"first.png")
        print(fid,flush=True)
    assert len(records)==24
    def aggregate(rows):
        return {name:[sum(r["errors"][name][k] for r in rows)/sum(r[key] for r in rows) for k,key in enumerate(("inside","outside"))]+
                    [sum(sum(r["errors"][name]) for r in rows)/sum(r["inside"]+r["outside"] for r in rows)] for name in ("input","normal","oracle")}
    bycfg={cfg.stem:aggregate([r for r in records if r["condition"]==cfg.stem]) for cfg in configs}
    wins=sum(r["errors"]["oracle"][0]<r["errors"]["normal"][0] for r in records)
    summary=dict(overall=aggregate(records),by_condition=bycfg,inside_wins=wins,
                 by_frame={fid:aggregate([r for r in records if r["frame"]==fid]) for fid in ids})
    (out/"results.json").write_text(json.dumps(dict(torch=torch.__version__,source="6809a649dd34d29a31ec72e4f8cb7cc2e0dfb361",summary=summary,records=records),indent=2))
    print(json.dumps(summary))


if __name__=="__main__":
    main()
