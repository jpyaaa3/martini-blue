"""Full-frame vs native-scale patch inference at identical Sunny validation pixels."""
import csv
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image,ImageDraw,ImageFont
from deraindrop import generate as renderer
from deraindrop.predict import load_model,restore_rgb
from sunny_binocular import ROOT,DATA
from run_sunny_pair import read_png


def main():
    torch.set_num_threads(4)
    model=load_model()
    runs=ROOT/"logs/runs"
    out=runs/"sunny-derain-full-dev3-v1"
    out.mkdir(exist_ok=True)
    prior=json.loads((runs/"sunny-derain-mask-dev3-v1/results.json").read_text())
    with (ROOT/"manifests/sunny-v1.csv").open() as f:
        manifest={r["frame_id"]:r for r in csv.DictReader(f)}
    font=ImageFont.truetype("C:/Windows/Fonts/malgun.ttf",16)
    rows=[]
    for n,old in enumerate(prior["records"]):
        fid,condition=old["frame"],old["condition"]
        path=out/f"{fid}_{condition}.json"
        if path.exists():
            rows.append(json.loads(path.read_text()))
            continue
        clean=read_png(DATA/"left"/(fid+".png"),manifest[fid]["left_sha256"],rgb=True)
        h,w=clean.shape[:2]
        cx,cy=round(.55*w),round(.64*h)
        area=np.s_[cy-128:cy+128,cx-128:cx+128]
        patch=np.s_[cy-192:cy+192,cx-192:cx+192]
        cfg=json.loads((Path(renderer.__file__).parent/(condition+".json")).read_text())
        wet,mask,_,_=renderer.generate(clean,cfg,fid,"L",0)
        assert wet.shape==(800,1756,3)
        target=clean[area].astype(float)
        inside=mask[area]
        assert inside.sum()==old["inside"]
        small=restore_rgb(model,wet[patch].copy())[64:-64,64:-64]
        full=restore_rgb(model,wet)[area].copy()
        stats={}
        for key,im in (("input",wet[area]),("normal",small),("full",full)):
            error=abs(im.astype(float)-target).mean(2)
            stats[key]=[float(error[inside].sum()),float(error[~inside].sum())]
            if key in old["errors"]:
                assert np.allclose(stats[key],old["errors"][key],atol=1e-6,rtol=0)
        change=np.abs(full.astype(int)-small)
        rec=dict(frame=fid,condition=condition,errors=stats,inside=old["inside"],outside=old["outside"],
                 difference_sum=int(change.sum()),difference_max=int(change.max()),changed=int(np.any(change,axis=2).sum()))
        if n in (0,7,8,16):
            canvas=Image.new("RGB",(2*256,3*286),"#16262c")
            draw=ImageDraw.Draw(canvas)
            panels=[("깨끗한 원본",target),("오염 입력",wet[area]),("384×384 입력 결과",small),("1756×800 입력 결과",full),
                    ("채점용 물방울 마스크",inside.astype("uint8")*255),("두 출력의 절대차 ×16",np.clip(change*16,0,255))]
            for k,(label,img) in enumerate(panels):
                x,y=k%2*256,k//2*286
                draw.text((x+6,y+3),label,font=font)
                canvas.paste(Image.fromarray(img.astype("uint8")),(x,y+28))
            canvas.save(path.with_suffix(".png"))
        path.write_text(json.dumps(rec))
        rows.append(rec)
        print(n+1,condition,flush=True)
    assert len(rows)==24
    def aggregate(rs):
        return {k:[sum(r["errors"][k][i] for r in rs)/sum(r[count] for r in rs) for i,count in enumerate(("inside","outside"))]+[sum(sum(r["errors"][k]) for r in rs)/(len(rs)*256**2)] for k in ("input","normal","full")}
    summary=dict(overall=aggregate(rows),by_condition={c:aggregate([r for r in rows if r["condition"]==c]) for c in sorted({r["condition"] for r in rows})},
        full_beats_input_inside=sum(r["errors"]["full"][0]<r["errors"]["input"][0] for r in rows),
        patch_beats_input_inside=sum(r["errors"]["normal"][0]<r["errors"]["input"][0] for r in rows),
        delta_rgb=sum(r["difference_sum"] for r in rows)/(len(rows)*256**2*3),
        delta_max=max(r["difference_max"] for r in rows),
        changed_fraction=sum(r["changed"] for r in rows)/(len(rows)*256**2))
    (out/"summary.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    main()
