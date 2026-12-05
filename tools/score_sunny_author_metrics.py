"""Full Sunny frames scored by the pinned Test A evaluator. Pass the author checkout."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch
import skimage.measure
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from deraindrop import generate as renderer
from run_sunny_pair import read_png
from sunny_binocular import ROOT,DATA


def main():
    author=Path(sys.argv[1]).resolve()
    runs=ROOT/"logs/runs"
    out=runs/"sunny-derain-author-metrics-dev3-v1"
    out.mkdir(exist_ok=True)
    audit=json.loads((runs/"deraindrop-author-test-a-v1/results.json").read_text())
    for file,expected in {**audit["source_sha256"],"weights/gen.pkl":audit["weights_sha256"]}.items():
        assert hashlib.sha256((author/file).read_bytes()).hexdigest()==expected
    sys.path.insert(0,str(author))
    skimage.measure.compare_psnr=peak_signal_noise_ratio
    skimage.measure.compare_ssim=structural_similarity
    import predict
    from metrics import calc_psnr,calc_ssim
    predict.model=predict.Generator().cuda()
    predict.model.load_state_dict(torch.load(author/"weights/gen.pkl"))
    prior=json.loads((runs/"sunny-derain-mask-dev3-v1/results.json").read_text())
    with (ROOT/"manifests/sunny-v1.csv").open() as f:
        manifest={r["frame_id"]:r for r in csv.DictReader(f)}
    rows=[]
    for old in prior["records"]:
        fid,cond=old["frame"],old["condition"]
        cache=out/(fid+"_"+cond+".json")
        if cache.exists():
            rows.append(json.loads(cache.read_text()))
            continue
        clean=read_png(DATA/"left"/(fid+".png"),manifest[fid]["left_sha256"],rgb=True)
        h,w=clean.shape[:2]
        cx,cy=round(.55*w),round(.64*h)
        roi=np.s_[cy-128:cy+128,cx-128:cx+128]
        cfg=json.loads((Path(renderer.__file__).parent/(cond+".json")).read_text())
        wet,mask,_,_=renderer.generate(clean,cfg,fid,"L",0)
        target=predict.align_to_four(clean[:,:,::-1]).copy()
        x=wet[:,:,::-1].copy()
        assert x.shape==target.shape==(800,1756,3)
        err=np.abs(x[roi].astype(float)-target[roi]).mean(2)
        m=mask[roi]
        assert int(m.sum())==old["inside"] and abs(err[m].sum()-old["errors"]["input"][0])<1e-6
        with torch.no_grad():
            raw=predict.predict(x)
        variants={"input":x,"author":np.array(raw,dtype="uint8"),
                  "team_round_clip":np.rint(raw).clip(0,255).astype("uint8")}
        scores={k:dict(psnr=float(calc_psnr(im,target)),ssim=float(calc_ssim(im,target))) for k,im in variants.items()}
        rec=dict(frame=fid,condition=cond,scores=scores)
        cache.write_text(json.dumps(rec))
        rows.append(rec)
        print(len(rows),cond,flush=True)
    assert len({(r["frame"],r["condition"]) for r in rows})==24
    def means(rs):
        return {k:{m:float(np.mean([r["scores"][k][m] for r in rs])) for m in ("psnr","ssim")} for k in ("input","author","team_round_clip")}
    summary=dict(mean=means(rows),by_condition={c:means([r for r in rows if r["condition"]==c]) for c in sorted({r["condition"] for r in rows})},
        wins={k:{m:sum(r["scores"][k][m]>r["scores"]["input"][m] for r in rows) for m in ("psnr","ssim")} for k in ("author","team_round_clip")},
        source=audit["source"],weights_sha256=audit["weights_sha256"],torch=torch.__version__)
    (out/"summary.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    main()
