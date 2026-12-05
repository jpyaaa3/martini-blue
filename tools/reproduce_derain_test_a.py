"""Run unedited Qian et al. predict.py --mode test and collect each scored image.
Pass the author checkout with weights/gen.pkl and the unpacked official test_a.
Requires CUDA PyTorch, torchvision, OpenCV, NumPy, Pillow and scikit-image.
"""
import argparse
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import runpy
import sys
import cv2
import numpy as np
import torch
import skimage
import skimage.measure
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from PIL import Image, ImageDraw


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def panel(path, ident, images, row):
    canvas=Image.new("RGB",(1080,525),"#17232b")
    draw=ImageDraw.Draw(canvas)
    draw.text((8,5),f"Test A / {ident}     PSNR {row['input_psnr']:.2f} -> {row['psnr']:.2f} dB     SSIM {row['input_ssim']:.4f} -> {row['ssim']:.4f}")
    rgb=[Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)) for im in images]
    # Identical center detail in all panels; image selection is by delta PSNR.
    w,h=rgb[0].size
    for i,(im,label) in enumerate(zip(rgb,["Rainy input","DeRaindrop","Clean reference"])):
        x=i*360
        draw.text((x+6,27),label)
        overview=im.copy()
        overview.thumbnail((356,236))
        canvas.paste(overview,(x,48))
        box=(w//2-100,h//2-65,w//2+100,h//2+65)
        canvas.paste(im.crop(box).resize((356,231),Image.Resampling.NEAREST),(x,290))
    canvas.save(path)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("author",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    root=args.author.resolve()
    out=args.out.resolve()
    out.mkdir(exist_ok=True,parents=True)
    archive_sha=sha(root/"test_a.zip")
    weight_sha=sha(root/"weights/gen.pkl")
    assert weight_sha=="d3a33a82b6bad049d414833213abaf5ee45c9db168ed7bb9d105615dcf30587d"
    assert archive_sha=="349cdf0c87987c83185e63c29bfa4cd7a9736f583f13a6905178f781410f421a"
    os.chdir(root)
    sys.path.insert(0,str(root))
    # Legacy import names, uint8 luminance inputs, default metric parameters.
    skimage.measure.compare_psnr=peak_signal_noise_ratio
    skimage.measure.compare_ssim=structural_similarity
    import metrics
    calc_psnr,calc_ssim=metrics.calc_psnr,metrics.calc_ssim
    files=sorted((root/"test_a/data").glob("*.png"))
    refs=sorted((root/"test_a/gt").glob("*.png"))
    assert len(files)==len(refs)==58
    assert all(a.stem.split("_")[0]==b.stem.split("_")[0] for a,b in zip(files,refs))
    rows=[]
    extremes={}
    def capture(restored,truth):
        i=len(rows)
        wet=cv2.imread(str(files[i]))[:truth.shape[0],:truth.shape[1]]
        psnr=float(calc_psnr(restored,truth))
        row=dict(id=files[i].stem,input_psnr=float(calc_psnr(wet,truth)),input_ssim=float(calc_ssim(wet,truth)),
                 psnr=psnr,ssim=float(calc_ssim(restored,truth)))
        row["gain"]=psnr-row["input_psnr"]
        rows.append(row)
        for key,sign in (("best",1),("worst",-1)):
            if key not in extremes or sign*row["gain"]>sign*extremes[key]["gain"]:
                extremes[key]=row
                panel(out/(key+".png"),row["id"],(wet,restored,truth),row)
        if (i+1)%10==0:
            print(i+1,"/58",file=sys.stderr,flush=True)
        return psnr
    metrics.calc_psnr=capture
    sys.argv=["predict.py","--mode","test","--input_dir","./test_a/data/","--gt_dir","./test_a/gt/"]
    log=io.StringIO()
    with torch.no_grad(),contextlib.redirect_stdout(log):
        runpy.run_path(str(root/"predict.py"),run_name="__main__")
    (out/"author_stdout.txt").write_text(log.getvalue(),encoding="utf8")
    assert len(rows)==58
    means={k:float(np.mean([r[k] for r in rows])) for k in ("input_psnr","input_ssim","psnr","ssim")}
    assert f"{means['psnr']:.4f} and SSIM is {means['ssim']:.4f}" in log.getvalue().splitlines()[-1]
    result=dict(source="a52440ded1c30c7755a338ffeb6945bdac2297e4",weights_sha256=weight_sha,test_archive_sha256=archive_sha,
                source_sha256={k:sha(root/k) for k in ("predict.py","metrics.py","models/generator.py")},
                torch=torch.__version__,skimage=skimage.__version__,device=torch.cuda.get_device_name(),
                means=means,psnr_wins=sum(r["gain"]>0 for r in rows),ssim_wins=sum(r["ssim"]>r["input_ssim"] for r in rows),
                extremes=extremes,records=rows)
    (out/"results.json").write_text(json.dumps(result,indent=2))
    print(means,extremes,result["psnr_wins"],result["ssim_wins"])


if __name__=="__main__":
    main()
