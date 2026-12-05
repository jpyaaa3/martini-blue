"""Add the public HiFST Python port and render a common comparison per frame."""
import argparse
import json
from pathlib import Path
import sys
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from assess_circle_maps import stats


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("port",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    sys.path.insert(0,str(args.port.resolve()))
    from BlurDetector import BlurDetector
    def sharp(im):
        result=BlurDetector(show_progress=False).detectBlur(im)
        assert np.isfinite(result).all()
        return result
    patch=np.random.default_rng(42).integers(0,256,(200,200),dtype=np.uint8)
    probe=sharp(np.hstack([patch,cv2.GaussianBlur(patch,(0,0),5)]))
    sharp_mean=float(probe[35:-35,35:165].mean())
    blur_mean=float(probe[35:-35,235:365].mean())
    assert sharp_mean>blur_mean
    out=args.out
    records=json.loads((out/"results.json").read_text())
    font=ImageFont.truetype("C:/Windows/Fonts/malgun.ttf",18)
    for n in range(1,4):
        sheet=Image.new("RGB",(4*416,2*224),"#16222c")
        draw=ImageDraw.Draw(sheet)
        for j,side in enumerate(("L","R")):
            stem=f"{n}-{side}"
            rgb=np.array(Image.open(out/(stem+"-input.png")).convert("RGB"))
            gt=np.array(Image.open(out/(stem+"-gt.png")))>0
            shape=np.array(Image.open(out/(stem+"-score.png")))
            raw=sharp(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY))
            risk=cv2.resize(1-raw,gt.shape[::-1],interpolation=cv2.INTER_LINEAR)
            blur=np.rint(65535*risk.clip(0,1)).astype(np.uint16)
            Image.fromarray(blur).save(out/(stem+"-blur.png"))
            records[2*(n-1)+j]["blur_ap"]=stats(blur,gt)
            for c,(im,title) in enumerate(((rgb,"오염 입력"),(shape/257,"원형 윤곽 점수"),(blur/257,"흐림 점수"),(gt*255,"정답 마스크"))):
                y=j*224
                draw.text((c*416+6,y+1),["왼쪽","오른쪽"][j]+"   "+title,font=font,fill="white")
                sheet.paste(Image.fromarray(im.astype(np.uint8)).convert("RGB").resize((416,189),Image.Resampling.LANCZOS),(c*416,y+31))
        sheet.save(out/f"pair-{n}.png")
    (out/"both.json").write_text(json.dumps(dict(probe=[sharp_mean,blur_mean],records=records),indent=2))
    print([(round(r["ap"],3),round(r["blur_ap"],3)) for r in records])


if __name__=="__main__":
    main()
