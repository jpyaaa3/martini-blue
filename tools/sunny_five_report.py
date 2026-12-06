"""Compute macro means and pooled counts from the five-method test matrix."""
from collections import defaultdict
from statistics import mean
from sunny_five_eval import CFG, METHODS, OUT, frames, read_json, write_json


def main():
    grouped=defaultdict(list)
    for row in frames():
        for cond in CFG["conditions"]:
            fid=row["frame_id"]
            name=f"{fid}.{cond}.json"
            base=read_json(OUT/"cells"/name)
            s=base["scores"]
            for m in ("idt","clarity"):
                v=read_json(OUT/m/name)
                assert v["frame"]==fid and v["condition"]==cond and v["reference"]==base["reference"]
                s[m]=v["scores"][m]
            assert set(s)==set(METHODS)
            for m in METHODS:
                v=s[m]
                l=v["lines"]
                ref=len(base["reference"])
                kept=set(v["kept"])
                orig=set(s["input"]["kept"])
                grouped[cond,m].append(dict(ref=ref,kept=len(kept),new=len(v["new"]),
                    recovered=len(kept-orig),lost_after=len(orig-kept),
                    reference=l["reference"],line_kept=l["reference"]-l["lost"],
                    broken=l["broken"],segments=l["segments"],rim=l["rim"],
                    psnr=v["psnr"],ssim=v["ssim"]))
    summary=[]
    for (c,m),rs in grouped.items():
        assert len(rs)==402
        totals={k:sum(r[k] for r in rs) for k in rs[0] if k not in ("psnr","ssim")}
        v=dict(condition=c,method=m,n=len(rs),sums=totals)
        for key,num,den in [("boxes","kept","ref"),("lines","line_kept","reference"),("break_rate","broken","segments")]:
            valid=[r[num]/r[den] for r in rs if r[den]]
            v[key]=mean(valid) if valid else None
            v[key+"_valid"]=len(valid)
        for key in ("new","rim","ssim"):
            v[key]=mean(r[key] for r in rs)
        finite=[r["psnr"] for r in rs if r["psnr"] is not None]
        v["psnr_finite"]=mean(finite) if finite else None
        v["psnr_inf"]=len(rs)-len(finite)
        summary.append(v)
    assert len(summary)==48
    write_json(OUT/"summary.json",summary)
    table=["# Sunny 평가 402쌍 · 5방법과 무보정","",
           "행마다 402장면. 유지율·단절률은 분모가 있는 장면별 비율의 평균. 신규 박스와 림 픽셀은 장당 평균. PSNR은 유한값 평균이며 무한대 건수를 별도 표기.",
           "", "|조건|방법|기준 물체 유지 % ↑|신규 박스 ↓|원래 선 보존 % ↑|단절 % ↓|가짜 림 px ↓|Y-PSNR dB ↑|∞ 건|Y-SSIM ↑|",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for v in summary:
        table.append(f"|{v['condition']}|{v['method']}|{100*v['boxes']:.2f}|{v['new']:.3f}|{100*v['lines']:.2f}|{100*v['break_rate']:.2f}|{v['rim']:.1f}|{v['psnr_finite']:.3f}|{v['psnr_inf']}|{v['ssim']:.5f}|")
    (OUT/"report.md").write_text("\n".join(table)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
