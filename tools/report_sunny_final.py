"""Rebuild the team report from the bounded six-scene run, without model inference."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/"logs/runs/sunny-final-six-v1"
LINK="../logs/runs/sunny-final-six-v1"
NAMES={"input":"무보정","gan":"DeRaindrop","half":"반반","yam":"야마시타","fusion":"컨텍스트 퓨전"}


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def counts(boxes):
    return ", ".join(f"{k} {v}" for k,v in sorted(Counter(boxes).items())) or "없음"


def pictures(cfg,rows,down):
    from PIL import Image, ImageDraw, ImageFont
    def rgb(path,digest=None):
        if digest:
            assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
        with Image.open(path) as im:
            return im.convert("RGB")
    def mono(fid,c,name):
        folder=ROOT/"artifacts/runs/sunny-water-matrix-mono-v1/frames/test"/fid/c
        return rgb(folder/name,read(folder/"mono.json")["files"][name])
    fid=cfg["frames"]["test"][3]
    c=cfg["conditions"][6]
    scored=next(r for r in rows if r["frame"]==fid and r["condition"]==c)
    tiles=[mono(fid,"clean","input.png"),mono(fid,"clean","right.png"),mono(fid,c,"input.png"),
           mono(fid,c,"right.png"),rgb(RUN/"figure-aligned.png"),rgb(RUN/"figure-fusion.png",scored["files"]["fusion"])]
    calib=ROOT/"data/DrivingStereo/Sunny/calibration"/(fid.split("_")[0]+".txt")
    projections={k:list(map(float,v.split())) for k,v in (s.split(":",1) for s in calib.read_text().splitlines() if ":" in s) if k in ("P_rect_101","P_rect_103")}
    left_edge=math.ceil((projections["P_rect_101"][3]-projections["P_rect_103"][3])/20)
    try:
        font=ImageFont.truetype("DejaVuSans.ttf",19)
    except OSError:
        font=ImageFont.load_default(size=19)
    canvas=Image.new("RGB",(1280,3*322),"#182831")
    draw=ImageDraw.Draw(canvas)
    for i,(im,lab) in enumerate(zip(tiles,("Clean left","Clean right","Wet left","Wet right","Aligned right | 20 m overlap","Restored left | context fusion"))):
        tile=im.resize((640,292),Image.Resampling.LANCZOS)
        if i>=4:
            ImageDraw.Draw(tile).rectangle((round(left_edge*640/im.width),0,639,291),outline="#ff3b30",width=2)
        x,y=(i%2)*640,(i//2)*322
        draw.text((x+7,y+3),lab,font=font,fill="white")
        canvas.paste(tile,(x,y+30))
    canvas.save(RUN/"stereo-c07.jpg",quality=94)
    examples=Image.new("RGB",(4*278,2*187),"#182831")
    draw=ImageDraw.Draw(examples)
    for i,fid in enumerate(cfg["frames"]["test"][:2]):
        c=cfg["conditions"][7]
        variants={r["method"]:r for r in down["records"] if r["frame"]==fid and r["condition"]==c}
        unique=set(variants["gan" if i==0 else "fusion"]["recovered"])-set(variants["fusion" if i==0 else "gan"]["recovered"])
        j=min(unique)
        box=variants["input"]["reference"][j]
        x0,y0,x1,y1=box["xy"]
        cx,cy=(x0+x1)/2,(y0+y1)/2
        span=max(148.,(x1-x0)*1.65,(y1-y0)*2.8)
        ww,hh=min(1756,round(span)),min(800,round(span*152/276))
        x,y=min(1756-ww,max(0,round(cx-ww/2))),min(800-hh,max(0,round(cy-hh/2)))
        lookup=next(r for r in rows if r["frame"]==fid and r["condition"]==c)
        pics=[mono(fid,"clean","input.png"),mono(fid,c,"input.png"),mono(fid,c,"gan.png"),
              rgb(RUN/f"object-fusion-{i}.png",lookup["files"]["fusion"])]
        for k,(im,name) in enumerate(zip(pics,("Clean","input","gan","fusion"))):
            crop=im.crop((x,y,x+ww,y+hh)).resize((276,152),Image.Resampling.LANCZOS)
            present=name=="Clean" or j in variants[name]["kept"]
            color="#54efad" if present else "#ff716b"
            coords=((x0-x)*276/ww,(y0-y)*152/hh,(x1-x)*276/ww,(y1-y)*152/hh)
            ImageDraw.Draw(crop).rectangle(coords,outline=color,width=2)
            draw.text((k*278+4,i*187+4),f"{name}: {box['cls']} {'found' if present else 'missed'}",font=font,fill=color)
            examples.paste(crop,(k*278,i*187+31))
    examples.save(RUN/"downstream-objects.jpg",quality=94)


def main():
    cfg=read(ROOT/"configs/sunny_water_matrix_v1.json")
    frames,conditions=cfg["frames"]["test"],cfg["conditions"]
    down=read(RUN/"downstream.json")
    rows=read(RUN/"matrix.json")
    assert len(rows)==48 and {(r["frame"],r["condition"]) for r in rows}=={(f,c) for f in frames for c in conditions}
    assert all(set(r["scores"])==set(NAMES) for r in rows)
    soft=[conditions[3],conditions[7]]
    records=down["records"]
    assert len(records)==36 and {(r["frame"],r["condition"],r["method"]) for r in records}=={
        (f,c,m) for f in frames for c in soft for m in ("input","gan","fusion")}
    report=["# Sunny 6장면 최종 비교","",
            "컨텍스트 퓨전은 48개 입력 모두에서 기본 DeRaindrop보다 물방울 안과 화면 전체 오차가 작았다. 무보정 대비 전체 화면을 개선한 경우는 22/48이었고 평균 차이는 RGB 0.006이었다. 큰 흐린 물방울에서 두 복원법의 YOLO 기준 박스 유지 수는 같았다. 이 서버에서 퓨전 한 장의 중앙값은 8.52초, GAN은 0.329초였다.", "",
            "같은 주행에서 미리 고른 평가 장면 6개에 좌우 독립 합성 물방울을 적용했다. 단안은 오염된 왼쪽, 스테레오는 같은 왼쪽과 오른쪽을 받았다. 세 스테레오 방법은 오른쪽 아래 1.5px 보정과 SPS 정렬을 공유했다. 정답 마스크와 깨끗한 왼쪽은 복원 후 채점에 사용했다.",
            "", "## 1. 큰 흐린 물방울에서 검출과 윤곽", "",
            "깨끗한 영상에서 같은 YOLOX-S가 검출한 박스를 기준으로 같은 클래스·IoU 0.5 이상을 일대일 대응했다. 새 박스는 깨끗한 검출에서 대응을 찾지 못한 박스다. 같은 기준 객체가 5%와 15%에서 한 번씩 등장한다.", "",
            "| 면적 | 방법 | 기준 박스 유지 | 무보정에서 회복 | 무보정에서 추가 누락 | 신규 박스 | 원래 선 보존 | 내부 단절 선분 | 가짜 테두리 px |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for cond in [*soft,None]:
        for m in ("input","gan","fusion"):
            rs=[r for r in records if r["method"]==m and (cond is None or r["condition"]==cond)]
            lines=[r["lines"] for r in rs]
            keep=mean(1-x["lost"]/x["reference"] for x in lines)
            label={soft[0]:"5%",soft[1]:"15%",None:"전체"}[cond]
            report.append(f"| {label} | {NAMES[m]} | {sum(len(x['kept']) for x in rs)}/{sum(len(x['reference']) for x in rs)} | {sum(len(x['recovered']) for x in rs)} | {sum(len(x['lost']) for x in rs)} | {sum(len(x['new']) for x in rs)} | {keep:.1%} | {sum(x['broken'] for x in lines)}/{sum(x['segments'] for x in lines)} | {sum(x['rim'] for x in lines):,} |")
    for m in ("gan","fusion"):
        rs=[r for r in records if r["method"]==m]
        recovered=counts(r["reference"][i]["cls"] for r in rs for i in r["recovered"])
        lost=counts(r["reference"][i]["cls"] for r in rs for i in r["lost"])
        report+=["",f"{NAMES[m]}가 무보정에서 되찾은 기준 객체는 {recovered}, 새로 놓친 기준 객체는 {lost}였다. 새 박스의 클래스는 {counts(c for r in rs for c in r['new'])}였다."]
    def object_ids(m,k):
        return {(r["frame"],r["condition"],i) for r in records if r["method"]==m for i in r[k]}
    common=object_ids("gan","recovered")&object_ids("fusion","recovered")
    report+=["",f"같은 장면·조건에서 두 복원법이 공통으로 되찾은 기준 객체는 {len(common)}건이었다. 전체 선 보존율은 장면·조건별 비율의 평균이며, 단절 수와 테두리 길이는 합계다.",
             "", "깨끗한 사진에서 미리 표시한 도로 도색과 물체 윤곽도 따로 살폈다. 아래는 각 기준선에서 1px 간격으로 표본을 두고 2px·12° 이내의 선분이 남은 비율이다. 각 기준선과 두 오염 조건에 같은 가중치를 주었다.",
             "", "| 깨끗한 기준선 | 개수 | 무보정 | GAN | 퓨전 |","|---|---:|---:|---:|---:|"]
    for cat,label in (("paint","도로 도색"),("vehicle","차량 윤곽"),("road_edge","돌턱과 차도 경계"),("roadside","도로 주변 물체")):
        n=sum(x["category"]==cat for x in down["anchors"])
        vals=[]
        for m in ("input","gan","fusion"):
            tracks=[t for r in records if r["method"]==m for t in r["traces"] if t["category"]==cat]
            assert len(tracks)==n*2
            vals.append(f"{mean(t['kept']/t['points'] for t in tracks):.1%}" if tracks else "해당 없음")
        report.append(f"| {label} | {n} | "+" | ".join(vals)+" |")
    report+=["",f"기준선 {len(down['anchors'])}개는 사진에서 지정한 국소 사례다. [검출 박스·선분·윤곽 원자료]({LINK}/downstream.json)",
             "", "아래 두 행은 기준 객체를 무보정에서 놓쳤다가 각각 GAN만, 퓨전만 되찾은 15% 사례다. 같은 기준 박스를 모든 확대에 표시했다. 초록색은 대응 검출이 있는 위치, 빨간색은 놓친 위치다.", "",f"![GAN과 퓨전이 서로 다른 물체를 되찾은 사례]({LINK}/downstream-objects.jpg)",
             "", "## 2. 물방울 8조건의 복원", "",
             "단위는 8비트 RGB MAE다. 오염부 이득은 무보정에서 줄인 오차, 정상부 손해는 무보정보다 더한 오차, 화면 순이득은 전체 화면에서 줄인 오차다. 장면과 조건에 같은 가중치를 주었다.",
             "", "| 방법 | 물방울 안 오차 | 정상부 손해 | 전체 오차 | 오염부 이득 | 전체 순이득 | 전체에서 무보정을 이긴 수 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for m in NAMES:
        rs=[r["scores"][m] for r in rows]
        for x in rs:
            n=x["wet_pixels"]+x["dry_pixels"]
            assert abs(x["net_gain"]-(x["wet_pixels"]*x["inside_gain"]-x["dry_pixels"]*x["outside_damage"])/n)<1e-9
        inside=mean(x["output_abs_error_sum"]["inside"]/(3*x["wet_pixels"]) for x in rs)
        report.append(f"| {NAMES[m]} | {inside:.2f} | {mean(x['outside_damage'] for x in rs):.2f} | {mean(x['output_full_mae'] for x in rs):.2f} | {mean(x['inside_gain'] for x in rs):+.2f} | {mean(x['net_gain'] for x in rs):+.2f} | {sum(x['net_gain']>0 for x in rs)}/48 |")
    report+=["","다섯 방법의 수치는 조건별 전체 화면 MAE다. 퓨전 대 GAN의 승무패는 반올림 전 RGB 정수 오차 합으로 판정했다. 끝 열은 무보정과 퓨전을 직접 비교한다.","",
             "| 면적·크기·윤곽 | 무보정 | GAN | 반반 | 야마시타 | 퓨전 | 물방울 안 승/무/패 | 전체 승/무/패 | 퓨전이 무보정을 이긴 수(전체) |","|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for c in conditions:
        rs=[r["scores"] for r in rows if r["condition"]==c]
        scores=[f"{mean(x[m]['output_full_mae'] for x in rs):.2f}" for m in NAMES]
        wins=[]
        for field in ("inside","whole"):
            deltas=[]
            for x in rs:
                g,f=[x[m]["output_abs_error_sum"] for m in ("gan","fusion")]
                deltas.append(g["inside"]-f["inside"] if field=="inside" else sum(g.values())-sum(f.values()))
            wins.append("/".join(str(v) for v in (sum(d>0 for d in deltas),deltas.count(0),sum(d<0 for d in deltas))))
        label=("5%" if "05pct" in c else "15%")+" · "+("작고 많음" if "small" in c else "크고 적음")+" · "+("선명" if "sharp" in c else "흐림")
        report.append("| "+label+" | "+" | ".join(scores+wins+[f"{sum(x['fusion']['net_gain']>0 for x in rs)}/6"])+" |")
    base=mean(r["scores"]["input"]["output_full_mae"] for r in rows)
    fusion=mean(r["scores"]["fusion"]["output_full_mae"] for r in rows)
    report+=["",f"무보정과 퓨전의 전체 오차 평균을 소수 다섯 자리까지 보면 각각 {base:.5f}, {fusion:.5f}다. 퓨전은 물방울 안의 오차를 줄였고 정상부에도 오차를 더했다. 두 효과를 각 화면의 실제 면적으로 가중한 전체 개선폭은 {base-fusion:.5f}였다."]
    report+=["",f"[48개 입력·240개 방법별 점수와 출력 해시]({LINK}/matrix.json)", "",
             "평가 분할 네 번째 장면의 C07이다. 마지막 줄의 빨간 외곽은 20m 기준 공통 시야다.","",f"![고정 C07 스테레오 2열 3행]({LINK}/stereo-c07.jpg)",
             "", "## 3. 원본 해상도 한 장의 복원 비용", "",
             "같은 서버의 Xeon Gold 5218R에서 CPU는 한 논리 코어에 고정했다. GAN은 RTX A6000 한 장을 사용했다. 1756×800, 배치 1, 방법마다 새 프로세스에서 C07 한 장을 워밍업한 뒤 동일한 세 장을 순차 측정했다. 정렬·SPS 임시 PNG·GPU 전송과 동기화는 복원 시간에 포함한다. 외부 데이터 로딩, 채점, 결과 보관은 타이머 밖이다.",
             "", "| 방법 | 중앙값 ms | p95 ms | 프로세스 트리 RAM MiB | SPS 최대 RSS MiB | CUDA 할당 / 예약 MiB |","|---|---:|---:|---:|---:|---:|"]
    for m in NAMES:
        cost=read(RUN/("cost-"+m+".json"))
        rs=cost["rows"]
        assert [r["frame"] for r in rs]==[frames[0],frames[3],frames[5]] and len(cost["affinity"])==1
        t=sorted(r["ms"] for r in rs)
        report.append(f"| {NAMES[m]} | {median(t):.3f} | {t[1]*.1+t[2]*.9:.3f} | {max(r['sampled_tree_peak_mib'] for r in rs):.1f} | {max(r['sps_peak_mib'] for r in rs):.1f} | {max(r['cuda_peak_mib'] for r in rs):.1f} / {max(r['cuda_reserved_mib'] for r in rs):.1f} |")
    gan=read(RUN/"cost-gan.json")["rows"]
    report+=["",f"RAM은 25ms 간격으로 같은 시각의 부모·자식 RSS를 합한 최대 관측값이므로 짧은 피크를 놓치거나 공유 페이지를 중복 셀 수 있다. SPS의 별도 고수위 RSS와 PyTorch CUDA 할당·예약 최고치를 함께 표시했다. 무보정은 입력 배열을 그대로 반환하는 비용이다. p95는 3회의 선형 보간값이다. 서버 GPU의 GAN 시간 검증 출력과 보관된 채점 PNG의 최대 채널 차이는 {max(x['max_difference'] for x in gan)}/255였다.",
             "", "방법별 비용 원자료 "+" · ".join(f"[{NAMES[m]}]({LINK}/cost-{m}.json)" for m in NAMES),
             "", "결과의 적용 범위는 한 주행의 6장면과 합성 물방울 8조건이다. 같은 장면의 변형은 서로 연관된다. 객체·윤곽 측정은 큰 흐린 물방울 2조건에 해당한다."]
    pictures(cfg,rows,down)
    (ROOT/"docs/SUNNY_FINAL_EVALUATION.md").write_text("\n".join(report)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
