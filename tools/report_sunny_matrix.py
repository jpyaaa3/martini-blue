"""Regenerate the Korean team comparison from completed, checksum-linked scoring runs."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, median

ROOT=Path(__file__).resolve().parents[1]
RUNS=ROOT/"logs/runs"
NAMES={"input":"무보정","gan":"기본 DeRaindrop","half":"SPS 반반","yam":"SPS 야마시타","fusion":"SPS 컨텍스트"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def published(run,name):
    record=read(RUNS/run/"record.json")
    if record["status"]!="success" or record["exit_code"]!=0:
        raise ValueError(f"Incomplete source run: {run}")
    return read(RUNS/run/name)


def saved_with_mask(r):
    channels=3*(r["wet_pixels"]+r["dry_pixels"])
    return (r["input_abs_error_sum"]["inside"]-r["output_abs_error_sum"]["inside"])/channels


def mask_summary(rows):
    masked=[saved_with_mask(r) for r in rows]
    return dict(n=len(rows),net=mean(r["net_gain"] for r in rows),mask_gated_net=mean(masked),
                mask_gated_wins=sum(v>0 for v in masked),mask_gated_ties=sum(v==0 for v in masked))


def pct(value):
    return "해당 없음" if value is None else f"{value*100:.1f}%"


def fmt(value,precision=2):
    return "해당 없음" if value is None else f"{value:+.{precision}f}"


def average(numbers):
    valid=[x for x in numbers if x is not None]
    return mean(valid) if valid else None


def existing_controls(cfg, c07):
    original = read(RUNS/"deraindrop-author-test-a-v1/results.json")
    sunny = read(RUNS/"sunny-derain-author-metrics-dev3-v1/summary.json")["mean"]
    yolo = read(RUNS/"sunny-yolo-lines-dev3-v1/results.json")
    if (original["weights_sha256"] != cfg["sources"]["gan_weights"] or
            yolo["weights_sha256"] != cfg["sources"]["yolo_weights"]):
        raise ValueError("Control weights differ from the comparison")
    records = yolo["records"]
    assert {(r["frame"], r["condition"]) for r in records} == {
        (fid, condition) for fid in cfg["frames"]["dev"] for condition in cfg["conditions"]}
    author = original["means"]
    lines = ["", "## 원 논문과 Sunny에서 같은 가중치를 썼을 때", "",
             "| 자료 | 무보정 Y-PSNR / SSIM | DeRaindrop Y-PSNR / SSIM | 출력 저장 방식 |",
             "|---|---:|---:|---|",
             f"| 저자 Test A {len(original['records'])}장 | {author['input_psnr']:.2f} / {author['input_ssim']:.4f} | {author['psnr']:.2f} / {author['ssim']:.4f} | 저자 predict.py |"]
    for key, label in (("author", "저자 predict.py"), ("team_round_clip", "팀 반올림·클리핑")):
        lines.append(f"| Sunny 개발 3장면 × 8조건 | {sunny['input']['psnr']:.2f} / {sunny['input']['ssim']:.4f} | {sunny[key]['psnr']:.2f} / {sunny[key]['ssim']:.4f} | {label} |")
    lines += ["", "두 자료 모두 저자 metrics.py의 전체 화면 휘도 지표를 사용했다. [저자 자료 측정](../logs/runs/deraindrop-author-test-a-v1/results.json) · [Sunny 조건별 측정](../logs/runs/sunny-derain-author-metrics-dev3-v1/summary.json)"]
    pilot = ["", "## 파일럿 성적표", "",
             "Sunny 개발 3쌍의 좌우에 약 15% 면적의 크고 선명한 물방울을 서로 다르게 얹었다(C07). 다섯 방법은 같은 오염된 왼쪽 사진을 받았다. 스테레오 세 방법은 오른쪽을 아래로 1.5px 옮겨 SPS로 정렬한 결과를 공유했다. 정답 마스크는 채점에만 사용했다.", "",
             "무보정과 비교한 8비트 RGB 오차다. 안쪽 이득은 물방울 안에서 줄인 오차, 바깥 손해는 깨끗했던 곳에 더한 오차, 화면 순이득은 전체에서 줄인 오차다. 각 열은 세 장면에 같은 가중치를 준 값이다. 검출 기준은 깨끗한 왼쪽에서 같은 YOLO가 잡은 박스다. 단절과 물방울 테두리는 세 장면 합계다.", "",
             "| 방법 | 안쪽 이득 ↑ | 바깥 손해 ↓ | 화면 순이득 ↑ | 기준 박스 유지 | 신규 박스 | 원래 선 보존 | 중간 단절 선분 | 가짜 테두리 px |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    ref_boxes = sum(len(r["clean_boxes"]) for r in records if r["condition"] == c07["condition"])
    for method, label in NAMES.items():
        key = method if method in ("input","gan") else "dirty-" + method
        subset = [r for r in c07["records"] if r["method"] == key]
        assert len(subset) == len(cfg["frames"]["dev"])
        stats = c07["summary"]["methods"][key]
        pilot.append(f"| {label} | {fmt(stats['inside_gain'])} | {fmt(stats['outside_damage'])} | {fmt(stats['net_gain'])} | {sum(r['yolo_kept'] for r in subset)}/{ref_boxes} | {sum(r['yolo_new'] for r in subset)} | {pct(stats['line_retention_macro'])} | {sum(r['broken'] for r in subset)} | {sum(r['rim'] for r in subset):,} |")
    pilot += ["", "반반은 물방울 안의 오차를 가장 많이 줄였고 정상부까지 바꾸면서 화면 전체의 오차가 커졌다. 컨텍스트 퓨전은 세 장면 모두에서 전체 오차를 줄였다. 무보정에서 놓친 앞차가 다시 검출됐고 물방울을 따라 생긴 선도 줄었다. 원래 선의 보존율은 떨어졌고 중간이 끊긴 선분은 늘었다. [첫 장면 앞차 확대](../logs/runs/sunny-c07-head-to-head-v1/first-car.png) · [재채점 원자료](../logs/runs/sunny-eval-protocol-c07-v21/results.json) · [설정과 팀 로그](TEAM_LOG.md)",
              "", "두 번째 장면이다. 위부터 깨끗한 좌우, 오염된 좌우, 정렬한 오른쪽과 컨텍스트 퓨전으로 복원한 왼쪽이다. 마지막 줄의 빨간 선은 20m 깊이에서 두 카메라 시야가 겹치는 범위다.", "",
              "![두 번째 Sunny 장면의 스테레오 복원](../logs/runs/sunny-c07-head-to-head-v1/second-stereo.jpg)"]
    return pilot, lines


def optional_result(run):
    folder = RUNS / run
    if not (folder/"results.json").is_file() or not (folder/"record.json").is_file():
        return None
    if read(folder/"record.json")["status"] != "success":
        return None
    return published(run, "results.json")


def additional_measurements(cfg, config_hash):
    lines = []
    sparse = optional_result("sunny-water-matrix-sparse-donor-v1")
    if sparse:
        assert sparse["config_sha256"] == config_hash and len(sparse["records"]) == 306
        lines += ["", "## 정답 시차가 있는 위치에서 오른쪽 눈을 썼을 때", "",
                  "평가 6장면 × 8조건에서 실제 시차가 제공된 픽셀만 채점했다. '대응 가능'은 왼쪽의 젖은 기준점 가운데 오른쪽 영상 안으로 투영되고 보간에 쓰이는 오른쪽 픽셀이 모두 깨끗한 비율이다. '더 가까움'은 이 후보에서 오른쪽 색이 실제 깨끗한 왼쪽 색에 더 가까운 비율이다.", "",
                  "| 오른쪽 상태 | 아래 이동 | 대응 가능 | 그중 오른쪽 색이 더 가까움 | 후보 전부 교체 시 정답 시차 영역 순이득 |",
                  "|---|---:|---:|---:|---:|"]
        for side, label in (("dirty","독립 물방울"),("clear","깨끗")):
            for dy in (0, cfg["right_down_px"]):
                row = sparse["groups"][f"test|all_wet|{side}|{dy:g}"]
                assert row["cases"] == 48
                lines.append(f"| {label} | {dy:g} px | {pct(row['eligible_fraction_of_all_gt_wet'])} | {pct(row['closer_fraction_eligible'])} | {fmt(row['net_gain'])} |")
        lines += ["", "마스크와 시차를 열어 본 사후 진단이다. 표의 순이득은 정답 시차가 있는 위치에서만 계산했다. [같은 장면 확대](../logs/runs/sunny-water-matrix-sparse-donor-v1/sparse-donors.jpg) · [시차 표본 수와 장면별 결과](../logs/runs/sunny-water-matrix-sparse-donor-v1/results.json)"]
    yolo = optional_result("sunny-water-matrix-yolo-probe-v1")
    if yolo:
        audit = yolo["audit"]
        assert audit["qualified"] and audit["config_sha256"] == config_hash and len(yolo["records"]) == 162
        lines += ["", "## 평가 분할에서 물체 검출이 어떻게 바뀌었나", "",
                  f"같은 YOLOX-S를 {audit['device']}의 OpenCL FP32로 실행했다. 기존 CPU 결과 {audit['qualifiers']}개에서 클래스와 검출 개수가 일치했다. 최대 박스 좌표 차이는 {audit['max_box_coordinate_error']:.3f}px였다.", "",
                  "| 출력 | 깨끗한 박스 유지 기회 중 일치 | 무보정에서 되찾음 | 무보정에서 새로 놓침 | 깨끗한 화면에 없던 박스 |",
                  "|---|---:|---:|---:|---:|"]
        for m in ("input","gan"):
            rows = [row for row in yolo["records"] if row["split"] == "test" and row["condition"] != "clean" and row["method"] == m]
            assert len(rows) == 48
            lines.append(f"| {NAMES[m]} | {sum(x['kept'] for x in rows)}/{sum(x['reference'] for x in rows)} | {sum(x['recovered'] for x in rows)} | {sum(x['newly_lost'] for x in rows)} | {sum(len(x['new']) for x in rows)} |")
        lines += ["", "같은 기준 박스가 여덟 오염 조건에 반복된다. 합계의 단위는 박스·조건이고, 독립 촬영 장면은 여섯 개다. [장면별 박스·GPU 검증](../logs/runs/sunny-water-matrix-yolo-probe-v1/results.json)"]
    return lines


def report_head_to_head(cells,right,method):
    def result(cell,m):
        return cell["methods"][m if m in ("input","gan") else right+"-"+m]
    rows=[result(c,method) for c in cells]
    line=[r["lines"] for r in rows]
    return dict(n=len(rows),G=average(r["inside_gain"] for r in rows),
                D=average(r["outside_damage"] for r in rows),N=mean(r["net_gain"] for r in rows),
                wins=sum(r["net_gain"]>0 for r in rows),ties=sum(r["net_gain"]==0 for r in rows),
                versus_half=mean(r["net_gain"]-result(c,"half")["net_gain"] for c,r in zip(cells,rows)),
                versus_gan=mean(r["net_gain"]-result(c,"gan")["net_gain"] for c,r in zip(cells,rows)),
                box_retention=average(r["yolo_kept"]/r["yolo_reference"] if r["yolo_reference"] else None for r in rows),
                boxes_kept=sum(r["yolo_kept"] for r in rows),boxes_ref=sum(r["yolo_reference"] for r in rows),
                boxes_new=mean(len(r["yolo_new"]) for r in rows),
                line_retention=average(1-s["lost"]/s["reference"] if s["reference"] else None for s in line),
                breaks=average(s["broken"]/s["segments"] if s["segments"] else None for s in line),
                rim=mean(s["rim"] for s in line),ssim=mean(r["ssim"] for r in rows),
                finite_psnr=average(r["psnr_db"] for r in rows),infinite_psnr=sum(r["psnr_inf"] for r in rows))


def rows_for_summary(cfg,cells):
    table={}
    for split,fids in cfg["frames"].items():
        subset=[c for c in cells if c["split"]==split]
        assert len(subset)==len(fids)*9
        for name in ["clean",*cfg["conditions"],"all_wet"]:
            group=[c for c in subset if c["condition"]==name or (name=="all_wet" and c["condition"]!="clean")]
            for right in (["clean"] if name=="clean" else ["dirty","clear"]):
                table[split,name,right]={m:report_head_to_head(group,right,m) for m in NAMES}
    return table


def example(cfg,cell,name,folder):
    import math
    import numpy as np
    from run_sunny_pair import projection_scale
    from sps_pilot import sheet
    from sunny_matrix_io import DATA,cell_dir,checked_png
    split,fid,condition=(cell[k] for k in ("split","frame","condition"))
    src=cell_dir(cfg,"mono",split,fid,condition)
    clear=cell_dir(cfg,"mono",split,fid,"clean")
    stereo=cell_dir(cfg,"stereo",split,fid,condition)/"dirty"
    def image(d,meta,fn):
        return checked_png(d/fn,read(d/meta)["files"][fn])
    ims=[image(clear,"mono.json",k) for k in ("input.png","right.png")]
    ims += [image(src,"mono.json",k) for k in ("input.png","right.png")]
    ims += [image(stereo,"stereo.json",k) for k in ("aligned.png","fusion.png")]
    edge=math.ceil(projection_scale(DATA/"calibration"/(fid.split("_")[0]+".txt"))/20)
    sheet(folder/(name+".jpg"),ims,["Clean left","Clean right","Wet left","Wet right",
          "Aligned right / 20 m overlap","Context fusion / 20 m overlap"],np.s_[:,:],edge,outline_from=4)
    return dict(frame=fid,condition=condition,net=cell["methods"]["dirty-fusion"]["net_gain"])


def full_section(cfg,summary,score,folder):
    lines=["","## 같은 왼쪽 입력의 다섯 방법","","표의 G는 물방울 안 이득, D는 정상부 손해, N은 화면 전체 순이득이다. 각각 8비트 RGB MAE 단위다. 변화는 먼저 한 장 안에서 계산하고 장면·조건을 같은 가중치로 평균했다."]
    for split,title in [("dev","개발 3장면"),("test","평가 분할 6장면")]:
        for regime,label in [("dirty","좌우 독립 오염"),("clear","오른쪽 깨끗")]:
            lines+=["",f"### {title} · {label}","",
                    "| 방법 | G | D | N | 전체 개선 장면·조건 | 반반 대비 N 차이 | YOLO 유지율 | 신규 박스/장 | 원래 선 보존율 | 끊긴 선분율 | 테두리 신규 px/장 |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
            for m,col in summary[split,"all_wet",regime].items():
                lines.append(f"| {NAMES[m]} | {fmt(col['G'])} | {fmt(col['D'])} | {fmt(col['N'])} | {col['wins']}/{col['n']} | {fmt(col['versus_half'])} | {pct(col['box_retention'])} | {col['boxes_new']:.2f} | {pct(col['line_retention'])} | {pct(col['breaks'])} | {col['rim']:.0f} |")
    lines+=["","### 평가 분할의 조건별 화면 순이득 · 좌우 독립 오염","",
            "| 조건 | DeRaindrop | 반반 | 야마시타 | 컨텍스트 |","|---|---:|---:|---:|---:|"]
    for cond in cfg["conditions"]:
        rs=summary["test",cond,"dirty"]
        lines.append("| "+cond+" | "+" | ".join(fmt(rs[m]["N"]) for m in ("gan","half","yam","fusion"))+" |")
    lines+=["","### 양쪽 모두 깨끗한 대조군","","| 방법 | 개발 전체 MAE | 평가 분할 전체 MAE |","|---|---:|---:|"]
    for m in NAMES:
        lines.append(f"| {NAMES[m]} | {summary['dev','clean','clean'][m]['D']:.2f} | {summary['test','clean','clean'][m]['D']:.2f} |")
    subset=[c for c in score["cells"] if c["split"]=="test" and c["condition"]!="clean"]
    diag=[c["diagnostics"]["dirty"] for c in subset]
    upper=mean(d["best_of_two_in_wet_saved_sum"]/d["channels"] for d in diag)
    oracle=mean(d["true_mask_donor_saved_sum"]/d["channels"] for d in diag)
    eligible=sum(d["eligible"] for d in diag)
    lines+=["","### 오른쪽 눈에서 가져올 수 있었던 정보","",
            f"좌우 정답 마스크를 채점에 열어 왼쪽 물방울 안에서 유효 시차·깨끗한 오른쪽 대응이 있었던 비율은 {pct(eligible/sum(d['left_wet'] for d in diag))}다. 그중 오른쪽 색이 실제로 깨끗한 왼쪽에 더 가까운 비율은 {pct(sum(d['donor_closer'] for d in diag)/eligible) if eligible else '해당 없음'}였다.",
            f"이 후보를 전부 오른쪽으로 교체했을 때 평균 화면 순이득은 {fmt(oracle)}다. 깨끗한 왼쪽의 픽셀 오차까지 아는 채점기가 물방울 안의 두 실제 색 중 더 가까운 것을 고른 값은 {fmt(upper)}다. 두 값은 동일한 SPS 정렬에서 계산한 사후 진단이다."]
    preset=next(c for c in subset if c["frame"]==cfg["frames"]["test"][3] and c["condition"].startswith("c07"))
    examples=[("fixed-c07",preset),("best-context",max(subset,key=lambda c:c["methods"]["dirty-fusion"]["net_gain"])),
              ("worst-context",min(subset,key=lambda c:c["methods"]["dirty-fusion"]["net_gain"]))]
    provenance={key:example(cfg,c,key,folder) for key,c in examples}
    lines+=["","가운데 순번의 고정 C07과, 화면 순이득으로 고른 컨텍스트 최댓값·최솟값 장면의 동일 배율 2열 3행 사진이다. 빨간 외곽은 20m 평면의 기하학적 공통 시야다. "+
            " · ".join(f"[{label}](../logs/runs/{folder.name}/{key}.jpg)" for (key,_),label in zip(examples,["고정 C07","최대 이득","최대 손해"]))]
    return lines,provenance


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,required=True)
    p.add_argument("--full",action="store_true")
    args=p.parse_args()
    from sunny_quiet import limit_cpu
    limit_cpu()
    cfg=read(args.config)
    rgb=published("sunny-water-matrix-rgb-v1","results.json")
    detail=published("sunny-water-matrix-mono-details-v1","results.json")
    c07=published("sunny-eval-protocol-c07-v21","results.json")
    assert rgb["config_sha256"]==detail["config_sha256"]==digest(args.config)
    folder=RUNS/"sunny-water-matrix-mono-details-v1"
    oracle={m:mask_summary([r for r in c07["records"] if r["method"]==m])
            for m in ("input","gan","dirty-half","dirty-yam","dirty-fusion","clear-half","clear-yam","clear-fusion")}
    pilot, author_controls = existing_controls(cfg,c07)
    lines=["# Sunny 물방울 복원 비교", *pilot, "", "## 단안 결과와 정상부 변화", "",
           "단안 비교는 같은 주행의 개발 3장면과 평가 분할 6장면까지 넓혔다. 평가 장면은 촬영순 6구간의 중앙에서 미리 골랐다. 오염 면적·크기 분포·선명도를 조합한 8조건을 사용했다. [고정 설정](../configs/sunny_water_matrix_v1.json) · [팀 평가 기준](EVALUATION_V2.md)", "",
           "| 범위 | 무보정 전체 MAE | 기본 DeRaindrop 전체 MAE | 오염부 이득 | 정상부 손해 | 전체 순이득 | 전체 개선 |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for split,label in (("dev","개발"),("test","평가 분할")):
        for cond,desc in (("all_wet","물방울 8조건"),("clean","양쪽 깨끗")):
            s=rgb["by_split"][split][cond]
            lines.append(f"| {label} · {desc} | {s['input_full_mae']:.2f} | {s['output_full_mae']:.2f} | {fmt(s['inside_gain'])} | {fmt(s['outside_damage'])} | {fmt(s['net_gain'])} | {s['net_wins']}/{s['cases']} |")
    far=detail["by_split"]["test"]["all_wet"]["far"]
    adjusted=detail["by_split"]["test"]["all_wet"]
    lines+=["",f"평가 분할에서 물방울 경계로부터 32px 넘게 떨어진 원래 정상 영역을 따로 봤다. 이 위치의 평균 오차는 물방울 사진을 모델에 넣었을 때 {far['wet_pass_mae']:.2f}, 같은 장면의 깨끗한 사진을 넣었을 때 {far['clean_pass_mae']:.2f}였다. 두 모델 출력끼리의 같은 위치 절대차는 {far['pass_to_pass_mae']:.2f}였다.",
           "",f"추가로 오염 입력과 모델 출력 사이 RGB 채널별 차이의 중앙값만큼 출력 색을 되돌려 보았다. 이 연산에는 오염 입력과 출력만 필요하다. 평가 분할 48조건의 평균 화면 순이득은 {fmt(adjusted['original_net'])}에서 {fmt(adjusted['adjusted_net'])}로 바뀌었고 무보정을 이긴 경우는 {adjusted['adjusted_net_wins']}/48이었다. 정식 기본 DeRaindrop 점수는 위 표의 출력을 따른다.",
           "","아래 예시는 사전에 정한 평가 분할 네 번째 장면의 C07이다. 물방울 창은 오염 입력의 원본 오차가 큰 위치, 정상 창은 물방울에서 32px 넘게 떨어진 윤곽이 뚜렷한 위치다. 숫자는 전체 128×128 창의 RGB MAE다.",
           "",f"![같은 장면 물방울과 정상 윤곽 확대](../logs/runs/{folder.name}/c07-local.jpg)",
           "","[채널 보정·거리별 원자료](../logs/runs/sunny-water-matrix-mono-details-v1/results.json) · [기본 단안 81개 결과](../logs/runs/sunny-water-matrix-rgb-v1/results.json)",
           "","## 같은 정답 마스크를 출력에 씌웠을 때","","기존 C07 개발 3장면에서 각 방법이 이미 낸 결과를 정답 왼쪽 물방울 안에서만 쓰고 바깥을 입력으로 되돌린 사후 진단이다. 내부 픽셀과 정렬은 그대로다. 마스크를 추론 전에 주는 실험은 별도다.",
           "","| 좌우 독립 오염 | 원래 화면 순이득 | 마스크 적용 후 순이득 | 마스크 적용 후 전체 개선 |","|---|---:|---:|---:|"]
    for m in ("input","gan","half","yam","fusion"):
        s=oracle[m if m in ("input","gan") else "dirty-"+m]
        lines.append(f"| {NAMES[m]} | {fmt(s['net'])} | {fmt(s['mask_gated_net'])} | {s['mask_gated_wins']}/{s['n']} |")
    test_gate=mask_summary([r for r in rgb["cells"] if r["split"]=="test" and r["condition"]!="clean"])
    lines+=["",f"같은 게이트를 기본 DeRaindrop의 평가 6장면·8조건에 적용한 평균 순이득은 {fmt(test_gate['mask_gated_net'])}, 무보정 대비 개선은 {test_gate['mask_gated_wins']}/{test_gate['n']}이었다. 마스크가 보존한 정상부와 모델이 실제로 복원한 오염부를 구분할 수 있다. [공통 C07 원본 측정](../logs/runs/sunny-eval-protocol-c07-v21/results.json)"]
    lines += author_controls
    lines += additional_measurements(cfg, digest(args.config))
    result=dict(c07_gate=oracle,test_mono_gate=test_gate,rgb_source_sha256=digest(RUNS/"sunny-water-matrix-rgb-v1/results.json"),
                c07_source_sha256=digest(RUNS/"sunny-eval-protocol-c07-v21/results.json"))
    (folder/"common-mask-gate.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    if args.full:
        score=published(cfg["runs"]["score"],"results.json")
        spectral=published(cfg["runs"]["stereo"],"index.json")
        cost=published(cfg["runs"]["cost"],"results.json")
        assert len(score["cells"])==81 and len(spectral["calls"])==153
        assert sum(len(c["methods"]) for c in score["cells"])==621
        summary=rows_for_summary(cfg,score["cells"])
        full_folder=RUNS/cfg["runs"]["score"]
        more,examples=full_section(cfg,summary,score,full_folder)
        lines+=more
        lines+=["","## 장당 시간과 메모리","","각 방법을 독립 프로세스에서 한 번 워밍업하고 같은 평가 분할 C07 세 쌍을 쟀다. 노트북 저부하 설정이 적용된 실측이다. CPU 스테레오는 WSL의 한 코어를 약 25%만 사용한다. 3회 측정 p95는 이 표본을 보간한 값이다.",
                "","| 방법 | 장당 중앙값 ms | p95 ms | Windows 작업 집합 MiB | WSL 자식 최고 RSS MiB | CUDA 최고 할당 / 예약 MiB |","|---|---:|---:|---:|---:|---:|"]
        for m,rs in cost["methods"].items():
            times=sorted(1000*r["seconds"] for r in rs)
            assert len(times)==3
            linux=max((r.get("linux_peak_rss_kib",0) for r in rs),default=0)/1024
            alloc=max(r.get("cuda_allocated_bytes",0) for r in rs)/2**20
            reserve=max(r.get("cuda_reserved_bytes",0) for r in rs)/2**20
            lines.append(f"| {NAMES[m]} | {median(times):.1f} | {times[1]*.1+times[2]*.9:.1f} | {max(r['host_peak_bytes'] for r in rs)/2**20:.1f} | {linux:.1f} | {alloc:.1f} / {reserve:.1f} |")
        failed=sum(r["status"]!="success" for r in spectral["calls"])
        lines+=["",f"SPS 입력 유지 폴백 {failed}/153회. 장치별 메모리 관측 범위는 서로 다르다. YOLO 유지율은 깨끗한 영상에서의 검출 재현성이다. 선분은 전체 화면 기하 선분이다. [방법별 장면 측정](../logs/runs/{cfg['runs']['score']}/results.json) · [독립 비용 측정](../logs/runs/{cfg['runs']['cost']}/results.json)"]
        (full_folder/"summary.json").write_text(json.dumps(dict(groups={"|".join(k):v for k,v in summary.items()},
                    examples=examples,failed_stereo_calls=failed),ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf-8")
    else:
        lines+=["","다섯 방법의 직접 비교 범위는 한 주행의 개발 3장면·C07이다. 8조건 전체의 양안 비교와 같은 자원 설정에서의 장당 비용은 후속 연구 항목이다. [팀 실행 기록](TEAM_LOG.md)"]
    (ROOT/"docs/SUNNY_WATER_COMPARISON.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
