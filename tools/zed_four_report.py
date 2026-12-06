import json
from statistics import mean
from zed_four import METHODS, OUT, cases, write

records=[json.loads(p.read_text()) for p in sorted((OUT/'scores').glob('*.json'))]
assert len(records)==106
assert {(z['scene'],z['case']) for z in records}=={(s,k) for s,k,*_ in cases('test')}
labels=dict(input='무보정',yam='야마시타',fusion='퓨전',gan='DeRaindrop',idt='IDT')

def summarize(group):
    result={}
    for m in METHODS:
        vals=[z['scores'][m] for z in group]
        ref=sum(z['ref'] for z in vals)
        kept=sum(z['kept'] for z in vals)
        result[m]=dict(ref=ref,kept=kept,new=sum(z['new'] for z in vals),
            lines=100*mean(z['line_kept']/z['line_ref'] for z in vals),
            psnr=mean(z['psnr'] for z in vals),ssim=mean(z['ssim'] for z in vals))
    return result

scenes={s:[z for z in records if z['scene']==s] for s in sorted({z['scene'] for z in records})}
res={s:summarize(g) for s,g in scenes.items()}
write('summary.json',dict(counts={s:len(g) for s,g in scenes.items()},all=summarize(records),scenes=res))
lines=['# ZED 2 실제 물방울 · 테스트 16장면 106쌍','',
       '검증 13장면 89쌍. 깨끗한 좌우 대응점의 장면별 중앙값으로 오른쪽을 위로 1.13956px 이동. 테스트 결과를 보기 전에 고정. 모든 방법은 배포 영상 크기로 동일한 왼쪽 정답과 대조.',
       '', 'YOLO는 깨끗한 왼쪽 YOLOX 기준 박스와의 일관성이다. 유지/기준 및 출력에만 생긴 신규 박스는 합계. 같은 장면의 정답이 오염 촬영마다 반복된다. 기준 박스가 없으면 유지율은 정의되지 않는다. 선 보존율은 기준 영상의 LSD 선 픽셀 중 남은 비율. PSNR과 SSIM은 전체 화면 휘도 Y. 선과 화질은 촬영 건별 평균.','']
for s,g in [('전체',records),*scenes.items()]:
    lines.extend([f'## {s} · {len(g)}쌍','','|방법|YOLO 유지/기준|신규 박스|원래 선 보존율|Y-PSNR dB|Y-SSIM|','|---|---:|---:|---:|---:|---:|'])
    for m,v in summarize(g).items():
        lines.append(f"|{labels[m]}|{v['kept']}/{v['ref']}|{v['new']}|{v['lines']:.2f}%|{v['psnr']:.2f}|{v['ssim']:.4f}|")
    lines.append('')
(OUT/'report.md').write_text('\n'.join(lines),encoding='utf-8')
print(summarize(records))
