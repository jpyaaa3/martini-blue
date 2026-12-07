import csv, json, sys, tarfile
from pathlib import Path
from statistics import mean

run=Path(__file__).resolve().parent
repo=Path(sys.argv[1])
logs=repo/"logs/runs"
def load(path):return json.loads(path.read_text(encoding="utf-8"))
def index(rows):return {(r["scene"],r["case"]):r for r in rows}
gff=index(load(run/"records.json"))
st=index(load(logs/"zed2-clean-disparity-fusion-v1/records.json"))
yam=index(load(logs/"zed2-cuda-yam-v1/records.json"))
ora=index(load(logs/"zed2-method-oracles-v1/records.json"))
with tarfile.open(logs/"zed2-four-v1/scores.tar.gz") as tar:
    old=index([json.load(tar.extractfile(m)) for m in tar if m.name.endswith(".json")])
assert set(gff)==set(st)==set(yam)==set(ora)==set(old) and len(gff)==106
methods={}
for key in sorted(gff):
    scores=old[key]["scores"]
    selections=[
        ("Input",scores["input"]),("Yamashita",yam[key]),("Pixel-wise weighted averaging",st[key]["dirty_fusion"]),
        ("Li GFF",gff[key]["wet"]),("DeRaindrop",scores["gan"]),("IDT",scores["idt"]),
        ("Weighted averaging / clean disparity",st[key]["clean_fusion"]),("Li GFF / clean disparity",gff[key]["clean"]),
        ("Yamashita / region oracle",ora[key]["yam"]),("Weighted averaging / alpha oracle",ora[key]["fusion"]),
        ("Li GFF / initial eye map oracle",gff[key]["hint"])]
    for label,m in selections:
        methods.setdefault(label,{})[key]=m
rows=[]
for label,rr in methods.items():
    vals=list(rr.values())
    assert sum(m["ref"] for m in vals)==118
    rows.append(dict(method=label,PSNR=mean(m["psnr"] for m in vals),SSIM=mean(m["ssim"] for m in vals),kept=sum(m["kept"] for m in vals),new=sum(m["new"] for m in vals),line_pct=100*mean(m["lines"] if "lines" in m else m["line_kept"]/m["line_ref"] for m in vals)))
with (run/"comparison.csv").open("w",newline="",encoding="utf-8") as f:
    writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
for m in rows:
    print("{method}: {PSNR:.3f} {SSIM:.5f} {kept}/{new} {line_pct:.3f}".format(**m))
for other in ["Input","Pixel-wise weighted averaging"]:
    for metric in ["psnr","ssim"]:
        ds=[gff[k]["wet"][metric]-methods[other][k][metric] for k in gff]
        print("Li GFF vs",other,metric, sum(x>1e-9 for x in ds),sum(abs(x)<=1e-9 for x in ds),sum(x< -1e-9 for x in ds))
