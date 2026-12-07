from pathlib import Path
import tarfile
from PIL import Image
exec(Path("zed_method_oracles.py").read_text().split("from time import perf_counter_ns")[0])
out=ROOT/"artifacts/runs/zed2-gff106-v1"
inputs=out/"inputs"
rows=cases("test")
assert len(rows)==106 and len(set(a[0] for a in rows))==16
for s,k,lp,rp,gp in rows:
    a,b,c,cr=map(read,(lp,rp,gp,gp.parent/"000_1.png"))
    folder=inputs/(s+"_"+k)
    folder.mkdir(parents=True,exist_ok=True)
    shifted=cv2.warpAffine(b,shift,(w,h),borderMode=cv2.BORDER_REFLECT_101)
    Image.fromarray(a).save(folder/"left.png")
    Image.fromarray(c).save(folder/"ref.png")
    for name,(u,z) in {"wet":(a,b),"clean":(c,cr)}.items():
        mapping,valid=geometry(u,z)
        donor=cv2.remap(shifted,mapping,y,cv2.INTER_LINEAR)
        donor[~valid]=a[~valid]
        Image.fromarray(donor).save(folder/(name+".png"))
        Image.fromarray(valid.astype(np.uint8)*255).save(folder/(name+"_valid.png"))
with tarfile.open(out/"inputs.tar","w") as tar:tar.add(inputs,arcname="inputs")
print("prepared",len(rows),flush=True)
