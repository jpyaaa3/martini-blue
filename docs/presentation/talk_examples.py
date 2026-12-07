from zed_four import ROOT,ART,cases,read
import numpy as np,cv2,json
from PIL import Image
dest=ROOT/'logs/runs/zed2-talk-crops'
dest.mkdir(exist_ok=True)
best={}
def err(im,gt):
    y=cv2.cvtColor(im,cv2.COLOR_RGB2YCrCb)[:,:,0].astype(float)
    return (y-gt)**2
for s,k,l,r,g in cases('test'):
    a,clean=read(l),read(g)
    gt=cv2.cvtColor(clean,cv2.COLOR_RGB2YCrCb)[:,:,0].astype(float)
    e=err(a,gt)
    for method,d in [('yam',ROOT/'artifacts/runs/zed2-cuda-yam-v1'),('fusion',ROOT/'artifacts/runs/zed2-libsgm-v1'),('gan',ART),('idt',ART)]:
        im=read(d/s/k/(method+'.png'))
        er=err(im,gt)
        for yy in range(0,336-96+1,48):
            for xx in range(0,624-144+1,72):
                roi=np.s_[yy:yy+96,xx:xx+144]
                delta=float(e[roi].mean()-er[roi].mean())
                for label,sign in [('gain',1),('loss',-1)]:
                    key=method+'_'+label
                    if key not in best or sign*delta>sign*best[key]['delta']:
                        best[key]=dict(scene=s,case=k,x=xx,y=yy,delta=delta,db=float(10*np.log10(max(e[roi].mean(),.0001)/max(er[roi].mean(),.0001))))
                        for name,v in [('wet',a),('out',im),('ref',clean)]:
                            Image.fromarray(v[roi]).save(dest/(key+'_'+name+'.png'))
(dest/'examples.json').write_text(json.dumps(best,indent=2))
print(best)
