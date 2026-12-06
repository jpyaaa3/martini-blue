"""Measure clean stereo vertical residuals, de-duplicating repeated ground truths."""
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

root = Path(sys.argv[1])
cv2.setNumThreads(1)
cv2.setRNGSeed(17)
sift = cv2.SIFT_create(nfeatures=5500)
bf = cv2.BFMatcher()
seen = set()
rows = []
for left in sorted((root / "left").glob("*.png")):
    right = root / "right" / left.name
    key = tuple(hashlib.sha256(p.read_bytes()).hexdigest() for p in (left,right))
    if key in seen:
        continue
    seen.add(key)
    a,b = [cv2.imread(str(p),cv2.IMREAD_GRAYSCALE) for p in (left,right)]
    ka,da = sift.detectAndCompute(a,None)
    kb,db = sift.detectAndCompute(b,None)
    def reliable(x,y):
        return {(u.queryIdx,u.trainIdx) for u,v in bf.knnMatch(x,y,k=2) if u.distance < .75*v.distance}
    matches = sorted(reliable(da,db) & {(j,i) for i,j in reliable(db,da)})
    x,y = (np.float32([kp[p[k]].pt for p in matches]) for k,kp in enumerate((ka,kb)))
    F,mask = cv2.findFundamentalMat(x,y,cv2.FM_RANSAC,1,0.999)
    if F is None or mask is None: raise ValueError(left.name)
    ok=mask.ravel().astype(bool)
    delta=(x-y)[ok,1]
    rows.append(dict(file=left.name,width=a.shape[1],height=a.shape[0],inliers=int(ok.sum()),
                     after_median_abs=float(np.median(abs(delta-float(sys.argv[2])))),after_p90_abs=float(np.percentile(abs(delta-float(sys.argv[2])),90)),mutual=len(x),median_left_minus_right_y=float(np.median(delta)),
                     median_abs_y=float(np.median(abs(delta))),p90_abs_y=float(np.percentile(abs(delta),90))))
print(json.dumps(rows,indent=2))

