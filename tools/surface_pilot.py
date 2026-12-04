"""Local disparity planes between reliable, spatially distributed stereo anchors."""
import cv2
import numpy as np


def extend_background(bg, disparity, anchors, cfg):
    """Preserve existing donors; interpolate only inside supported Delaunay triangles."""
    h, w = bg.shape
    grid = cfg["grid"]
    subdivision = cv2.Subdiv2D((0, 0, w, h))
    values = {}
    for y in range(0, h, grid):
        for x in range(0, w, grid):
            yy, xx = np.nonzero(anchors[y:y+grid,x:x+grid])
            if len(xx) < cfg["min_support"]:
                continue
            ds = disparity[y+yy,x+xx]
            median = np.median(ds)
            consistent = np.abs(ds-median) <= cfg["local_tol"]
            if consistent.mean() < 0.75:
                continue
            indices = np.flatnonzero(consistent)
            dist = (xx[indices]-grid/2)**2+(yy[indices]-grid/2)**2
            i = indices[np.argmin(dist)]
            pt = (int(x+xx[i]),int(y+yy[i]))
            subdivision.insert(pt)
            values[pt] = float(ds[i])
    result = bg.copy()
    for vertices in subdivision.getTriangleList().reshape(-1,3,2).astype(int):
        keys = [tuple(p) for p in vertices]
        if any(k not in values for k in keys):
            continue
        ds = np.array([values[k] for k in keys])
        lengths = np.linalg.norm(vertices-np.roll(vertices,1,axis=0),axis=1)
        if lengths.max() > cfg["max_edge"]:
            continue
        if np.any(abs(ds-np.roll(ds,1)) > cfg["edge_tol"]+cfg["slope"]*lengths):
            continue
        # Interpolate in left-image coordinates, clipping to the actual triangle.
        x0,y0 = vertices.min(axis=0)
        x1,y1 = vertices.max(axis=0)
        tile = result[y0:y1+1,x0:x1+1]
        if np.isfinite(tile).all():
            continue
        axes = (vertices[1:]-vertices[0]).astype(float)
        slope = np.linalg.solve(axes,ds[1:]-ds[0])
        yy,xx = np.ogrid[y0:y1+1,x0:x1+1]
        plane = ds[0]+slope[0]*(xx-vertices[0,0])+slope[1]*(yy-vertices[0,1])
        boundary = np.zeros(tile.shape,np.uint8)
        cv2.fillConvexPoly(boundary,(vertices-[x0,y0]).astype(np.int32),1)
        take = ~np.isfinite(tile) & (boundary!=0) & (plane>=0) & (xx>=plane)
        tile[take] = plane[take]
    return result


def score_extension(folder, ml, left, right, clean, out, eye, bg, warp, gt):
    from PIL import Image
    def prior(name):
        return np.asarray(Image.open(folder/(name+".png")))
    assert np.array_equal(left,prior("left")) and np.array_equal(right,prior("right"))
    old_eye = prior("eye_codes")
    old = prior("restored")
    center = np.zeros(ml.shape,bool)
    center[:,256:-256] = True
    holes = (old_eye==3)&center
    new_valid = eye!=3
    assert not np.any((old_eye!=3)&~new_valid)
    added = holes & new_valid
    water = added & ml
    def errors(img):
        return abs(img.astype(np.int16)-clean).mean(axis=2)/255
    initial, final, donor = [errors(img) for img in (old,out,warp)]
    known = water & (gt>0)
    return dict(center_px=int(center.sum()),old_holes=int(holes.sum()),
                new_holes=int((center&~new_valid).sum()),water_added=int(water.sum()),
                water_old_holes=int((holes&ml).sum()),new_water_used=int((water&(eye==2)).sum()),
                new_water_old_error=float(initial[water].sum()),new_water_out_error=float(final[water].sum()),
                new_water_donor_error=float(donor[water].sum()),new_water_gt=int(known.sum()),
                new_water_epe_sum=float(abs(bg[known]-gt[known]).sum()),
                new_water_within2=int((abs(bg[known]-gt[known])<=2).sum()))
