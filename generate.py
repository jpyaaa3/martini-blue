"""Eight reproducible waterdrop conditions. Python 3.10+, NumPy, Pillow, OpenCV."""
import argparse
import hashlib
import json
import math
import platform
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

VERSION = 'waterdrop_conditions_v2'
ROOT = Path(__file__).resolve().parent
PROFILES = {'small_many': (9., 16.), 'large_few': (28., 44.)}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def validate(config):
    if set(config) != {'id', 'coverage_pct', 'size_profile', 'clarity'}:
        raise ValueError('Config requires exactly id, coverage_pct, size_profile, clarity')
    if config['coverage_pct'] not in (5, 15):
        raise ValueError('coverage_pct must be 5 or 15')
    if config['size_profile'] not in PROFILES or config['clarity'] not in ('sharp', 'soft'):
        raise ValueError('Unknown size_profile or clarity')
    if not isinstance(config['id'], str) or not config['id'] or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789_' for c in config['id']):
        raise ValueError('id must contain only lowercase ASCII letters, digits and underscores')


def footprint(cx, cy, rx, ry, angle, width, height):
    extent = math.ceil(max(rx, ry)) + 2
    x0, x1 = max(0, int(cx)-extent), min(width, int(cx)+extent+1)
    y0, y1 = max(0, int(cy)-extent), min(height, int(cy)+extent+1)
    ys, xs = np.mgrid[y0:y1, x0:x1]
    ca, sa = math.cos(angle), math.sin(angle)
    u = ((xs-cx)*ca+(ys-cy)*sa)/rx
    v = (-(xs-cx)*sa+(ys-cy)*ca)/ry
    r = np.sqrt(u*u+v*v)
    return np.s_[y0:y1, x0:x1], xs, ys, u, v, r


def sample(rgb, x, y):
    h, w = rgb.shape[:2]
    x, y = x.clip(0, w-1), y.clip(0, h-1)
    ix, iy = x.astype(np.intp), y.astype(np.intp)
    jx, jy = np.minimum(ix+1, w-1), np.minimum(iy+1, h-1)
    tx, ty = (x-ix)[..., None], (y-iy)[..., None]
    return ((1-ty)*((1-tx)*rgb[iy, ix]+tx*rgb[iy, jx])
            +ty*((1-tx)*rgb[jy, ix]+tx*rgb[jy, jx]))


def generate(rgb, config, frame_id, side='L', replicate=0):
    """Return RGB, fixed geometric mask, float alpha, metadata. Never mutates input."""
    validate(config)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError('Expected H x W x 3 uint8 RGB')
    if min(rgb.shape[:2]) < 256:
        raise ValueError('Each input dimension must be at least 256 pixels')
    if side not in ('L', 'R') or not isinstance(replicate, int) or replicate < 0:
        raise ValueError('side must be L/R and replicate a nonnegative integer')
    # Align all methods to the same ROI before synthesis, as with DeRaindrop.
    original_h, original_w = rgb.shape[:2]
    h, w = original_h//4*4, original_w//4*4
    rgb = rgb[:h, :w].copy()
    scale = min(w/1758., h/800.)
    seed_parts = [VERSION, str(frame_id), config['coverage_pct'], config['size_profile'], side, replicate]
    # Clarity deliberately excluded: sharp and soft share geometry and mask exactly.
    seed_key = json.dumps(seed_parts, ensure_ascii=False, separators=(',', ':'))
    seed = int.from_bytes(hashlib.sha256(seed_key.encode('utf-8')).digest()[:8], 'big')
    rng = np.random.Generator(np.random.PCG64(seed))
    target = round(h*w*config['coverage_pct']/100)
    tolerance = max(1, int(h*w*.0005))  # 0.05 percentage points
    mask = np.zeros((h, w), bool)
    shapes = []
    covered = 0
    low, high = PROFILES[config['size_profile']]
    for attempt in range(20000):
        if target-covered <= tolerance:
            break
        radius = rng.uniform(low, high)*scale
        ratio = rng.uniform(.85, 1.25)
        angle = rng.uniform(-.65, .65)
        extent = max(radius, radius*ratio)+3
        cx, cy = rng.uniform(extent, w-extent), rng.uniform(extent, h-extent)
        refraction = rng.uniform(.9, 1.3)
        remaining = target-covered
        fitted = False
        box, xs, ys, u, v, r = footprint(cx, cy, radius, radius*ratio, angle, w, h)
        support = r < 1
        if support.sum() > remaining:
            # Only the terminal drop may be smaller than the selected radius range.
            lo, hi = 0., radius
            for _ in range(30):
                mid = (lo+hi)/2
                count = (footprint(cx, cy, mid, mid*ratio, angle, w, h)[-1] < 1).sum()
                if count <= remaining: lo = mid
                else: hi = mid
            radius = lo
            if radius <= 0: continue
            box, xs, ys, u, v, r = footprint(cx, cy, radius, radius*ratio, angle, w, h)
            support = r < 1
            fitted = True
        if not support.any() or (mask[box] & support).any():
            continue
        mask[box] |= support
        covered += int(support.sum())
        shapes.append(dict(cx=float(cx), cy=float(cy), rx=float(radius), ry=float(radius*ratio),
                           angle=float(angle), refraction=float(refraction), terminal_fit=fitted))
    if target-covered > tolerance:
        raise RuntimeError(f'Could not reach requested coverage: {covered/(h*w):.5f}')
    result = rgb.copy()
    alpha_map = np.zeros((h, w), np.float32)
    soft = config['clarity'] == 'soft'
    edge_width = (8. if soft else 1.7)*scale
    blur_sigma = 3.*scale if soft else 0.
    for shape in shapes:
        cx, cy, rx, ry, angle, refr = (shape[k] for k in ('cx','cy','rx','ry','angle','refraction'))
        box, xs, ys, u, v, r = footprint(cx, cy, rx, ry, angle, w, h)
        support = r < 1
        inv_height = 1/np.sqrt(np.maximum(.12, 1-np.minimum(r, 1)**2))
        du, dv = -refr*rx*u*inv_height, -refr*rx*v*inv_height
        ca, sa = math.cos(angle), math.sin(angle)
        warped = sample(rgb, xs+du*ca-dv*sa, ys+du*sa+dv*ca)
        rim = np.exp(-((r-.88)/.095)**2)
        glint = np.exp(-((u+.39)/.23)**2-((v+.60)/.15)**2)
        appearance = warped*(1-.19*rim[..., None])
        appearance += (255-appearance)*(.47*glint[..., None])
        if soft:
            # Blur the appearance (including rim/highlight), never the entire photo.
            appearance = cv2.GaussianBlur(appearance, (0, 0), blur_sigma, borderType=cv2.BORDER_REFLECT_101)
        edge = np.clip((1-r)*min(rx, ry)/edge_width, 0, 1)
        alpha = edge**2*(3-2*edge)
        mixed = rgb[box]*(1-alpha[..., None])+appearance*alpha[..., None]
        result[box][support] = np.rint(mixed[support]).clip(0,255).astype(np.uint8)
        alpha_map[box][support] = alpha[support]
    changed = np.any(result != rgb, axis=2)
    assert np.array_equal(result[~mask], rgb[~mask])
    meta = dict(renderer=VERSION, config=config, frame_id=str(frame_id), side=side, replicate=replicate,
                seed=seed, seed_key=seed_key, rng='PCG64', original_wh=[original_w,original_h],
                output_wh=[w,h], crop='top-left multiples of four BEFORE synthesis',
                target_coverage_pct=config['coverage_pct'], actual_coverage_pct=100*covered/(h*w),
                changed_pixel_pct=float(100*changed.mean()), coverage_tolerance_percentage_points=.05,
                mask_rule='Union of rasterized ellipse interiors r < 1; identical for paired clarity',
                drop_count=len(shapes), placement_attempts=attempt+1, radius_range_at_1758x800=[low,high],
                pixel_scale=scale, edge_width_px=edge_width, blur_sigma_px=blur_sigma, shapes=shapes,
                limitation='Image-space approximation, not calibrated optics or a physical wet-lens capture')
    return result, mask, alpha_map, meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True, help='RGB image or folder (not recursive)')
    p.add_argument('--output', type=Path, required=True, help='New output folder')
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--all', action='store_true', help='Run all eight bundled configs')
    group.add_argument('--config', type=Path, help='Run a single JSON config')
    p.add_argument('--side', choices=['L','R'], default='L')
    p.add_argument('--replicate', type=int, default=0)
    args = p.parse_args()
    if args.replicate < 0: p.error('--replicate must be nonnegative')
    if not args.input.exists(): p.error('Input does not exist')
    files = [args.input] if args.input.is_file() else sorted(f for f in args.input.iterdir() if f.suffix.lower() in {'.png','.jpg','.jpeg','.bmp','.tif','.tiff'})
    if not files: p.error('No input images')
    if len({f.stem.casefold() for f in files}) != len(files): p.error('Duplicate image stems would collide')
    config_paths = sorted((ROOT/'configs').glob('*.json')) if args.all else [args.config]
    configs = [(f,json.loads(f.read_text(encoding='utf-8'))) for f in config_paths]
    for _, config in configs: validate(config)
    if args.all:
        combos = {(c['coverage_pct'],c['size_profile'],c['clarity']) for _,c in configs}
        assert len(configs)==len(combos)==8, 'Expected all eight distinct conditions'
    if len({c['id'] for _,c in configs}) != len(configs): p.error('Duplicate condition IDs')
    if args.output.exists(): p.error('Output already exists; use a new folder to preserve prior runs')
    args.output.mkdir(parents=True)
    record = dict(renderer=VERSION, created_utc=datetime.now(timezone.utc).isoformat(), status='running',
                  python=platform.python_version(), numpy=np.__version__, opencv=cv2.__version__,
                  source_sha256=digest(Path(__file__).read_bytes()), images=[])
    try:
        for file in files:
            with Image.open(file) as im: rgb=np.array(im.convert('RGB'))
            for config_file, config in configs:
                out, mask, alpha, meta=generate(rgb,config,file.stem,args.side,args.replicate)
                dest=args.output/file.stem/config['id'];dest.mkdir(parents=True)
                clean=rgb[:out.shape[0],:out.shape[1]]
                outputs={'contaminated.png':out,'mask.png':mask.astype(np.uint8)*255,
                         'alpha.png':np.rint(alpha*65535).astype(np.uint16),
                         'changed_mask.png':np.any(out!=clean,axis=2).astype(np.uint8)*255}
                for name,arr in outputs.items(): Image.fromarray(arr).save(dest/name)
                meta.update(input_sha256=digest(file.read_bytes()), config_sha256=digest(config_file.read_bytes()),
                            input_pixel_sha256=digest(clean.tobytes()), source_sha256=record['source_sha256'],
                            output_sha256={name:digest((dest/name).read_bytes()) for name in outputs})
                (dest/'metadata.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding='utf-8')
                record['images'].append(dict(frame=file.stem,condition=config['id'],
                    coverage_pct=meta['actual_coverage_pct'],drop_count=meta['drop_count'],metadata=str((dest/'metadata.json').relative_to(args.output))))
                print(f"{file.name} | {config['id']} | {meta['actual_coverage_pct']:.3f}% | {meta['drop_count']} drops",flush=True)
        record['status']='success'
    except Exception as exc:
        record.update(status='failed',error=str(exc))
        raise
    finally:
        (args.output/'run.json').write_text(json.dumps(record,indent=2,ensure_ascii=False),encoding='utf-8')


if __name__ == '__main__':
    main()
