"""Frozen DeRaindrop inference: python -m deraindrop.predict --input ... --output ..."""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .model import Generator
from .download_weights import DEFAULT_WEIGHTS, WEIGHTS_SHA256, ensure_weights

ROOT = Path(__file__).resolve().parent


def load_model(weights=DEFAULT_WEIGHTS, device='cpu'):
    weights = Path(weights)
    if weights == DEFAULT_WEIGHTS and not weights.exists():
        ensure_weights(weights)
    if hashlib.sha256(weights.read_bytes()).hexdigest() != WEIGHTS_SHA256:
        raise ValueError('Weights do not match the frozen official gen.pkl')
    model = Generator()
    model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True), strict=True)
    return model.to(device).eval()


def restore_rgb(model, rgb):
    """Accept uint8 RGB; return cropped uint8 RGB. No reference or mask inputs."""
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError('Expected H x W x 3 uint8 RGB')
    h, w = rgb.shape[:2]
    h, w = h // 4 * 4, w // 4 * 4
    if min(h, w) < 8:
        raise ValueError('Input must be at least 8 x 8')
    bgr = rgb[:h, :w, ::-1].astype(np.float32) / 255.0
    x = torch.from_numpy(bgr.transpose(2, 0, 1).copy()).unsqueeze(0)
    device = next(model.parameters()).device
    with torch.inference_mode():
        y = model(x.to(device))[-1]
    bgr_out = y[0].permute(1, 2, 0).cpu().numpy()
    if not np.isfinite(bgr_out).all():
        raise RuntimeError('Model produced non-finite pixels')
    return np.rint(bgr_out[..., ::-1] * 255).clip(0, 255).astype(np.uint8)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True, help='Image or directory')
    p.add_argument('--output', type=Path, required=True, help='New output directory')
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    p.add_argument('--threads', type=int, default=4)
    args = p.parse_args()
    if not args.input.exists():
        p.error('Input image or folder does not exist')
    if args.threads < 1:
        p.error('--threads must be positive')
    torch.set_num_threads(args.threads)
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    if device == 'cuda' and not torch.cuda.is_available():
        p.error('CUDA is unavailable in this environment')
    files = [args.input] if args.input.is_file() else sorted(
        f for f in args.input.iterdir() if f.suffix.lower() in {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'})
    if not files:
        p.error('No input images found')
    if len({f.stem.lower() for f in files}) != len(files):
        p.error('Input filenames would collide as PNG outputs')
    if args.output.exists():
        p.error('Choose a new output directory to preserve previous runs')
    model = load_model(device=device)
    args.output.mkdir(parents=True)
    report = dict(device=device, python=platform.python_version(), torch=torch.__version__,
                  numpy=np.__version__, weights_sha256=WEIGHTS_SHA256,
                  model_sha256=hashlib.sha256((ROOT/'model.py').read_bytes()).hexdigest(),
                  inference_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  format='RGB uint8 PNG', crop='top-left multiples of four', images=[])
    try:
        for file in files:
            with Image.open(file) as im:
                rgb = np.array(im.convert('RGB'))
            start = time.perf_counter()
            result = restore_rgb(model, rgb)
            elapsed = time.perf_counter() - start
            target = args.output / (file.stem + '.png')
            Image.fromarray(result).save(target)
            report['images'].append(dict(input=str(file.resolve()), output=target.name,
                input_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                output_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                input_wh=[rgb.shape[1], rgb.shape[0]], output_wh=[result.shape[1], result.shape[0]],
                seconds=elapsed))
            print(f'{file.name}: {result.shape[1]} x {result.shape[0]}, {elapsed:.2f}s', flush=True)
        report['status'] = 'success'
    except Exception as exc:
        report.update(status='failed', error=str(exc))
        raise
    finally:
        (args.output/'run.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
