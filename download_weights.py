"""Fetch the pinned author checkpoint and validate its SHA-256 before publishing it."""
import hashlib
import os
from pathlib import Path
import tempfile
import urllib.request

DEFAULT_WEIGHTS = Path(__file__).resolve().parents[1] / 'artifacts/weights/deraindrop-gen.pkl'
WEIGHTS_SHA256 = 'd3a33a82b6bad049d414833213abaf5ee45c9db168ed7bb9d105615dcf30587d'
WEIGHTS_URL = ('https://raw.githubusercontent.com/rui1996/DeRaindrop/'
               'a52440ded1c30c7755a338ffeb6945bdac2297e4/weights/gen.pkl')


def ensure_weights(path=DEFAULT_WEIGHTS):
    path = Path(path)
    if path.exists():
        if hashlib.sha256(path.read_bytes()).hexdigest() != WEIGHTS_SHA256:
            raise ValueError(f'Checkpoint hash mismatch; existing file preserved: {path}')
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        print('Downloading official DeRaindrop weights (about 25 MB)...', flush=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.deraindrop-', delete=False) as out:
            temp = Path(out.name)
            with urllib.request.urlopen(WEIGHTS_URL, timeout=60) as response:
                while chunk := response.read(1024*1024):
                    out.write(chunk)
        if hashlib.sha256(temp.read_bytes()).hexdigest() != WEIGHTS_SHA256:
            raise ValueError('Downloaded checkpoint does not match the pinned author weights')
        os.replace(temp, path)
        return path
    finally:
        if temp is not None and temp.exists():
            temp.unlink()


if __name__ == '__main__':
    print(ensure_weights())
