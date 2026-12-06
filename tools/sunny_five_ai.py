"""Full-resolution single-image adapters for the pinned IDT and daytime Raindrop DiT."""
import argparse
import hashlib
import importlib.util
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parent
UP = ROOT / "upstream"
OUT = ROOT / "logs/runs/sunny-five402-v1"
STAGE = ROOT / "artifacts/runs/sunny-five402-v1"


def module(name, file):
    spec = importlib.util.spec_from_file_location(name, file)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def load_idt():
    from timm.models.layers import DropPath
    from einops import rearrange
    repo = UP / "IDT"
    # test_full_size parses argv on import; keep our CLI separate.
    orig = sys.argv
    saved = os.environ["CUDA_VISIBLE_DEVICES"]
    sys.argv = ["test_full_size.py", "--gpu_ids", saved]
    sys.path.insert(0, str(repo))
    try:
        impl = module("idt_author_demo", repo / "test_full_size.py")
    finally:
        sys.argv = orig
    net = torch.nn.DataParallel(impl.utils.get_arch(impl.opt))
    net.load_state_dict(torch.load(UP / "weights/net_raindrop.pth", map_location="cpu", weights_only=True))
    net = net.eval().cuda()

    def restore(x):
        tiles, starts = impl.splitimage(x)
        outputs = []
        for i in range(0,len(tiles),8):
            outputs.extend(net(torch.cat(tiles[i:i+8])).cpu().split(1))
        return impl.mergeimage(outputs, starts, resolution=x.shape)
    return restore


def load_clarity():
    repo = UP / "RaindropClarity"
    sys.path.insert(0,str(repo))
    transform = module("clarity_transformer", repo / "models/transformer2d.py")
    impl = module("clarity_restore", repo / "models/restoration.py")
    from utils.sampling import generalized_steps_overlapping
    net = transform.My_DiT_test(input_size=64)
    with torch.serialization.safe_globals([argparse.Namespace]):
        ck = torch.load(UP / "weights/RainDrop/DIT/RainDrop_DiT_ddpm.pth.tar", map_location="cpu", weights_only=True)
    net.load_state_dict({k.removeprefix("module."):v for k,v in ck["state_dict"].items()})
    # Exactly the evaluation EMA replacement used in models/ddm.py.
    with torch.no_grad():
        for k,p in net.named_parameters():
            if p.requires_grad:
                p.copy_(ck["ema_helper"][k])
    net.eval().cuda()
    beta = torch.from_numpy(np.linspace(.0001,.02,1000,dtype=np.float64)).float().cuda()
    def restore(x):
        hs, ws = impl.DiffusiveRestoration.overlapping_grid_indices(None,x,64,16)
        corners = [(h,w) for h in hs for w in ws]
        xs,_ = generalized_steps_overlapping(torch.randn_like(x),x,range(0,1000,40),net,beta,
                                              eta=0.,corners=corners,p_size=64)
        return impl.inverse_data_transform(xs[-1])
    return restore


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("method",choices=["idt","clarity"])
    parser.add_argument("--limit",type=int,default=3216)
    parser.add_argument("--shard",type=int,default=0)
    parser.add_argument("--nshards",type=int,default=1)
    args=parser.parse_args()
    torch.set_num_threads(1)
    model = load_idt() if args.method=="idt" else load_clarity()
    keys=(OUT/"keys.txt").read_text().splitlines()[args.shard::args.nshards][:args.limit]
    for key in keys:
        output=STAGE/args.method/(key+".png")
        scored=OUT/args.method/(key+".json")
        if output.exists() or scored.exists():
            continue
        source=STAGE/"input"/(key+".png")
        while not source.exists():
            time.sleep(1)
        with Image.open(source) as im:
            a=np.array(im)
        x=torch.from_numpy(a).permute(2,0,1).unsqueeze(0).cuda().float()/255
        torch.manual_seed(61)
        start=time.monotonic()
        y=model(x)
        if y.shape!=x.shape or not torch.isfinite(y).all():
            raise ValueError(key)
        # IDT uses skimage img_as_ubyte, Clarity uses torchvision save_image.
        rgb=y[0].permute(1,2,0).clamp(0,1).cpu().numpy()*255
        rgb=(np.rint(rgb) if args.method=="idt" else np.floor(rgb+.5)).astype(np.uint8)
        output.parent.mkdir(exist_ok=True,parents=True)
        tmp=output.with_suffix(".part")
        Image.fromarray(rgb).save(tmp,format="PNG",compress_level=1)
        tmp.replace(output)
        print(key,round(time.monotonic()-start,3),flush=True)


if __name__=="__main__":
    main()
