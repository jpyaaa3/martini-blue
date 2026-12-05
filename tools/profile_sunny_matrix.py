"""Measure each deployed method in its own process, with the same preselected inputs."""
import argparse
import ctypes
import gc
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from sunny_quiet import limit_cpu, wait_for_headroom
if __name__ == "__main__":
    limit_cpu()

import numpy as np
from sunny_matrix_io import ROOT, cell_dir, checked_png, log_dir, read_json, sha, write_json


def resident_reader():
    if os.name != "nt":
        page_size = os.sysconf("SC_PAGE_SIZE")
        return lambda: int(Path("/proc/self/statm").read_text().split()[1]) * page_size
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_ = ([("cb",wintypes.DWORD), ("faults",wintypes.DWORD)] +
                    [(name,ctypes.c_size_t) for name in ("peak","rss","pp","p","np","n","page","peak_page")])
    proc = ctypes.windll.kernel32.GetCurrentProcess
    proc.restype = wintypes.HANDLE
    handle = proc()
    info = ctypes.windll.psapi.GetProcessMemoryInfo
    info.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    def read():
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        if not info(handle, ctypes.byref(counters), counters.cb):
            raise ctypes.WinError()
        return counters.rss
    return read


def setup(method, cfg):
    if method == "input":
        return lambda a,b,res:a, None
    if method == "gan":
        import torch
        from deraindrop.predict import load_model, restore_rgb
        torch.set_num_threads(1)
        model = load_model(device="cuda")
        return lambda a,b,res:restore_rgb(model,a), torch
    import cv2
    from run_sunny_matrix_stereo import half_blend
    from stereo_fusion import align_sps, fuse
    from sunny_binocular import select_donor
    cv2.setNumThreads(1)
    binary = ROOT / "artifacts/upstream/sps-2702e4d4/spsbin"
    assert sha(binary)==cfg["sources"]["sps"]
    options = read_json(ROOT / "configs/sunny_surface_v1.json")
    def restore(a,b,resources):
        aligned, valid, _ = align_sps(a,b,binary,resources=resources,gentle=True)
        if method == "half":
            return half_blend(a,aligned,valid)
        if method == "yam":
            return select_donor(a,aligned,valid,valid,options)[0]
        return fuse(a,aligned,valid)[0]
    return restore, None


def profile(cfg, method):
    if method == "gan":
        wait_for_headroom(3.0)
    elif method != "input":
        wait_for_headroom(5.0, 180)
    restore, torch = setup(method,cfg)
    read = resident_reader()
    condition = next(c for c in cfg["conditions"] if c.startswith("c07"))
    test = cfg["frames"]["test"]
    order = [("dev",cfg["frames"]["dev"][0]), *(("test",test[i]) for i in (0,len(test)//2,len(test)-1))]
    rows = []
    for step,(split,fid) in enumerate(order):
        if method not in ("input", "gan"):
            wait_for_headroom(5.0, 180)
        elif method == "gan":
            wait_for_headroom(3.0)
        src = cell_dir(cfg,"mono",split,fid,condition)
        mono = read_json(src/"mono.json")
        a = checked_png(src/"input.png",mono["files"]["input.png"])
        stereo = method not in ("input","gan")
        b = checked_png(src/"right.png",mono["files"]["right.png"]) if stereo else None
        gc.collect()
        if torch:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        rss0 = read()
        peak = [rss0]
        stop = threading.Event()
        def sample():
            while not stop.wait(.025):
                peak[0] = max(peak[0],read())
        thread = threading.Thread(target=sample,daemon=True)
        thread.start()
        resources = {}
        try:
            start = time.perf_counter()
            out = restore(a,b,resources)
            if torch:
                torch.cuda.synchronize()
            seconds = time.perf_counter()-start
            peak[0] = max(peak[0],read())
        finally:
            stop.set()
            thread.join()
        if stereo:
            folder = cell_dir(cfg,"stereo",split,fid,condition)/"dirty"
            expected_sha = read_json(folder/"stereo.json")["files"][method+".png"]
        else:
            folder = src
            expected_sha = mono["files"][method+".png"]
        expected = checked_png(folder/(method+".png"),expected_sha)
        difference = int(np.max(np.abs(np.subtract(out,expected,dtype=np.int16))))
        record = dict(frame=fid,seconds=seconds,host_baseline_bytes=rss0,host_peak_bytes=peak[0],
                      host_increment_bytes=peak[0]-rss0,max_channel_difference=difference,**resources)
        if torch:
            record.update(cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                          cuda_reserved_bytes=torch.cuda.max_memory_reserved(), device=torch.cuda.get_device_name())
        if step:
            rows.append(record)
        print(method,step,fid[-12:],round(seconds,3),flush=True)
        del a,b,out,expected
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,required=True)
    p.add_argument("--method",choices=["input","gan","half","yam","fusion"])
    args = p.parse_args()
    cfg = read_json(args.config)
    dest = log_dir(cfg,"cost")
    if args.method:
        write_json(dest/(args.method+".json"),profile(cfg,args.method))
        return
    results = {}
    for method in ("input","gan","half","yam","fusion"):
        subprocess.run([sys.executable,str(Path(__file__).resolve()),"--config",str(args.config.resolve()),
                        "--method",method],check=True)
        results[method] = read_json(dest/(method+".json"))
    write_json(dest/"results.json",dict(methods=results,config_sha256=sha(args.config),
                                        source_sha256=sha(Path(__file__)), sample_period_ms=25))


if __name__ == "__main__":
    main()
