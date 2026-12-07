"""Run Apple Depth Pro 2 independently for each shot; write indexed optical-axis depth."""
import argparse
import itertools
import json
import math
import time
from pathlib import Path

import av
import numpy as np
import torch
from depth_pro_2 import DepthPro2
from depth_pro_2.model import to_normalized_tensor
from depth_pro_2.network.fov import FOVEstimator
from safetensors.torch import load_file

def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("shots", type=Path, help="JSON with frames and ordered 0-based starts")
    cli.add_argument("model", type=Path, help="Local official snapshot with config.json and model.safetensors")
    cli.add_argument("focal", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--width", type=int, default=640)
    cli.add_argument("--window", type=int, default=6)
    cli.add_argument("--overlap", type=int, default=2)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--memory-fraction", type=float)
    args = cli.parse_args()
    spec = json.loads(args.shots.read_text(encoding="utf-8-sig"))
    starts = spec["starts"]
    assert starts == sorted(set(starts)) and starts[0] == 0 and starts[-1] < spec["frames"]
    assert 0 <= args.overlap < args.window and args.width > 0
    args.output.mkdir(parents=True, exist_ok=False)
    dev = torch.device(args.device)
    gpu = dev.type == "cuda"
    if gpu and args.memory_fraction:
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction, dev)
    if not gpu:
        torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    precision = torch.bfloat16 if gpu else torch.float32
    model = DepthPro2.from_pretrained(str(args.model), precision=precision)
    model.fov = FOVEstimator(precision)
    model.fov.load_state_dict(load_file(str(args.focal)))
    model.to(dev).eval()
    print(f"READY {torch.__version__} {dev} {torch.cuda.get_device_name(dev) if gpu else 'CPU'}", flush=True)
    started = time.perf_counter()
    all_metas = []
    with av.open(str(args.source)) as video:
        stream = video.streams.video[0]
        decoded = iter(video.decode(stream))
        for a,b in itertools.pairwise(starts + [spec["frames"]]):
            pts = []
            time_sec = []
            def tensors():
                for frame in itertools.islice(decoded, b-a):
                    pts.append(frame.pts if frame.pts is not None else -1)
                    time_sec.append(float(frame.time) if frame.time is not None else math.nan)
                    height = max(2,round(frame.height * args.width / frame.width / 2) * 2)
                    rgb=frame.reformat(width=args.width,height=height,format="rgb24").to_ndarray()
                    yield to_normalized_tensor(rgb,dev)
            outputs=[]
            for prediction in model.infer_video(tensors(),window=args.window,overlap=args.overlap):
                depth = prediction["depth"].float().cpu().numpy()
                depth[(depth <= 0) | ~np.isfinite(depth)] = np.inf
                with np.errstate(over="ignore"):
                    outputs.append(depth.astype(np.float16))
                fx = float(prediction["focallength_px"].item())
            if len(outputs)!=b-a:
                raise RuntimeError(f"Shot {a}–{b} produced {len(outputs)} depths")
            result = np.stack(outputs)
            np.savez_compressed(args.output/f"shot_{a:06d}.npz",depth=result,fx=np.float32(fx),
                                indices=np.arange(a,b),pts=pts,seconds=time_sec)
            all_metas.append(dict(start=a,end=b,fx_px=fx,shape=list(result.shape)))
            print(f"SHOT {a}-{b-1} {result.shape[2]}x{result.shape[1]} fx={fx:.2f} elapsed={time.perf_counter()-started:.1f}s",flush=True)
        if next(decoded,None) is not None:
            raise RuntimeError("Shot manifest ends before the decoded video")
    meta = dict(source=args.source.name,host=__import__("socket").gethostname(),
                checkpoint=args.model.name, device=str(dev), precision=str(precision),
                window=args.window,overlap=args.overlap,dtype="float16",
                inf="invalid, open sky or beyond float16 range", units="metric prediction along optical axis",
                gpu_peak_bytes=torch.cuda.max_memory_reserved(dev) if gpu else None,
                torch=torch.__version__,seconds=time.perf_counter()-started,shots=all_metas)
    (args.output/"manifest.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    print(f"DONE {spec['frames']} frames {meta['seconds']:.1f}s",flush=True)

if __name__ == "__main__":
    main()

