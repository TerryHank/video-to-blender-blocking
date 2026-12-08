"""Run Depth Pro 2 on an original clip and export unitless depth data and previews."""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def relative_depth(prediction):
    z = np.asarray(prediction, dtype=np.float32).squeeze()
    if z.ndim != 2:
        raise ValueError(f"Expected one two-dimensional depth map, got {z.shape}")
    valid = np.isfinite(z) & (z > 0)
    relative = np.full(z.shape, np.nan, dtype=np.float32)
    if valid.any():
        relative[valid] = z[valid] / np.median(z[valid])
        valid &= np.isfinite(relative) & (relative > 0)
        relative[~valid] = np.nan
    display = np.zeros(z.shape, dtype=np.uint16)
    display[valid] = np.rint(np.clip((np.log2(relative[valid]) + 3) / 6, 0, 1) * 65535)
    return relative, valid, display


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("model_src", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    import av
    from PIL import Image
    import torch
    from safetensors.torch import load_file

    sys.path.insert(0, str(args.model_src.resolve(strict=True)))
    from depth_pro_2 import DepthPro2
    from depth_pro_2.model import to_normalized_tensor

    config = json.loads((args.weights / "config.json").read_text(encoding="utf-8"))
    fields = ("backbone_preset", "reassembled_blocks", "cross_frame_blocks", "dims_reassemble", "dim_decoder")
    device = torch.device("cuda")
    checkpoint = args.weights / "model.safetensors"
    model = DepthPro2(**{k: config[k] for k in fields}, fov=False, precision=torch.bfloat16)
    model.load_state_dict(load_file(str(checkpoint)), strict=True)
    model.eval().to(device)

    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    (output / "frames").mkdir()
    (output / "relative").mkdir()
    frames = []
    elapsed = Fraction(0)
    start_time = None
    previous_tick = None
    with av.open(str(args.source)) as source, av.open(str(output / "depth_preview.mp4"), "w") as preview, torch.inference_mode():
        stream = source.streams.video[0]
        rate = stream.average_rate or stream.guessed_rate or Fraction(30)
        tick = stream.time_base or Fraction(1, 90000)
        enc = None
        for index, frm in enumerate(source.decode(stream)):
            image = frm.to_image().convert("RGB")
            w0, h0 = image.size
            w = min(w0, 448)
            h = max(1, round(h0 * w / w0))
            small = image.resize((w, h), Image.Resampling.BILINEAR)
            tensor = to_normalized_tensor(np.asarray(small).copy(), device)
            raw = model.infer(tensor, f_px=.86 * w)["depth"].float().cpu().numpy()
            relative, valid, display = relative_depth(raw)
            assert relative.shape == (h, w), (index, relative.shape, h, w)
            stem = f"{index + 1:06d}"
            data = f"relative/{stem}.npz"
            png = f"frames/{stem}.png"
            np.savez_compressed(output / data, relative_depth=relative, valid=valid)
            Image.fromarray(display).save(output / png)
            if frm.pts is not None and frm.time_base:
                source_time = frm.pts * frm.time_base
                if start_time is None:
                    start_time = source_time - elapsed
                elapsed = source_time - start_time
            elif index:
                elapsed += 1 / rate
            p = round(elapsed / tick)
            if previous_tick is not None and p <= previous_tick:
                p = previous_tick + max(1, round(1 / rate / tick))
            previous_tick = p
            pad = np.pad((display >> 8).astype(np.uint8), ((0, h % 2), (0, w % 2)), mode="edge")
            if enc is None:
                enc = preview.add_stream("libx264", rate=rate)
                enc.height, enc.width = pad.shape
                enc.pix_fmt = "yuv420p"
                enc.codec_context.time_base = tick
            video = av.VideoFrame.from_ndarray(pad, format="gray")
            video.pts, video.time_base = p, tick
            for packet in enc.encode(video):
                preview.mux(packet)
            frames.append({"source_frame0": index, "source_pts": frm.pts,
                           "source_time_base": str(frm.time_base) if frm.time_base else None,
                           "source_wh": [w0, h0], "depth_wh": [w, h], "preview_timestamp_s": float(p * tick),
                           "relative_data": data, "depth_image": png, "valid_pixels": int(valid.sum())})
            if (index + 1) % 120 == 0:
                print(f"Depth Pro 2 frames {index + 1}", flush=True)
        if enc is None:
            raise RuntimeError("The source video decoded no frames")
        for packet in enc.encode():
            preview.mux(packet)

    meta = {"skill_version": "2.2", "source_sha256": sha(args.source), "model": "Depth Pro 2",
            "weights_sha256": sha(checkpoint), "nominal_focal_ratio": .86,
            "relative_depth_definition": "positive finite prediction / per-frame valid median",
            "relative_depth_units": "unitless", "near_is_smaller": True, "invalid": "nan and valid=false",
            "preview_mapping": "linear image of clip((log2(relative)+3)/6, 0, 1)",
            "preview_video": "depth_preview.mp4", "frames": frames}
    (output / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Wrote {len(frames)} synchronized relative-depth frames", flush=True)


if __name__ == "__main__":
    main()
