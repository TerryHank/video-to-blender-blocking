"""Generate synchronized, shot-local relative depth with Depth Pro 2 video inference."""

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch
from safetensors.torch import load_file


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source,"sha256").hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("prompts",type=Path)
    parser.add_argument("model_src",type=Path)
    parser.add_argument("weights",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--width",type=int,default=640)
    args=parser.parse_args()
    plan=json.loads(args.prompts.read_text(encoding="utf-8"))
    src=plan["source"]
    digest=sha(args.source)
    assert digest==src["sha256"].lower()
    sys.path.insert(0,str(args.model_src))
    from depth_pro_2 import DepthPro2
    from depth_pro_2.model import to_normalized_tensor

    config=json.loads((args.weights/"config.json").read_text(encoding="utf-8"))
    fields=("backbone_preset","reassembled_blocks","cross_frame_blocks","dims_reassemble","dim_decoder")
    cv2.setNumThreads(3)
    torch.set_num_threads(5)
    device=torch.device("cuda")
    ckpt=args.weights/"model.safetensors"
    model=DepthPro2(**{k:config[k] for k in fields},fov=False,precision=torch.bfloat16)
    model.load_state_dict(load_file(str(ckpt)),strict=True)
    model.eval().to(device)
    cap=cv2.VideoCapture(str(args.source))
    assert cap.isOpened()
    assert abs(cap.get(cv2.CAP_PROP_FPS)-float(Fraction(src["rate"])))<1e-3
    w=min(src["width"],args.width)
    h=2*round(w*src["height"]/src["width"]/2)
    args.out.mkdir(parents=True,exist_ok=False)
    images=args.out/"png"
    images.mkdir()
    array=np.lib.format.open_memmap(args.out/"relative_depth.npy",mode="w+",dtype=np.float16,
                                   shape=(src["frame_count"],h,w))
    frame_index=0
    t0=time.monotonic()
    valid_fraction=[]
    print("DEPTH START",torch.cuda.get_device_name(),w,h,src["frame_count"],flush=True)
    for shot in plan["shots"]:
        start,stop=shot["start"],shot["end"]
        assert frame_index==start
        def frames():
            for f in range(start,stop):
                good,image=cap.read()
                if not good:
                    raise ValueError(f"Cannot decode source frame {f}")
                rgb=cv2.cvtColor(cv2.resize(image,(w,h),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
                yield to_normalized_tensor(rgb,device)

        with torch.inference_mode():
            for result in model.infer_video(frames(),window=8,overlap=2,f_px=.9*w):
                z=result["depth"].float().cpu().numpy().squeeze()
                assert z.shape==(h,w) and frame_index<stop
                valid=np.isfinite(z)&(z>0)
                if not np.any(valid):
                    raise ValueError(f"No finite depth at {frame_index}")
                value=np.where(valid,np.clip(z/np.median(z[valid]),.002,50.),np.nan)
                array[frame_index]=value.astype(np.float16)
                gray=np.zeros((h,w),np.uint8)
                gray[valid]=np.rint(255*np.clip((np.log2(value[valid])+2.8)/5.6,0.,1.)).astype(np.uint8)
                color=cv2.applyColorMap(255-gray,cv2.COLORMAP_TURBO)
                color[~valid]=0
                if not cv2.imwrite(str(images/f"depth_{frame_index+1:04d}.png"),color,
                                   [cv2.IMWRITE_PNG_COMPRESSION,2]):
                    raise IOError(frame_index)
                valid_fraction.append(float(valid.mean()))
                frame_index+=1
        assert frame_index==stop
        array.flush()
        print("DEPTH SHOT",shot["id"],frame_index,round(time.monotonic()-t0,1),flush=True)
    assert frame_index==len(array) and not cap.read()[0]
    cap.release()
    report={"source":src,"model":"Apple Depth Pro 2 L","weights_sha256":sha(ckpt),
            "gpu":torch.cuda.get_device_name(),"depth_frames":len(array),"depth_shape":list(array.shape),
            "format":"float16; finite positive Z divided by per-frame median; NaN invalid",
            "preview":"Turbo, warm near and cool far; fixed log2 mapping of unitless depth",
            "window":8,"overlap":2,"shot_local":True,"focal_prior_ratio":.9,
            "minimum_valid_fraction":min(valid_fraction),"elapsed_seconds":round(time.monotonic()-t0,2)}
    tmp=args.out/"manifest.tmp.json"
    tmp.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    tmp.replace(args.out/"manifest.json")
    print("DEPTH VERIFIED",frame_index,flush=True)


if __name__=="__main__":
    main()
