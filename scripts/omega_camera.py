"""VGGT-Omega camera inference for a source-video frame sequence."""
import argparse
import av
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ("source","timeline","checkpoint","repository","output"):cli.add_argument(k,type=Path)
    a=cli.parse_args()
    sys.path.insert(0,str(a.repository))
    from vggt_omega.models import VGGTOmega
    from vggt_omega.utils.pose_enc import encoding_to_camera
    spec=json.loads(a.timeline.read_text(encoding="utf-8-sig"))
    flashes=set(spec.get("flash_frames",[]))
    shots=list(zip(spec["starts"],spec["starts"][1:]+[spec["frames"]]))
    wanted=sorted({f for start,end in shots for f in [*range(start,end,12),end-1] if f not in flashes})
    w=512;h=max(16,round(w*spec["height"]/spec["width"]/16)*16)
    wanted_set=set(wanted)
    frames={}
    with av.open(str(a.source)) as c:
        for i,frame in enumerate(c.decode(video=0)):
            if i in wanted_set:
                rgb=frame.reformat(width=w,height=h,format="rgb24").to_ndarray()
                # Ignore a broadcast scorebug if the court detector identified the broadcast.
                if spec.get("sports_overlay",False):
                    y0=int(.785*h);y1=int(.93*h);x0=int(.73*w);x1=int(.97*w)
                    rgb=rgb.copy()
                    rgb[y0:y1,x0:x1]=np.median(rgb[max(0,y0-12):y0,x0:x1],axis=(0,1)).astype(np.uint8)
                frames[i]=rgb
    assert len(frames)==len(wanted)
    torch.set_num_threads(6)
    checkpoint=torch.load(str(a.checkpoint),map_location="cpu",mmap=True,weights_only=True)
    model=VGGTOmega(autocast=True).eval()
    model.load_state_dict(checkpoint,assign=True,strict=True)
    model.cuda()
    del checkpoint
    t0=time.perf_counter()
    windows=[]
    xform=[]
    C=[]
    K=[]
    supported=[]
    for start,end in shots:
        seq=[f for f in wanted if start<=f<end]
        if not seq:
            raise RuntimeError(f"Shot {start}:{end} had no frames after flash screening")
        merged={}
        for j in range(0,len(seq),16):
            picks=seq[j:j+24]
            arr=np.stack([frames[i] for i in picks])
            images=torch.from_numpy(arr).permute(0,3,1,2).contiguous().cuda().float().div_(255)
            with torch.inference_mode():
                result=model(images)
                ext,intr=encoding_to_camera(result["pose_enc"],(h,w))
            R=ext[0,:,:3,:3].float().cpu().numpy()
            t=ext[0,:,:3,3].float().cpu().numpy()
            intrinsic=intr[0].float().cpu().numpy()
            centers=-np.einsum("fji,fj->fi",R,t)
            # Overlap aligns rotations. Translation scale is a weak measurement in a tripod pan.
            overlap=[i for i,f in enumerate(picks) if f in merged]
            basis=np.eye(3)
            shift=np.zeros(3)
            scale=1.
            if overlap:
                mats=np.stack([R[i].T@merged[picks[i]][0] for i in overlap])
                u,s,v=np.linalg.svd(mats.sum(axis=0))
                basis=u@np.diag([1.,1.,np.linalg.det(u@v)])@v
                new=centers[overlap]@basis
                old=np.stack([merged[picks[i]][1] for i in overlap])
                n_dev=np.linalg.norm(new-np.median(new,axis=0),axis=1)
                o_dev=np.linalg.norm(old-np.median(old,axis=0),axis=1)
                good=n_dev>.025
                if np.count_nonzero(good)>2 and np.median(o_dev[good])>.015:
                    scale=float(np.clip(np.median(o_dev[good]/n_dev[good]),.34,3.))
                shift=np.median(old-new*scale,axis=0)
            for i,f in enumerate(picks):
                if f not in merged:
                    merged[f]=(R[i]@basis,centers[i]@basis*scale+shift,intrinsic[i])
            windows.append({"start":picks[0],"end":picks[-1],"frames":len(picks),"overlap":len(overlap)})
            print("OMEGA_WINDOW",picks[0],picks[-1],len(picks),flush=True)
            del result,ext,intr,images
            if j+24>=len(seq):break
        for f in seq:
            r,c,k=merged[f]
            xform.append(r);C.append(c);K.append(k);supported.append(f)
    np.savez_compressed(a.output,frames=supported,R_w2c=np.stack(xform),centers=np.stack(C),K=np.stack(K),wh=[w,h])
    info={"model":"VGGT-Omega-1B-512","host":__import__("socket").gethostname(),
          "gpu":torch.cuda.get_device_name(),"frames":len(supported),"windows":windows,
          "resolution":[w,h],"seconds":time.perf_counter()-t0}
    a.output.with_suffix(".json").write_text(json.dumps(info,indent=2),encoding="utf-8")
    print("OMEGA_READY",len(supported),len(windows),info["seconds"],flush=True)

if __name__=="__main__":main()

