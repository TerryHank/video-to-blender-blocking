"""Original-resolution pose observations with a stronger COCO keypoint model."""
from pathlib import Path
import os, sys, json, time
import cv2
import numpy as np
import torch

source,model,output=map(Path,sys.argv[1:])
os.environ["YOLO_CONFIG_DIR"]=str(output.parent/"yolo-config")
# Inspect the serialization blocks of the official Ultralytics release checkpoint.
globals0=torch.serialization.get_unsafe_globals_in_checkpoint(model)
allowed={"builtins.set","builtins.slice","builtins.list","builtins.dict","builtins.tuple","__builtin__.set"}
if not all(k.startswith(("ultralytics.","torch.","collections.","numpy.")) or k in allowed for k in globals0):
    raise ValueError(f"Unexpected checkpoint globals: {globals0}")
from ultralytics import YOLO
device=torch.cuda.get_device_name(0)
net=YOLO(str(model),task="pose")
cv2.setNumThreads(4)
cap=cv2.VideoCapture(str(source));frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
scratch={}
batch=[];idx=[]
tic=time.perf_counter()

def execute():
    results=net.predict(batch,imgsz=1280,conf=.18,max_det=64,iou=.51,device=0,half=True,verbose=False)
    for f,im,res in zip(idx,batch,results):
        poses=[]
        hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
        box=res.boxes.xyxy.detach().cpu().numpy()
        scores=res.boxes.conf.detach().cpu().numpy()
        points=res.keypoints.data.detach().cpu().numpy()
        for k,q in enumerate(points):
            xs,ys,xb,yb=box[k]
            ww,hh=xb-xs,yb-ys
            if ww<13 or hh<33 or hh>360 or ys+hh*.6<117:continue
            if xs+ww/2>919 and 563<ys+hh*.5<681:continue
            xx,yy=np.rint(q[[5,6,11,12],:2].mean(axis=0)).astype(int)
            qw=max(5,round(ww*.13));qh=max(5,round(hh*.087))
            patch=hsv[max(0,yy-qh):min(720,yy+qh+1),max(0,xx-qw):min(1280,xx+qw+1)]
            if patch.size:
                white=np.median(patch[:,:,2])
                shirt=[float(np.median(patch[:,:,j])) for j in range(3)]
            else:white=140.;shirt=[0,0,140]
            q=q.copy();q[:,:2]/=2
            poses.append(dict(box=[float(v/2) for v in (xs,ys,ww,hh)],points=q.round(3).tolist(),score=float(scores[k]),
                              light=float(white),shirt=shirt))
        scratch[f]=poses
    batch.clear();idx.clear()

for f in range(frames):
    ok,raw=cap.read()
    if not ok:raise RuntimeError(f)
    if f%3 and f!=frames-1:continue
    batch.append(cv2.resize(raw,(1280,720),interpolation=cv2.INTER_AREA))
    idx.append(f)
    if len(batch)==7:execute()
    if f%150==0:print("POSE_PROGRESS",f,round(time.perf_counter()-tic,1),flush=True)
if batch:execute()
output.write_text(json.dumps(dict(frames=frames,model=model.name,gpu=device,seconds=time.perf_counter()-tic,poses=scratch),separators=(",",":")),encoding="utf-8")
print("POSE_MEDIUM_DONE",len(scratch),time.perf_counter()-tic,flush=True)

