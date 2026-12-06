"""Run a basketball-specific ONNX detector on source footage."""
import argparse, json, time
from pathlib import Path
import cv2
import numpy as np

SIZE=704
NAMES=("basketball","hoop","player","referee")
THRESH=(.10,.26,.30,.30)

def detections(net,image,gain,dx,dy,kind_only=False):
    net.setInput(cv2.dnn.blobFromImage(image,1/255.0,(SIZE,SIZE),swapRB=True,crop=False))
    pred=net.forward()[0].T
    results=[]
    for i in range(1 if kind_only else len(NAMES)):
        score=pred[:,4+i]
        keep=np.flatnonzero(score>THRESH[i])
        rows=pred[keep,:4].astype(float)
        rows[:,:2]-=rows[:,2:]/2.
        rows/=gain
        rows[:,0]+=dx;rows[:,1]+=dy
        indices=cv2.dnn.NMSBoxes(rows.tolist(),score[keep].tolist(),THRESH[i],.49)
        for j in np.asarray(indices).reshape(-1):
            x,y,w,h=rows[j]/2.
            if not (0<x+w*.5<640 and 25<y+h*.5<352):continue
            if 455<x+w*.5 and 285<y+h*.5<333:continue
            if i==0 and not (2.2<w<23 and 2.2<h<27 and .38<w/h<2.7):continue
            if i>=2 and not (10<h<159 and 6<w<122):continue
            results.append(dict(kind=NAMES[i],box=[round(v,2) for v in (x,y,w,h)],score=round(float(score[keep[j]]),4),
                                sample="tile" if kind_only else "full"))
    return results

def main():
    a=argparse.ArgumentParser(description=__doc__)
    for name in ("source","model","output"):a.add_argument(name,type=Path)
    p=a.parse_args()
    cv2.setNumThreads(6)
    net=cv2.dnn.readNetFromONNX(str(p.model))
    cap=cv2.VideoCapture(str(p.source))
    count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    history={}
    tic=time.perf_counter()
    for f in range(count):
        ok,img=cap.read()
        if not ok:raise RuntimeError(f"Could not read frame {f}")
        img=cv2.resize(img,(1280,720),interpolation=cv2.INTER_AREA)
        ratio=704/1280
        small=cv2.resize(img,(704,396),interpolation=cv2.INTER_AREA)
        full=cv2.copyMakeBorder(small,154,154,0,0,cv2.BORDER_CONSTANT,value=(114,114,114))
        rows=detections(net,full,ratio,0,-154/ratio)
        balls=[v for v in rows if v["kind"]=="basketball"]
        if not balls or max(v["score"] for v in balls)<.52:
            for offset in (0,576):
                b=detections(net,img[:704,offset:offset+704],1.,offset,0,True)
                for cand in b:
                    x,y,w,h=cand["box"]
                    center=np.array([x+w/2,y+h/2])
                    like=[]
                    for i,k in enumerate(rows):
                        if k["kind"]!="basketball":continue
                        q,k2,m,n=k["box"]
                        delta=np.linalg.norm(center-np.array([q+m/2,k2+n/2]))
                        if delta<4.6:like.append(i)
                    if not like:rows.append(cand)
                    else:
                        j=like[0]
                        if cand["score"]>rows[j]["score"]:rows[j]=cand
        history[f]=rows
        if f%150==0:print("BODD",f,{k:sum(v["kind"]==k for v in rows) for k in NAMES},round(time.perf_counter()-tic,1),flush=True)
    p.output.write_text(json.dumps(history,separators=(",",":")),encoding="utf-8")
    print("BODD_DONE",len(history),{k:sum(any(d["kind"]==k for d in row) for row in history.values()) for k in NAMES},time.perf_counter()-tic,flush=True)
if __name__=="__main__":main()

