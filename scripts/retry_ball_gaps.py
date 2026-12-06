"""Retry only short ball outages in source resolution with guided detector tiles."""
import argparse,json,math,sys
from pathlib import Path
import cv2,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from bodd_source import detections
from track_ball_candidates import build_track

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("video","model","detections","base","output"):p.add_argument(n,type=Path)
    a=p.parse_args()
    source=json.loads(a.detections.read_text(encoding="utf-8"))
    evidence=json.loads(a.base.read_text(encoding="utf-8"))["points"]
    keys=np.array(sorted(map(int,evidence)))
    accepted=0
    video=cv2.VideoCapture(str(a.video))
    net=cv2.dnn.readNetFromONNX(str(a.model))
    cv2.setNumThreads(6)
    for f in range(int(video.get(cv2.CAP_PROP_FRAME_COUNT))):
        ok,raw=video.read()
        if not ok:raise RuntimeError(f)
        if str(f) in evidence:continue
        j=int(np.searchsorted(keys,f))
        ids=[int(k) for k in keys[max(0,j-2):min(len(keys),j+2)] if abs(k-f)<=19]
        if not ids:continue
        t=np.array(ids)
        xy=np.array([evidence[str(i)][:2] for i in ids])
        close=float(np.min(abs(t-f)))
        if (f<t.min() or f>t.max()) and close>12:continue
        cand=np.array([np.interp(f,t,xy[:,k]) for k in range(2)])
        if len(t)>1 and (f<t.min() or f>t.max()):
            edge=0 if f<t.min() else -1;other=1 if edge==0 else -2
            v=np.clip((xy[edge]-xy[other])/(t[edge]-t[other]),-14.,14.)
            cand=xy[edge]+(f-t[edge])*v
        img=cv2.resize(raw,(1280,720),interpolation=cv2.INTER_AREA)
        span=416
        x=int(np.clip(cand[0]*2-span/2,0,img.shape[1]-span))
        y=int(np.clip(cand[1]*2-span/2,0,img.shape[0]-span))
        chip=cv2.resize(img[y:y+span,x:x+span],(704,704),interpolation=cv2.INTER_CUBIC)
        rows=detections(net,chip,704/span,x,y,True)
        for row in rows:
            x0,y0,w,h=row["box"]
            u=np.array([x0+w/2,y0+h/2])
            if row["score"]<.255 or np.linalg.norm(u-cand)>24+min(72,5.5*close):continue
            source[str(f)].append(row)
            accepted+=1
    result,report=build_track(source)
    report["new_candidates"]=accepted
    a.output.write_text(json.dumps(dict(points=result,report=report),separators=(",",":")),encoding="utf-8")
    print("GUIDED_BALL",report,flush=True)

if __name__=="__main__":main()

