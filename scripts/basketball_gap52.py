"""Recover ambiguous intervals from independent sports-ball detections and hand-conditioned tracks."""
import json,sys,itertools
from pathlib import Path
from collections import Counter
import cv2,numpy as np
from ultralytics import YOLO

def wrists(rows):
    out=[]
    for row in rows:
        q=np.array(row['points'])
        ctr=q[[5,6,11,12],:2].mean(axis=0)
        for side in (9,10):
            if q[side,2]>.35:
                out.append((q[side,:2],ctr,row.get('light',140.),side,q[side,2]))
    return out

def main():
    src,model,state=map(Path,sys.argv[1:])
    path=state/'ball_evidence_final.json'
    original=json.loads(path.read_text())['points']
    track={int(k):v for k,v in original.items()}
    poses=json.loads((state/'pose_fused.json').read_text())
    cap=cv2.VideoCapture(str(src));n=int(cap.get(7))
    gaps=[list(g) for missing,g in itertools.groupby(range(n),lambda f:f not in track) if missing]
    wanted={f for gap in gaps for f in range(max(0,gap[0]-2),min(n,gap[-1]+3))}
    det=YOLO(str(model),task='detect')
    boxes={};cv2.setNumThreads(4)
    for f in sorted(wanted):
        cap.set(1,f);ok,raw=cap.read();assert ok
        raw=cv2.resize(raw,(1280,720))
        crop=[(0,0,1280,720),(0,60,680,660),(300,60,980,660),(600,60,1280,660)]
        options=[]
        for l,t,r,b in crop:
            res=det.predict(raw[t:b,l:r],device=0,imgsz=960,classes=[32],conf=.055,max_det=25,verbose=False)[0]
            for bb,c in zip(res.boxes.xyxy.cpu().numpy(),res.boxes.conf.cpu().numpy()):
                x,y,X,Y=bb
                diam=(X-x+Y-y)/4
                if 2.7<=diam<=18 and .53<(X-x)/max(1,Y-y)<1.9:
                    options.append((np.array([(x+X+2*l)/4,(y+Y+2*t)/4]),float(diam),float(c)))
        boxes[f]=options
    for gap in gaps:
        a,b=gap[0]-1,gap[-1]+1
        for f in gap:
            anchors=[i for i in track if abs(i-f)<=15 and 'gap' not in track[i][4]]
            opts=[]
            for pos,diam,prob in boxes[f]:
                adj=min([np.linalg.norm(pos-np.array(track[i][:2]))/max(1,abs(f-i)) for i in anchors]+[1e3])
                consistent=sum(any(np.linalg.norm(pos-p)<9+6*abs(f-j) for p,d,c in boxes.get(j,[]) if c>=.09) for j in (f-2,f-1,f+1,f+2))
                corroboration=sum(np.linalg.norm(pos-p)<4 for p,d,c in boxes[f])
                if prob>.15 and adj<18 and (consistent>=2 or corroboration>=2) or prob>.36 and consistent>=2 and corroboration>=2:
                    opts.append((prob+.07*consistent+.04*min(corroboration,3)-.01*min(adj,20),pos,diam,prob))
            if opts:
                _,pos,diam,prob=max(opts,key=lambda s:s[0]);track[f]=[*map(float,pos),diam,prob,'independent-detector']
    for missing,gg in itertools.groupby(range(n),lambda f:f not in track):
        gap=list(gg)
        if not missing:continue
        a,b=gap[0]-1,gap[-1]+1
        if not (a in track and b in track and b-a<=14):continue
        left,right=np.array(track[a][:2]),np.array(track[b][:2])
        options=[]
        for w0,c0,shade,side,conf in wrists(poses[str(a)]):
            if np.linalg.norm(left-w0)>22:continue
            hand=w0;ctr=c0;path_xy=[w0];cost=0.;valid=True
            for f in range(a+1,b+1):
                cand=[]
                for w,c,s,k,sc in wrists(poses[str(f)]):
                    if k!=side:continue
                    travel=np.linalg.norm(c-ctr);step=np.linalg.norm(w-hand)
                    if travel<=15 and step<=20 and abs(shade-s)<65:
                        cand.append((travel+.50*step+.042*abs(shade-s),w,c))
                if not cand:valid=False;break
                err,hand,ctr=min(cand,key=lambda v:v[0]);path_xy.append(hand);cost+=err
            if valid and np.linalg.norm(right-hand)<22 and np.linalg.norm((left-w0)-(right-hand))<22:
                options.append((np.linalg.norm(left-w0)+np.linalg.norm(right-hand)+cost/(b-a),np.array(path_xy)))
        if options:
            cost,xy=min(options,key=lambda v:v[0])
            if cost>40:continue
            for f in gap:
                t=(f-a)/(b-a);pt=xy[f-a]+(1-t)*(left-xy[0])+t*(right-xy[-1])
                track[f]=[*pt,(1-t)*track[a][2]+t*track[b][2],.3,'tracked-hand-inference']
    result=dict(Counter(v[4] for v in track.values()));result['missing']=n-len(track)
    path.write_text(json.dumps(dict(points=track,report=result),separators=(',',':')))
    print('BALL 5.2',result,flush=True)
if __name__=='__main__': main()
