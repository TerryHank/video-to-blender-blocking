"""Reacquire missing ball positions using multiple detector scales and two-sided appearance tracking."""
import json,sys
from pathlib import Path
import cv2,numpy as np
from bodd_source import detections

def follow(imgs,a,b,anchor,velocity):
    direction=1 if b>a else -1
    uv=np.array(anchor[:2],float)
    template=cv2.getRectSubPix(imgs[a],(11,11),tuple(uv.astype(np.float32)))
    result={}
    if template.std()<7:return result
    vel=velocity*direction
    for i in range(a+direction,b+direction,direction):
        guess=uv+vel
        if (guess<4).any() or guess[0]>635 or guess[1]>355:break
        crop=cv2.getRectSubPix(imgs[i],(49,49),tuple(guess.astype(np.float32)))
        score=cv2.matchTemplate(crop,template,cv2.TM_CCOEFF_NORMED)
        _,ncc,_,peak=cv2.minMaxLoc(score)
        ex=guess+np.array(peak)-19
        if ncc<.63 or np.linalg.norm(ex-guess)>19:break
        vel=.55*(ex-uv)+.45*vel
        uv=ex
        result[i]=(uv.copy(),ncc)
    return result

def main():
    video,model,state=Path(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3])
    base=json.loads((state/'ball_evidence_final.json').read_text())
    old={int(f):v for f,v in base['points'].items()}
    poses=json.loads((state/'pose_medium.json').read_text())['poses']
    cap=cv2.VideoCapture(str(video))
    imgs=[]
    while True:
        ok,raw=cap.read()
        if not ok:break
        imgs.append(cv2.resize(raw,(640,360),interpolation=cv2.INTER_AREA))
    n=len(imgs)
    net=cv2.dnn.readNetFromONNX(str(model))
    cv2.setNumThreads(5)
    result=dict(old)
    keys=sorted(old)
    spans=list(zip([-1]+keys,keys+[n]))
    for a,b in spans:
        if b-a<=1:continue
        left=a in old; right=b in old
        va=(np.array(old[a][:2])-old[a-1][:2]) if a-1 in old else np.zeros(2)
        vb=(np.array(old[b+1][:2])-old[b][:2]) if b+1 in old else np.zeros(2)
        forw=follow(imgs,a,b-1,old[a],va) if left else {}
        back=follow(imgs,b,a+1,old[b],vb) if right else {}
        for f in range(a+1,b):
            if left and right:
                phase=(f-a)/(b-a)
                pred=(1-phase)*np.array(old[a][:2])+phase*np.array(old[b][:2])
            elif right:pred=np.array(old[b][:2])+(f-b)*vb
            else:pred=np.array(old[a][:2])+(f-a)*va
            center=np.clip(pred,[0,0],[639,359])
            opts=[]
            for span in (176,264,348):
                x,y=np.clip(np.round(center-span/2).astype(int),0,[640-span,360-span])
                cap.set(cv2.CAP_PROP_POS_FRAMES,f)
                ok,frame=cap.read()
                if not ok:raise RuntimeError(f)
                frame=cv2.resize(frame,(1280,720),interpolation=cv2.INTER_AREA)
                crop=frame[2*y:2*(y+span),2*x:2*(x+span)]
                chip=cv2.resize(crop,(704,704),interpolation=cv2.INTER_CUBIC)
                for row in detections(net,chip,704/(2*span),2*x,2*y,True):
                    xx,yy,w,h=row['box'];uv=np.array([xx+w/2,yy+h/2]);conf=row['score']
                    dist=np.linalg.norm(uv-center)
                    if conf>=.24 and dist<15+3.3*min(abs(a-f),abs(b-f)):
                        opts.append((conf-.006*dist,uv,(w+h)/2,conf))
            if opts:
                _,uv,diam,score=max(opts,key=lambda v:v[0])
                result[f]=[*uv,diam,score,'detected'];continue
            if f in forw and f in back and np.linalg.norm(forw[f][0]-back[f][0])<4.0:
                uv=(forw[f][0]+back[f][0])/2
                result[f]=[*uv,(old[a][2]+old[b][2])/2,min(forw[f][1],back[f][1]),'template-agreement'];continue
            # Infer a short occluded possession only if visible anchors and a measured wrist agree.
            if left and right and b-a<=13:
                hands=[pt[:2] for row in poses.get(str(f),[]) for pt in row['points'][9:11] if pt[2]>.55]
                if hands and min(np.linalg.norm(center-hand) for hand in hands)<12 and np.linalg.norm(np.array(old[a][:2])-old[b][:2])/(b-a)<12:
                    result[f]=[*center,(old[a][2]+old[b][2])/2,.38,'wrist-constrained-gap']
    from collections import Counter
    report=dict(Counter(v[4] for v in result.values()))
    report.update(prior_count=len(old),missing=n-len(result))
    (state/'ball_evidence_final.json').write_text(json.dumps(dict(points=result,report=report),separators=(',',':')))
    print('BALL RECOVERY',report,flush=True)
if __name__=='__main__':main()
