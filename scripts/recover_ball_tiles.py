"""Search the full image in overlapping native-resolution crops for unsupported frames."""
import itertools,json,sys
from pathlib import Path
import cv2,numpy as np
from bodd_source import detections

def main():
    video,model,state=map(Path,sys.argv[1:])
    path=state/'ball_evidence_final.json'
    track={int(t):v for t,v in json.loads(path.read_text())['points'].items()}
    pose=json.loads((state/'pose_medium.json').read_text())['poses']
    cap=cv2.VideoCapture(str(video));n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    net=cv2.dnn.readNetFromONNX(str(model));cv2.setNumThreads(6)
    candidates={}
    for f in range(n):
        if not cap.grab():raise RuntimeError(f)
        if f in track:continue
        ok,img=cap.retrieve()
        if not ok:raise RuntimeError(f)
        img=cv2.resize(img,(1280,720))
        per=[]
        for width in (416,568):
            xs=np.linspace(0,1280-width,int(np.ceil((1280-width)/(.86*width)))+1).round().astype(int)
            ys=np.linspace(0,720-width,2).round().astype(int)
            for y in ys:
                for x in xs:
                    tile=cv2.resize(img[y:y+width,x:x+width],(704,704),interpolation=cv2.INTER_CUBIC)
                    for d in detections(net,tile,704/width,x,y,True):
                        u,v,w,h=d['box'];point=np.array([u+w/2,v+h/2])
                        if d['score']>.20 and .58<w/h<1.68:
                            per.append((point,(w+h)/2,d['score'],width))
        candidates[f]=per
    for f,options in candidates.items():
        nearby=[i for i in track if abs(i-f)<=14 and track[i][4]=='detected']
        top=None
        for xy,diam,conf,width in options:
            votes=sum(other!=width and np.linalg.norm(p-xy)<4 for p,_,_,other in options)
            support=sum(any(np.linalg.norm(p-xy)<7+8*abs(j-f) for p,_,c,_ in candidates.get(j,[]) if c>.22) for j in (f-2,f-1,f+1,f+2))
            adjacent=any(np.linalg.norm(np.array(track[j][:2])-xy)<9+12*abs(j-f) for j in nearby)
            if not ((votes and support>=1 and conf>.31) or (support>=2 and conf>.43) or (adjacent and votes and conf>.27)):continue
            rank=conf+.15*min(1,votes)+.08*support+.14*adjacent
            if top is None or rank>top[0]:top=(rank,[*xy,diam,conf,'tile-detected'])
        if top:track[f]=top[1]
    measured={f:v for f,v in track.items() if v[4] in ('detected','tile-detected','template-agreement')}
    for missing,group in itertools.groupby(range(n),lambda f:f not in track):
        ids=list(group)
        if not missing:continue
        a,b=ids[0]-1,ids[-1]+1
        if a<0 or b>=n or b-a>19:continue
        near_a=sorted((i for i in measured if a-6<=i<=a))
        near_b=sorted((i for i in measured if b<=i<=b+6))
        if len(near_a)<2 or len(near_b)<2:continue
        aa,bb=near_a[-1],near_b[0]
        if bb-aa>20:continue
        pa=np.array(measured[aa][:2]);pb=np.array(measured[bb][:2]);v=(pb-pa)/(bb-aa)
        va=(pa-measured[near_a[0]][:2])/(aa-near_a[0])
        vb=(np.array(measured[near_b[-1]][:2])-pb)/(near_b[-1]-bb)
        if np.linalg.norm(v)>19:continue
        pts={i:(pa+(i-aa)*v) for i in ids}
        close=[]
        for i,pt in pts.items():
            hands=[q[:2] for p in pose.get(str(i),[]) for q in p['points'][9:11] if q[2]>.43]
            close.append(bool(hands) and min(np.linalg.norm(pt-hand) for hand in hands)<19)
        if np.mean(close)>.65 and np.linalg.norm(v)<9:
            method='wrist-constrained-gap'
        elif np.linalg.norm(va-v)<4.2 and np.linalg.norm(vb-v)<4.2 and bb-aa<=14:
            method='motion-constrained-gap'
        else:continue
        for i,pt in pts.items():
            track[i]=[*pt,(measured[aa][2]+measured[bb][2])/2,.33,method]
    from collections import Counter
    counts=dict(Counter(v[4] for v in track.values()))
    counts['missing']=n-len(track)
    path.write_text(json.dumps(dict(points=track,report=counts),separators=(',',':')))
    print('FINAL BALL',counts,flush=True)
if __name__=='__main__':main()
