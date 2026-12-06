"""Fuse sport-specific actor boxes with source pose observations at matching times."""
import argparse,copy,json,sys
from pathlib import Path
import cv2,numpy as np
from scipy.optimize import linear_sum_assignment

TEMPLATE=np.array([[.5,.12],[.47,.10],[.53,.10],[.41,.13],[.59,.13],
                   [.33,.26],[.67,.26],[.27,.45],[.73,.45],[.25,.62],[.75,.62],
                   [.40,.59],[.60,.59],[.37,.76],[.63,.76],[.34,.946],[.66,.946]])
def iou(a,b):
    x,y,w,h=a;p,q,r,s=b
    u=max(0,min(x+w,p+r)-max(x,p))
    v=max(0,min(y+h,q+s)-max(y,q))
    return u*v/max(.01,w*h+r*s-u*v)

def templates(actor,img):
    x,y,w,h=actor["box"]
    row=np.column_stack([TEMPLATE*[w,h]+[x,y],np.full(17,.16)])
    data={"box":actor["box"],"points":row.tolist(),"score":actor["score"],
          "role_source":actor["kind"],"pose_source":"box-proxy"}
    return appearance(data,img)

def appearance(row,img):
    x,y,w,h=row["box"]
    q=np.asarray(row["points"])
    good=q[[5,6,11,12]][q[[5,6,11,12],2]>.20]
    if len(good)>=3:
        c=good[:,:2].mean(axis=0)
        c[1]=.65*c[1]+.35*(y+h*.35)
    else:c=np.array([x+.5*w,y+h*.38])
    x0=max(0,int(c[0]-w*.17));x1=min(img.shape[1],int(c[0]+w*.17)+1)
    y0=max(0,int(c[1]-h*.10));y1=min(img.shape[0],int(c[1]+h*.10)+1)
    hsv=img[y0:y1,x0:x1]
    if hsv.size:
        light=float(np.median(hsv[:,:,2]))
        t=[float(x) for x in np.median(hsv,axis=(0,1))]
    else:light=138.;t=[0.,0.,138.]
    row.update(light=light,shirt=t)
    return row

def choose(actors,allposes):
    n=len(actors);m=len(allposes)
    matches={}
    if n and m:
        cost=np.full((n,m),200.)
        for i,a in enumerate(actors):
            au=np.asarray(a["box"]);c=au[:2]+.5*au[2:]
            for j,b in enumerate(allposes):
                bu=np.asarray(b["box"]);d=bu[:2]+.5*bu[2:]
                u=iou(au,bu)
                e=float(np.linalg.norm(c-d))
                if u<.255 or e>max(13.,.39*au[3]):continue
                conf=float(np.mean(np.asarray(b["points"])[[5,6,9,10,11,12,15,16],2]))
                penalty=.03 if b["pose_source"]=="tiled" else 0.
                cost[i,j]=1.-u+.006*e-.22*conf+penalty
        li,ri=linear_sum_assignment(cost)
        for k,j in zip(li,ri):
            if cost[k,j]<1.05:matches[k]=j
    return matches

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("source","actor_boxes","strong_pose","tiled_pose","output"):cli.add_argument(name,type=Path)
    a=cli.parse_args()
    cap=cv2.VideoCapture(str(a.source))
    boxes=json.loads(a.actor_boxes.read_text(encoding="utf-8"))
    strong=json.loads(a.strong_pose.read_text(encoding="utf-8"))
    small=json.loads(a.tiled_pose.read_text(encoding="utf-8"))
    all_reports={}
    from collections import Counter
    counter=Counter()
    for f in sorted(int(s) for s in strong["poses"]):
        cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,im=cap.read()
        if not ok:raise RuntimeError(f)
        im=cv2.resize(im,(640,360),interpolation=cv2.INTER_AREA)
        hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
        actors=[a for a in boxes.get(str(f),[]) if a["kind"] in ("player","referee") and a["score"]>.33]
        allposes=[dict(s,pose_source="medium") for s in strong["poses"].get(str(f),[])]
        # Do not give the same body more than one independent pose candidate.
        for row in small.get(str(f),[]):
            if not any(iou(row["box"],z["box"])>.51 for z in allposes):
                allposes.append(dict(row,pose_source="tiled"))
        matched=choose(actors,allposes)
        rows=[]
        for i,box in enumerate(actors):
            if i in matched:
                p=copy.deepcopy(allposes[matched[i]])
                p["role_source"]=box["kind"]
                p["score"]=max(p["score"],box["score"])
                appearance(p,hsv)
            elif box["score"]>.47:
                p=templates(box,hsv)
            else:continue
            p["box_score"]=box["score"]
            rows.append(p);counter[p["pose_source"]]+=1
        # Keep genuine unspecialized pose hits that are on the court; later it applies world-space bounds.
        for j,row in enumerate(allposes):
            if j in matched.values() or row["score"]<.43 or any(iou(row["box"],b["box"])>.37 for b in rows):continue
            placeholder=dict(row,role_source="player",box_score=float(row["score"])*.6)
            rows.append(placeholder);counter[placeholder["pose_source"]]+=1
        all_reports[f]=rows
    a.output.write_text(json.dumps(all_reports,separators=(",",":")),encoding="utf-8")
    print("FUSION",len(all_reports),dict(counter),flush=True)
if __name__=="__main__":main()

