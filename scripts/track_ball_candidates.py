"""Resolve basketball detections into continuous, evidence-labelled observations."""
import argparse,json,math
from pathlib import Path
import numpy as np

def select_clip(ids,candidates):
    cache={}
    back={}
    for step,i in enumerate(ids):
        for j,c in enumerate(candidates[i]):
            # Strong same-frame response and consistency in nearby source observations both matter.
            v=np.array(c["uv"])
            neighbors=sum(any(q["score"]>.24 and np.linalg.norm(v-np.array(q["uv"]))<=9+11*abs(k-i)
                              for q in candidates[k]) for k in ids[max(0,step-3):step+4] if k!=i and abs(k-i)<=4)
            own=.30+2.8*c["score"]+.13*neighbors-(.19 if c["sample"]=="tile" else 0.)
            best=own
            link=None
            for k in ids[max(0,step-13):step][::-1]:
                gap=i-k
                if gap>12:break
                for h,d in enumerate(candidates[k]):
                    x=np.array(d["uv"])
                    speed=np.linalg.norm(v-x)/gap
                    if speed>32.0 or (k,h) not in cache:continue
                    penalty=.073*speed+.12*(gap-1)+.20*abs(np.log(max(2.,c["diam"])/max(2.,d["diam"])))
                    p=back[k,h]
                    if p is not None:
                        prior=candidates[p[0]][p[1]]
                        v0=(x-np.array(prior["uv"]))/(k-p[0])
                        v1=(v-x)/gap
                        err=np.linalg.norm(v1-v0)
                        penalty+=.062*min(err,40.)
                    score=cache[k,h]+own-penalty
                    if score>best:best,link=score,(k,h)
            cache[i,j]=best;back[i,j]=link
    if not cache:return []
    q=max(cache,key=cache.__getitem__)
    end=[]
    while q is not None:
        end.append((q[0],candidates[q[0]][q[1]]))
        q=back[q]
    return end[::-1]

def build_track(detected,prior=None):
    candidates={}
    for f0,items in detected.items():
        f=int(f0)
        row=[]
        for d in items:
            if d["kind"]!="basketball":continue
            score=d["score"]
            x,y,w,h=d["box"]
            if score<.125 or not .57<w/max(h,.1)<1.73:
                continue
            row.append(dict(uv=[x+w*.5,y+h*.5],diam=(w+h)*.5,score=score,sample=d["sample"]))
        if not row and prior and str(f) in prior:
            x,y,d,c=prior[str(f)]
            if c>=.44:
                row.append(dict(uv=[x,y],diam=d,score=min(c,.56),sample="prior"))
        if row:candidates[f]=sorted(row,key=lambda v:-v["score"])[:4]
    ordered=sorted(candidates)
    cuts=[0]+[j for j in range(1,len(ordered)) if ordered[j]-ordered[j-1]>12]+[len(ordered)]
    tracks=[]
    for a,b in zip(cuts,cuts[1:]):
        # Cover both sides of any detection-free stretch rather than forcing a long jump.
        pending=[ordered[a:b]]
        while pending:
            ids=pending.pop()
            if not ids:continue
            seq=select_clip(ids,candidates)
            if not seq:continue
            if len(seq)>1 and (any(row["score"]>=.28 for _,row in seq) or len(seq)>=4):
                tracks.append(seq)
            elif seq[0][1]["score"]>.55:
                tracks.append(seq)
            used={f for f,_ in seq}
            left=[f for f in ids if f<min(used)]
            right=[f for f in ids if f>max(used)]
            if left:pending.append(left)
            if right:pending.append(right)
    tracks.sort(key=lambda seq:seq[0][0])
    output={}
    optical_observed=0
    bridged=0
    for seq in tracks:
        for j,(f,d) in enumerate(seq):
            output[f]=[*map(float,d["uv"]),float(d["diam"]),float(d["score"]),"detected"]
            optical_observed+=1
            if j==0:continue
            f0,d0=seq[j-1]
            gap=f-f0
            both=min(d["score"],d0["score"])
            if not 1<gap<=10 or both<.175:continue
            uv0=np.asarray(d0["uv"]);uv1=np.asarray(d["uv"])
            if np.linalg.norm(uv0-uv1)>gap*24.:continue
            # Bounded interpolation keeps projected positions faithful to both detections.
            for i in range(1,gap):
                s=i/gap
                u=uv0*(1-s)+uv1*s
                diam=d0["diam"]*(1-s)+d["diam"]*s
                output[f0+i]=[*u.tolist(),diam,float(both)*.7,"short-gap"]
                bridged+=1
    return output,dict(detected=optical_observed,interpolated=bridged,intervals=len(tracks),candidate_frames=len(candidates))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("detections",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--prior",type=Path)
    a=p.parse_args()
    e=json.loads(a.detections.read_text(encoding="utf-8"))
    base=json.loads(a.prior.read_text(encoding="utf-8"))["points"] if a.prior else None
    result,report=build_track(e,base)
    a.output.write_text(json.dumps(dict(points=result,report=report),separators=(",",":")),encoding="utf-8")
    print("BALL_PATH",report,flush=True)

