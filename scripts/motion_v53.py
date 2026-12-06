"""Reconcile actor tracks from original-video evidence and rebuild continuous editable motions."""
import json
import sys
from pathlib import Path

import numpy as np
from continuity53 import prepare,midpoint,heading


def observe_colors(poses,C,E,K,joints,frames,team):
    swatches=[]
    for t,j in zip(frames[::3],joints[::3]):
        torso=j[[5,6,11,12]].mean(axis=0)
        image=K[t]@(E[t,:3,:3]@torso+E[t,:3,3])
        u,v=image[:2]/image[2]
        options=[]
        for row in poses.get(str(t),[]):
            x,y,w,h=row['box']
            p=np.array(row['points'])[[5,6,11,12]]
            c=p[p[:,2]>.28,:2]
            obs=c.mean(axis=0) if len(c)>=2 else np.array([x+w*.5,y+h*.4])
            error=np.linalg.norm((obs-[u,v])/[max(w,8),max(h,20)])
            if error<.41:
                role=.16 if (team=='staff')!=(row.get('role_source')=='referee') else 0
                options.append((error+role,-row['score'],row.get('shirt',[0,0,135])))
        if options:swatches.append(min(options)[2])
    if swatches:return np.median(swatches,axis=0)
    return [0,26,170 if team=='light' else 115]

def main():
    state=Path(sys.argv[1])
    file=state/'motion.json'
    doc=json.loads(file.read_text(encoding='utf8'))
    pose=json.loads((state/'pose_fused.json').read_text(encoding='utf8'))
    cam=np.load(state/'camera_fidelity.npz')
    E,K,C=[cam[k] for k in ('w2c','K','C')]
    parts=[]
    for actor in doc['people']:
        for seg in actor['segments']:
            t=seg['frames'];p=np.array(seg['joints'])
            assert len(t)==len(p) and t==sorted(set(t))
            if len(t)<3:continue
            color=observe_colors(pose,C,E,K,p,t,actor['team'])
            parts.append(dict(source=actor['id'],team=actor['team'],frames=t,joints=p,color=color))
    support={}
    for t,observations in pose.items():
        rows=[]
        for row in observations:
            a,b,w,h=row['box']
            if row['score']<.32:continue
            rows.append([a,b,w,h])
        support[int(t)]=np.asarray(rows).reshape(-1,4)
    def support_across_gap(a,b):
        left,right=a['frames'][-1],b['frames'][0]
        if right<=left+1:return 1.
        p=midpoint(a['joints'][-1]);q=midpoint(b['joints'][0])
        valid=0;count=0
        for f in range(left+1,right,2):
            u=(f-left)/(right-left)
            xyz=p*(1-u)+q*u
            camera_point=E[f,:3,:3]@xyz+E[f,:3,3]
            pix=K[f]@camera_point
            x,y=pix[:2]/pix[2]
            boxes=support[f]
            if (.04*640<x<.96*640 and .06*360<y<.94*360):
                occ=(x>boxes[:,0]-.14*boxes[:,2])&(x<boxes[:,0]+1.14*boxes[:,2])
                occ&=(y>boxes[:,1]+.10*boxes[:,3])&(y<boxes[:,1]+.88*boxes[:,3])
                valid+=int(np.any(occ))
                count+=1
        return valid/max(1,count)
    actors,report=prepare(parts,support_across_gap)
    doc['people']=actors
    doc['report'].update(people=len(actors),continuity=report)
    file.write_text(json.dumps(doc,separators=(',',':')),encoding='utf8')
    print('SKILL 5.3',report,len(actors),flush=True)
if __name__=='__main__': main()

