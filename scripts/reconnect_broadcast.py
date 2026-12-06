"""Join short, spatially consistent same-rig occlusions with source-image support."""
import json,sys
from pathlib import Path
import numpy as np

def main():
    state=Path(sys.argv[1])
    path=state/'motion.json'
    doc=json.loads(path.read_text())
    poses=json.loads((state/'pose_fused.json').read_text())
    cam=np.load(state/'camera_fidelity.npz')
    E,K=cam['w2c'],cam['K']
    matches=[];before=sum(len(a['segments']) for a in doc['people'])
    for actor in doc['people']:
        kept=[]
        for segment in sorted(actor['segments'],key=lambda s:s['frames'][0]):
            if not kept:
                kept.append(segment);continue
            prev=kept[-1];a,b=prev['frames'][-1],segment['frames'][0]
            gap=b-a
            if not 1<=gap<=25:
                kept.append(segment);continue
            last,first=np.asarray(prev['joints'][-1]),np.asarray(segment['joints'][0])
            def root(j):return j[[15,16],:2].mean(axis=0)
            def vel(s,back):
                ix=-1 if back else 0
                iy=max(-len(s['frames']),-4) if back else min(len(s['frames'])-1,3)
                dt=s['frames'][ix]-s['frames'][iy]
                return (root(np.asarray(s['joints'][ix]))-root(np.asarray(s['joints'][iy])))/dt if dt else np.zeros(2)
            delta=root(first)-root(last)
            if np.linalg.norm(delta)>min(2.2,.31+.115*gap):
                kept.append(segment);continue
            expected=(vel(prev,True)+vel(segment,False))*.5*gap
            if np.linalg.norm(delta-expected)>.52+.057*gap:
                kept.append(segment);continue
            oks=[];costs=[]
            for f in range(a+1,b):
                alpha=(f-a)/gap
                joints=(1-alpha)*last+alpha*first
                xyz=joints[[5,6,11,12]].mean(axis=0)
                xy=K[f]@(E[f,:3,:3]@xyz+E[f,:3,3]);xy=xy[:2]/xy[2]
                obs=[]
                for p in poses[str(f)]:
                    x,y,w,h=p['box']
                    if p['score']<.4:continue
                    if actor['team']=='staff' and p.get('role_source')!='referee':continue
                    d=np.linalg.norm((xy-[x+w*.5,y+h*.48])/[max(w,.01),max(h,.01)])
                    obs.append(d)
                best=min(obs,default=9)
                oks.append(best<.45);costs.append(best)
            if gap>3 and (np.mean(oks)<.66 or np.median(costs)>.36):
                kept.append(segment);continue
            prev['frames']+=segment['frames'];prev['joints']+=segment['joints']
            matches.append({'rig':actor['id'],'a':a,'b':b,'supported_gap_frames':int(sum(oks))})
        actor['segments']=kept
    q=doc['report']
    q.update(pre_join_segments=before,post_join_segments=sum(len(a['segments']) for a in doc['people']),
             evidenced_joins=matches)
    path.write_text(json.dumps(doc,separators=(',',':')))
    print('JOINS',len(matches),before,q['post_join_segments'],flush=True)
if __name__=='__main__':main()
