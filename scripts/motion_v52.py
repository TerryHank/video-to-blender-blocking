"""Tracks and depth-assisted pose proxies from the original basketball frames."""
from pathlib import Path
import cv2,numpy as np,json,math,sys,sys
from scipy.optimize import linear_sum_assignment
from scipy.ndimage import median_filter,gaussian_filter1d

p=Path(sys.argv[1])
raw=json.loads((p/"pose_fused.json").read_text())
data=np.load(p/"camera_fidelity.npz")
cam={"B":15.24,"L":28.6512,"mount":data["C"].tolist(),"tracks":[{"frame":int(i),"R":data["w2c"][i,:3,:3].tolist(),"f":float(data["K"][i,0,0])} for i in data["frame"]]}
depth=json.loads((p/"fidelity_depth_hints.json").read_text())
B,L=cam["B"],cam["L"]
C=np.array(cam["mount"])
times=np.array([t["frame"] for t in cam["tracks"]])
from pose_stability52 import fused_anchor,stabilize
depth_roots=json.loads((p/"depth_roots.json").read_text())["torso"]
root_depth_used=0
tracks={}
uid=0
relative_depth_used=0
def info(f):
    a=np.searchsorted(times,f)
    a=min(len(times)-1,a)
    if a and abs(f-times[a-1])<abs(f-times[a]):a-=1
    row=cam["tracks"][a]
    return (np.array(row["R"]),row["f"])
def ray(xy,R,f):
    return np.array([(xy[0]-320)/f,(xy[1]-180)/f,1.])@R
def plane_xy(xy,R,f):
    r=ray(xy,R,f)
    if r[2]>=-.015:return None
    return (C-C[2]*r/r[2])[:2]
def fixjoints(item):
    box=item["box"]
    x,y,w,h=box
    a=np.array(item["points"],dtype=float)
    # Actual observations are retained. Low-confidence / hidden parts use bounded body proportions.
    defaults=np.array([[.5,.128],[.47,.11],[.53,.11],[.39,.145],[.61,.145],
                       [.31,.268],[.69,.268],[.23,.44],[.77,.44],[.24,.58],[.76,.58],
                       [.40,.59],[.60,.59],[.36,.76],[.64,.76],[.32,.945],[.68,.945]])
    guess=defaults*[w,h]+[x,y]
    cond=(a[:,2]<.26)|(a[:,0]<-6)|(a[:,0]>646)|(a[:,1]<-5)|(a[:,1]>362)
    a[cond,:2]=guess[cond]
    return a
def proxy(f,it,idx,R,lens):
    global relative_depth_used,root_depth_used
    box=it["box"]
    x,y,w,h=box
    if h<21 or y+h>360 or y+h<98 or w>h*1.28 or y+h>335 and x+w/2>450:
        return None
    pts=fixjoints(it)
    ankles=pts[[15,16]]
    rawfeet=ankles[ankles[:,2]>.36,:2]
    if not len(rawfeet):
        rawfeet=[[x+w/2,y+h]]
    rawfeet=np.array(rawfeet)
    # The lower of the visible ankles supports the root; both visible ankles still remain editable.
    highest=rawfeet[np.argmax(rawfeet[:,1])]
    anchor=plane_xy(highest,R,lens)
    official=it.get("role_source")=="referee"
    if anchor is None or abs(anchor[0])>L/2+(1.7 if official else .72) or abs(anchor[1])>B/2+(2.8 if official else .68):return None
    anchor,used=fused_anchor(anchor,pts,depth_roots[f][idx],lens,R,C,ankles)
    root_depth_used+=int(used)
    n=anchor-C[:2];n/=max(.001,np.linalg.norm(n))
    real=[]
    ratios=depth["ratios"].get(str(f),[])
    ratios=ratios[idx] if idx<len(ratios) else [None]*17
    for j,point in enumerate(pts):
        r=ray(point,R,lens)
        disp=n@(anchor-C[:2])/max(.15,n@r[:2])
        if j in (7,8,9,10,13,14) and ratios[j] is not None:
            delta=float(np.clip(disp*(ratios[j]-1)*.235,-.25,.25))
            disp+=delta
            relative_depth_used+=1
        pos=C+disp*r
        pos[2]=np.clip(pos[2],.045,2.65)
        real.append(pos)
    real=np.array(real)
    minz=min(real[15,2],real[16,2])
    real[[15,16],2]-=max(0,minz-.075)
    if real[0,2]<1.05:return None
    if it.get("shirt",[0,0,0])[0]>88 and it.get("shirt",[0,0,0])[1]>62:
        tint=min(it["light"],126.)
    else:tint=it["light"]
    return dict(xy=anchor,joints=real,light=tint,score=it["score"],official=official,pose_source=it.get("pose_source","unclassified"),
                wrist=pts[[9,10],:2],foot_pixel=highest,frame=f)
for fstr,items in sorted(raw.items(),key=lambda a:int(a[0])):
    f=int(fstr)
    R,fl=info(f)
    samples=[s for j,it in enumerate(items) if (s:=proxy(f,it,j,R,fl))]
    active=[k for k,v in tracks.items() if 1<=f-v[-1]["frame"]<=27]
    used=set()
    if active and samples:
        cost=np.full((len(active),len(samples)),999.)
        for k,id in enumerate(active):
            s=tracks[id]
            t=s[-1]
            dt=f-t["frame"]
            pred=t["xy"].copy()
            if len(s)>1:
                dw=t["xy"]-s[-2]["xy"]
                ds=max(1,t["frame"]-s[-2]["frame"])
                pred+=dw*min(2.8,dt/ds)*.74
            med=float(np.median([a["light"] for a in s[-7:]]))
            for j,v in enumerate(samples):
                dist=np.linalg.norm(v["xy"]-pred)
                penalty=.70 if (med>146)!=(v["light"]>146) else .0
                shape_a=t["joints"][[5,6,11,12,13,14],:]-t["joints"][11,:]
                shape_b=v["joints"][[5,6,11,12,13,14],:]-v["joints"][11,:]
                pose_cost=min(.65,float(np.median(np.linalg.norm(shape_a-shape_b,axis=1))))
                if dist<.68+.135*dt:
                    cost[k,j]=dist+.48*pose_cost+penalty+abs(v["light"]-med)*.0012+(1.28 if v["official"]!=t["official"] else 0.)
        left,right=linear_sum_assignment(cost)
        for a,b in zip(left,right):
            if cost[a,b]>=990:continue
            tracks[active[a]].append(samples[b]);used.add(b)
    for j,s in enumerate(samples):
        if j in used:continue
        if s["score"]<.29:continue
        tracks[uid]=[s];uid+=1
# Link short occlusions with world-distance and color continuity across the same court.
changed=True
while changed:
    changed=False
    seq=sorted(tracks,key=lambda k:tracks[k][0]["frame"])
    for k in seq:
        a=tracks.get(k)
        if not a or len(a)<3:continue
        last=a[-1]
        maybe=[]
        color=float(np.median([s["light"] for s in a[-8:]]))
        for j in seq:
            if j==k or j not in tracks:continue
            b=tracks[j];start=b[0];dt=start["frame"]-last["frame"]
            if not 0<dt<=38 or len(b)<3:continue
            col=float(np.median([s["light"] for s in b[:8]]))
            d=np.linalg.norm(start["xy"]-last["xy"])
            if start["official"]==last["official"] and (col>=146)==(color>=146) and d<.50+.074*dt:maybe.append((d+dt*.021,j))
        if maybe:
            _,bind=min(maybe);tracks[k]+=tracks.pop(bind);changed=True
kept={k:v for k,v in tracks.items() if len(v)>=8 and v[-1]["frame"]-v[0]["frame"]>=21}
people=[]
mask=np.zeros(len(times),dtype=int)
for k,seq in kept.items():
    ix=np.array([s["frame"] for s in seq])
    xyz=np.array([s["joints"] for s in seq])
    xyz=stabilize(ix,xyz)
    light=float(np.median([s["light"] for s in seq]))
    segments=[]
    first=0
    for j in range(1,len(seq)+1):
        if j<len(seq):
            gap=ix[j]-ix[j-1]
            displacement=np.linalg.norm(seq[j]["xy"]-seq[j-1]["xy"])
            same_role=seq[j]["official"]==seq[j-1]["official"]
            shirt_error=abs(seq[j]["light"]-seq[j-1]["light"])
            if gap<=10 or (gap<=21 and same_role and shirt_error<35 and displacement<.28+.085*gap):
                continue
        if j-first>=3:
            mask[ix[first]:ix[j-1]+1]+=1
            take=np.unique(np.r_[first,np.arange(first,j,2),j-1])
            segments.append({"frames":ix[take].tolist(),"joints":xyz[take].round(4).tolist()})
        first=j
    if segments:
        team="staff" if sum(bool(s["official"]) for s in seq)>.51*len(seq) else "light" if light>=147 else "dark"
        people.append({"id":k,"team":team,"segments":segments})

# Use dense detector observations, then optimize just the depth along each measured screen ray.
from scipy.optimize import lsq_linear
from scipy.sparse import coo_matrix
obs=json.loads((p/"ball_evidence_final.json").read_text(encoding="utf-8"))
wrist_by={}
for player in people:
    for s in player["segments"]:
        ii=np.array(s["frames"])
        kk=np.array(s["joints"])[:,[9,10],:]
        for f in range(ii[0],ii[-1]+1):
            xy=np.stack([np.interp(f,ii,kk[:,joint,k]) for joint in range(2) for k in range(3)]).reshape(2,3)
            wrist_by.setdefault(f,[]).extend(xy)
w=np.array([28.65/2+1.7,15.24/2+2.1,5.65])
lo_world=np.array([-w[0],-w[1],.128])
hi_world=w
rim=np.array([[s*(L/2-1.575),0,3.048] for s in (-1,1)])
picked={}
for f0,(u,v,d,prob,status) in obs["points"].items():
    f=int(f0);R,fl=info(f)
    world_ray=ray((u,v),R,fl)
    source_radius=.241*fl/max(4.2,d)
    lower=10.;upper=68.
    for j in range(3):
        if abs(world_ray[j])<1e-6:continue
        low=(lo_world[j]-C[j])/world_ray[j]
        high=(hi_world[j]-C[j])/world_ray[j]
        lower=max(lower,min(low,high))
        upper=min(upper,max(low,high))
    if lower>=upper-.01:
        continue
    want=float(np.clip(source_radius,lower,upper));weight=.75
    opts=[]
    objects=wrist_by.get(f,[])
    if objects:objects=np.concatenate([np.array(objects),rim],axis=0)
    else:objects=rim
    q=(objects-C)@R.T
    uv=q[:,:2]/np.maximum(q[:,2:],.01)*fl+[320,180]
    error=np.linalg.norm(uv-[u,v],axis=1)
    j=int(np.argmin(error))
    # Near a real hand or the rim, keep the same measured screen ray and refine only depth.
    if error[j]<15 and q[j,2]>0:
        blend=min(.90,.88-error[j]*.036)
        want=float(np.clip((1-blend)*want+blend*q[j,2],lower,upper))
        weight=.90+blend
    if status!="detected":weight*=.57
    picked[f]=(world_ray,want,weight,lower,upper,status)
groups=[];current=[]
for f in sorted(picked):
    if current and f!=current[-1]+1:
        groups.append(current);current=[]
    current.append(f)
if current:groups.append(current)
bseq=[]
for g in groups:
    vals=[picked[f] for f in g]
    n=len(vals)
    V=np.stack([v[0] for v in vals])
    weights=np.array([v[2] for v in vals])
    wanted=np.array([v[1] for v in vals])
    low=np.array([v[3] for v in vals])
    high=np.array([v[4] for v in vals])
    r=list(range(n));c=list(range(n));a=weights.tolist()
    rhs=(weights*wanted).tolist()
    index=n
    for i in range(1,n-1):
        for dim in range(3):
            for j,z in zip(range(i-1,i+2),(1.,-2.,1.)):
                r.append(index);c.append(j);a.append(z*V[j,dim]*1.4)
            rhs.append(0.)
            index+=1
    mat=coo_matrix((a,(r,c)),shape=(index,n)).tocsr()
    depth_s=lsq_linear(mat,np.asarray(rhs),bounds=(low,high),max_iter=55,lsmr_tol="auto").x
    xyz=V*depth_s[:,None]+C
    bseq.append(dict(frames=g,coords=xyz.round(4).tolist()))
ball_marks={}

# Keep the editing rig roster compact. Concurrent evidence is never merged onto one rig.
slot_capacity={"light":5,"dark":5,"staff":3}
slots=[dict(id=i,team=team,segments=[],last_frame=-100,last_pos=None)
       for j,(team,cap) in enumerate(slot_capacity.items()) for i in range(sum(list(slot_capacity.values())[:j]),sum(list(slot_capacity.values())[:j])+cap)]
items=[]
for person in people:
    for seg in person["segments"]:
        f=seg["frames"];pts=np.asarray(seg["joints"])
        if len(f)<4:continue
        # Prefer continuity and longer observed segments when multiple short detections intersect.
        items.append((f[0],-len(f),person["team"],seg,pts[[0,-1],:,:2].mean(axis=1)))
items.sort(key=lambda s:(s[0],s[1]))
ignored=0
for start,neg,team,seg,xy in items:
    # Free slots in this team are preferred. Staff slots provide distinct editability for ambiguous jerseys.
    avail=[]
    for offset,t0 in enumerate(seg["frames"]):
        if len(seg["frames"])-offset<4:break
        if offset and t0-start>30:break
        anchor_xy=np.asarray(seg["joints"][offset])[:,:2].mean(axis=0)
        compatible=[o for o in slots if o["last_frame"]<t0 and (o["last_pos"] is None or
            t0-o["last_frame"]>8 or np.linalg.norm(anchor_xy-o["last_pos"])<.42+.13*(t0-o["last_frame"]))]
        avail=[o for o in compatible if o["team"]==team] or compatible
        if avail:
            if offset:
                seg={key:values[offset:] for key,values in seg.items()}
                start=t0
                xy=xy.copy()
                xy[0]=anchor_xy
            break
    if not avail:
        ignored+=1;continue
    def cost(o):
        if o["last_pos"] is None:return 3.15
        gap=start-o["last_frame"]
        return float(np.linalg.norm(xy[0]-o["last_pos"]))*.65+min(2.2,gap*.018)
    o=min(avail,key=cost)
    o["segments"].append(seg);o["last_frame"]=seg["frames"][-1];o["last_pos"]=xy[1]
stable=[{k:v for k,v in o.items() if k not in ("last_frame","last_pos")} for o in slots if o["segments"]]
shown=np.zeros(len(times),dtype=int)
for o in stable:
 for seg in o["segments"]:shown[seg["frames"][0]:seg["frames"][-1]+1]+=1
initial_tracks=len(people)
people=stable
mask=shown
ball_frames=sum(s["frames"][-1]-s["frames"][0]+1 for s in bseq)
report=dict(people=len(people),person_coverage=int(np.count_nonzero(mask)),person_median=float(np.median(mask)),person_p10=float(np.percentile(mask,10)),tracklets=initial_tracks,unbound_segments=ignored,
            root_observations_using_depth=root_depth_used,depth_hints_used=relative_depth_used,ball_supported_frames=ball_frames,
            ball_intervals=len(bseq),ball_detected=int(sum(v[-1]=="detected" for v in picked.values())),ball_short_gap=int(sum(v[-1]=="short-gap" for v in picked.values())),ball_points_before_3d_filter=len(obs["points"]))
(p/"motion.json").write_text(json.dumps(dict(people=people,ball=bseq,report=report),separators=(",",":")),encoding="utf-8")
print("MOTION",report,flush=True)

