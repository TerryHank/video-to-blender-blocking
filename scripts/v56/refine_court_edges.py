"""Refine a broadcast matchmove from source-only court edge evidence."""
import argparse, json, math, time
from pathlib import Path
import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

L=94*.3048
B=50*.3048
E=19*.3048
Y=8*.3048
CX,CY=320.,180.
W,H=640,360
STEP=3

def plan():
    P=[];A=[];types=[]
    def edge(a,b,normal,kind,n):
        for u in np.linspace(.07,.93,n):
            z=np.asarray(a)*(1-u)+np.asarray(b)*u
            P.append([z[0],z[1],0.])
            A.append([normal[0],normal[1],0.])
            types.append(kind)
    for s in [-1,1]:
        x0=s*L/2
        x1=s*(L/2-E)
        edge((x0,Y),(x1,Y),(0.,-1.),0,16)
        edge((x0,-Y),(x1,-Y),(0.,1.),0,16)
        edge((x1,-Y),(x1,Y),(float(s),0.),0,17)
        edge((x0,-Y),(x0,Y),(float(s),0.),3,11)
    edge((-L/2,B/2),(L/2,B/2),(0.,-1.),1,48)
    edge((0.,-B/2),(0.,B/2),(1.,0.),2,30)
    return np.array(P),np.array(A),np.array(types)

def project(X,C,R,f):
    v=(X-C)@R.T
    return v[:,:2]/np.maximum(.01,v[:,2:3])*f+[CX,CY]

def sample(im,coords):
    q=coords.reshape(-1,2).astype(np.float32)
    z=cv2.remap(im,q[:,0].reshape(-1,1),q[:,1].reshape(-1,1),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT).ravel()
    return z.reshape(coords.shape[:-1])

def evidence_maps(img):
    hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV)
    ch,s,v=cv2.split(hsv)
    blue=((ch>=95)&(ch<=133)&(s>=59)&(v<=156)&(v>=14)).astype(np.float32)
    wood=((ch<=36)&(ch>1)&(s>=15)&(s<166)&(v>133)).astype(np.float32)
    white=((s<87)&(v>=168)).astype(np.float32)
    maps=[cv2.GaussianBlur(x,(5,5),.72) for x in (blue,wood,white)]
    return maps,hsv

def foreground_mask(values):
    m=np.zeros((H,W),np.uint8)
    for a in values:
        if a.get("score",0)<.30:continue
        x,y,ww,hh=a["box"]
        if y<52 and y+hh<105:continue
        x0,y0=max(0,int(x)-4),max(0,int(y)-5)
        x1,y1=min(W-1,int(x+ww)+4),min(H-1,int(y+hh)+4)
        if x1>x0 and y1>y0:cv2.rectangle(m,(x0,y0),(x1,y1),255,-1)
    m[280:340,467:624]=255
    return m.astype(np.float32)/255.

def rim_point(hsv,projected):
    x,y=projected
    if not 22<x<618 or not 24<y<152:return None
    x0,y0=max(0,round(x)-32),max(0,round(y)-21)
    x1,y1=min(W,round(x)+33),min(H,round(y)+22)
    ch,s,v=cv2.split(hsv[y0:y1,x0:x1])
    orange=(((ch<=20)|(ch>=176))&(s>=123)&(v>=106)).astype(np.uint8)
    n,labels,stats,centers=cv2.connectedComponentsWithStats(orange)
    options=[]
    for i in range(1,n):
        a,b,w,h,area=stats[i]
        if not 5<=w<=31 or not 2<=h<=11 or area<7 or not 1.45<w/h<11:continue
        true=centers[i]+[x0,y0]
        score=np.hypot(true[0]-x,1.6*(true[1]-y))
        # Avoid the red ad rectangle behind the rim, which fills its bounding box.
        fill=area/max(1,w*h)
        score+=2.5*abs(math.log(w/13))+(4 if fill>.84 and h>=5 else 0)
        if score<33:
            options.append((score,true))
    if options:return min(options,key=lambda a:a[0])[1]
    return None

P,A,KIND=plan()
RIMS=np.array([(s*(L/2-1.575),0.,3.048) for s in (-1,1)])
OFS=np.arange(-26,27,dtype=float)

def edge_pairs(maps,blocked,C,R,f,wide=False):
    blue,wood,white=maps
    uv=project(P,C,R,f)
    directions=project(P+A*.20,C,R,f)-uv
    unit=directions/np.maximum(.001,np.linalg.norm(directions,axis=1))[:,None]
    check=(uv[:,0]>-15)&(uv[:,0]<W+15)&(uv[:,1]>48)&(uv[:,1]<H-4)
    i=np.flatnonzero(check)
    if not len(i):return None
    u=uv[i];n=unit[i];k=KIND[i]
    offsets=OFS if wide else OFS[6:-6]
    coords=u[:,None,:]+n[:,None,:]*offsets[None,:,None]
    inside=coords+n[:,None,:]*3.
    outside=coords-n[:,None,:]*3.
    overlap=(coords[:,:,0]>5)&(coords[:,:,0]<W-5)&(coords[:,:,1]>62)&(coords[:,:,1]<H-9)
    occurrence=sample(blocked,coords)
    overlap&=occurrence<.1
    score=np.full(coords.shape[:2],-4.,dtype=np.float32)
    for z in range(4):
        rows=k==z
        if not rows.any():continue
        ins=inside[rows];ext=outside[rows];lc=coords[rows]
        bi=sample(blue,ins);bo=sample(blue,ext)
        wi=sample(wood,ins);wo=sample(wood,ext)
        wh=sample(white,lc);wl=sample(white,ins);wr=sample(white,ext)
        if z==0:
            sc=(bi-bo)*(.42+.58*wo)
        elif z==1:
            sc=(wi-wo)*(.46+.54*np.maximum(bo,1.-wo))
        elif z==2:
            sc=(wh-(wl+wr)*.58)*(.27+.73*np.maximum(bi*bo,wi*wo))
        else:
            sc=(wh-(wl+wr)*.57)*(.39+.61*bi*bo)
        score[rows]=sc
    score[~overlap]=-4
    score-=np.abs(offsets)[None,:]*.006
    which=score.argmax(axis=1)
    best=score[np.arange(len(i)),which]
    keep=best>np.take([.30,.30,.22,.26],k)
    if int(keep.sum())<14:return None
    # Parabolic subpixel interpolation in the court-line normal direction.
    left=score[np.arange(len(i)),np.maximum(0,which-1)]
    right=score[np.arange(len(i)),np.minimum(len(offsets)-1,which+1)]
    denom=left-2*best+right
    fraction=np.divide(.5*(left-right),denom,out=np.zeros_like(best),where=abs(denom)>.04)
    d=offsets[which]+np.clip(fraction,-.52,.52)
    nu=n[keep]
    target=u[keep]+d[keep,None]*nu
    weight=np.sqrt(np.clip(best[keep],.03,1.))
    return P[i[keep]],target,nu,weight,k[keep],d[keep]

def solve_one(prior,img,poses,C):
    maps,hsv=evidence_maps(img)
    block=foreground_mask(poses)
    cur=prior.copy()
    counts=[0,0,0,0,0]
    med=0.
    for iteration in range(2):
        R=Rotation.from_rotvec(cur[:3]).as_matrix()
        pairs=edge_pairs(maps,block,C,R,cur[3],wide=iteration==0)
        if pairs is None:break
        xyz,uv,n,weight,kind,d=pairs
        diversity=np.linalg.svd(n,compute_uv=False)
        if diversity[-1]<2.0:break
        raw=[]
        for x,point in zip(RIMS,project(RIMS,C,R,cur[3])):
            seen=rim_point(hsv,point)
            if seen is not None:raw.append((x,seen))
        obs=np.bincount(kind,minlength=4)
        counts=[*map(int,obs),len(raw)]
        med=float(np.median(abs(d)))
        def fun(b):
            r=Rotation.from_rotvec(b[:3]).as_matrix()
            predicted=project(xyz,C,r,b[3])
            res=np.sum((predicted-uv)*n,axis=1)*weight
            more=[res,np.r_[(b[:3]-prior[:3])*22.,(b[3]-prior[3])*.017]]
            if raw:
                world=np.stack([x[0] for x in raw]);point=np.stack([x[1] for x in raw])
                more.append((project(world,C,r,b[3])-point).ravel()*.70)
            return np.concatenate(more)
        lo=np.r_[prior[:3]-.096,max(350,prior[3]*.83)]
        hi=np.r_[prior[:3]+.096,min(2500,prior[3]*1.19)]
        fit=least_squares(fun,np.clip(cur,lo+.000001,hi-.000001),bounds=(lo,hi),
            loss="soft_l1",f_scale=2.5,max_nfev=18)
        cur=fit.x
    return cur,counts,med

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for q in ("video","coarse_camera","poses","timeline","output"):cli.add_argument(q,type=Path)
    a=cli.parse_args()
    meta=json.loads(a.timeline.read_text(encoding="utf-8-sig"))
    toss=set(meta["flash_frames"])
    with np.load(a.coarse_camera) as d:
        w2c=d["w2c"];K=d["K"];C=d["C"]
    n=len(w2c)
    raw=json.loads(a.poses.read_text(encoding="utf-8"))
    state0=np.column_stack((Rotation.from_matrix(w2c[:,:3,:3]).as_rotvec(),K[:,0,0]))
    samples=sorted({*range(0,n,STEP),n-1}-toss)
    wanted=set(samples)
    result=[];audit=[]
    cap=cv2.VideoCapture(str(a.video))
    cv2.setNumThreads(5)
    tic=time.perf_counter()
    for i in range(n):
        if not cap.grab():raise RuntimeError(f"Input ended at {i}")
        if i not in wanted:continue
        ok,frame=cap.retrieve()
        if not ok:raise RuntimeError(f"Input frame {i} unreadable")
        bgr=cv2.resize(frame,(W,H),interpolation=cv2.INTER_AREA)
        new,counts,med=solve_one(state0[i],bgr,raw.get(str(i//3*3),[]),C)
        result.append(new)
        audit.append(dict(frame=i,paint=counts[0],far_sideline=counts[1],midline=counts[2],baseline=counts[3],
                          rim=counts[4],initial_normal_median=med))
        if i%150==0:print("REFINED",i,counts,round(time.perf_counter()-tic,1),flush=True)
    result=gaussian_filter1d(np.array(result),.67,axis=0,mode="nearest")
    x=np.arange(n)
    dense_R=Slerp(samples,Rotation.from_rotvec(result[:,:3]))(x).as_matrix()
    dense_f=PchipInterpolator(samples,result[:,3])(x)
    E=np.tile(np.eye(4),(n,1,1))
    E[:,:3,:3]=dense_R;E[:,:3,3]=-np.einsum("fij,j->fi",dense_R,C)
    k=K.copy()
    k[:,0,0]=dense_f;k[:,1,1]=dense_f
    np.savez_compressed(a.output,w2c=E,K=k,frame=x,wh=[W,H],C=C)
    info=dict(frames_sampled=len(samples),frames_refined=sum(any(v[k]>0 for k in ("paint","far_sideline","midline","baseline","rim")) for v in audit),elapsed=time.perf_counter()-tic,audit=audit)
    a.output.with_suffix(".json").write_text(json.dumps(info,indent=2),encoding="utf-8")
    print("REFINE_DONE",len(samples),info["frames_refined"],info["elapsed"],flush=True)

if __name__=="__main__":main()

