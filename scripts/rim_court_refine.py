"""Fit the broadcast camera with source-detected rims plus projected court edge evidence."""
import argparse,json,sys
from pathlib import Path
import cv2,numpy as np
from scipy.optimize import least_squares
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation,Slerp

def cli():
    p=argparse.ArgumentParser()
    for k in ("video","coarse","detector","poses","helpers","output"):p.add_argument(k,type=Path)
    p.add_argument("--timeline",type=Path)
    return p.parse_args()

def hoop_rim(img,det):
    x,y,w,h=det["box"]
    if w<7 or h<8 or h>90 or w>100:return None
    x0=max(0,round(x-1));x1=min(img.shape[1],round(x+w+2))
    y0=max(0,round(y)); y1=min(img.shape[0],round(y+.56*h)+1)
    if x1-x0<5 or y1-y0<4:return None
    hsv=cv2.cvtColor(img[y0:y1,x0:x1],cv2.COLOR_BGR2HSV)
    ch,sa,v=cv2.split(hsv)
    step=(((ch<19)|(ch>174))&(sa>126)&(v>103)).astype(np.uint8)
    n,l,stats,cen=cv2.connectedComponentsWithStats(step)
    c0=np.array([x+w*.51,y+.32*h])
    candidates=[]
    for i in range(1,n):
        _,_,ww,hh,a=stats[i]
        if not (3<=ww<=43 and 1<=hh<=13 and a>=6 and ww/max(1,hh)>1.42):continue
        u=cen[i]+[x0,y0]
        score=np.linalg.norm(u-c0)+.27*abs(ww-w*.53)-.05*min(a,75)
        candidates.append((score,u,ww,a))
    if candidates:
        score,u,ww,a=min(candidates,key=lambda h:h[0])
        if score<max(8.,w*.44):
            return u,float(np.clip(.51+.13*det["score"]+.010*min(30,ww),.62,1.))
    return None

def main():
    a=cli()
    sys.path.insert(0,str(a.helpers))
    from refine_court_edges import evidence_maps,foreground_mask,edge_pairs,project,RIMS
    data=np.load(a.coarse)
    with a.detector.open(encoding="utf-8") as f: detections=json.load(f)
    with a.poses.open(encoding="utf-8") as f: poses=json.load(f)
    W=data["w2c"];K=data["K"];frame=data["frame"];wh=data["wh"];C=data["C"]
    r0=Rotation.from_matrix(W[:,:3,:3]).as_rotvec()
    baseline=np.column_stack([r0,K[:,0,0]])
    exclude=set(json.loads(a.timeline.read_text(encoding="utf-8-sig")).get("flash_frames",[])) if a.timeline else set()
    fids=sorted({*range(0,len(W),3),len(W)-1}-exclude)
    fset=set(fids)
    cap=cv2.VideoCapture(str(a.video))
    cv2.setNumThreads(6)
    state=[];details=[]
    for f in range(len(W)):
        if not cap.grab():raise RuntimeError(f)
        if f not in fset:continue
        ok,im=cap.retrieve()
        if not ok:raise RuntimeError(f)
        img=cv2.resize(im,(640,360),interpolation=cv2.INTER_AREA)
        b0=baseline[f]
        R0=W[f,:3,:3]
        expected=project(RIMS,C,R0,b0[3])
        accepted=[]
        for d in detections.get(str(f),[]):
            if d["kind"]!="hoop" or d["score"]<.50:continue
            p=hoop_rim(img,d)
            if p is None:continue
            uv,weight=p
            ds=np.linalg.norm(expected-uv,axis=1)
            k=int(np.argmin(ds))
            if ds[k]<34 and not any(z[0]==k for z in accepted):
                accepted.append((k,uv,weight))
        mask=foreground_mask(poses.get(str(f//3*3),[]))
        maps,_=evidence_maps(img)
        edges=edge_pairs(maps,mask,C,R0,b0[3],wide=False)
        # Keep the coarse trajectory where source evidence is weak or lacks two directions.
        if edges is None or len(edges[0])<16 or (np.linalg.svd(edges[2],compute_uv=False)[-1]<1.9 and len(accepted)==0):
            state.append(b0)
            continue
        xyz,uv,normal,w,kind,dnormal=edges
        def fun(b):
            r=Rotation.from_rotvec(b[:3]).as_matrix()
            proj=project(xyz,C,r,b[3])
            residual=np.sum((proj-uv)*normal,axis=1)*w
            fit=[residual,(b[:3]-b0[:3])*41.,np.array([(b[3]-b0[3])*.028])]
            if accepted:
                guess=project(RIMS,C,r,b[3])
                rr=np.stack([(guess[k]-xy)*s*(1.39 if np.count_nonzero(kind==0)>10 else 1.08) for k,xy,s in accepted])
                fit.append(rr.ravel())
            return np.concatenate(fit)
        span=np.array([.040,.040,.038])
        lower=np.r_[b0[:3]-span,max(400,b0[3]*.91)];upper=np.r_[b0[:3]+span,min(2400,b0[3]*1.09)]
        sol=least_squares(fun,b0,bounds=(lower,upper),loss="soft_l1",f_scale=2.25,max_nfev=16)
        state.append(sol.x)
        details.append(dict(frame=f,hoop_count=len(accepted),edge_count=len(xyz),
                            angle=float(np.linalg.norm(sol.x[:3]-b0[:3])),focal_delta=float(sol.x[3]-b0[3])))
    neutral=baseline[fids]
    delta=gaussian_filter1d(np.asarray(state)-neutral,1.13,axis=0,mode="nearest")
    ds=PchipInterpolator(fids,delta,axis=0)(frame)
    refined=baseline+ds
    RR=Rotation.from_rotvec(refined[:,:3]).as_matrix()
    EE=W.copy();EE[:,:3,:3]=RR;EE[:,:3,3]=-np.einsum("fij,j->fi",RR,C)
    KK=K.copy();KK[:,0,0]=KK[:,1,1]=refined[:,3]
    np.savez_compressed(a.output,w2c=EE,K=KK,C=C,frame=frame,wh=wh)
    a.output.with_suffix(".json").write_text(json.dumps(dict(frames=len(frame),rim_frames=sum(x["hoop_count"]>0 for x in details),
                                  field_frames=len(details),audit=details),separators=(",",":")),encoding="utf-8")
    print("CAMERA_FIDELITY_READY",len(details),sum(x["hoop_count"]>0 for x in details),flush=True)
if __name__=="__main__":main()

