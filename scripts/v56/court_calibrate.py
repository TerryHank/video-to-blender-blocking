"""Automatically calibrate a basketball broadcast from source floor and rim observations."""
import json, math
from pathlib import Path
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation,Slerp

W,H=640,360
L=94*.3048
B=50*.3048
LANE=19*.3048
HALF=8*.3048
P0=np.array([W/2,H/2])
FLOOR=np.array([(x,y,0.) for x in np.linspace(-L/2,L/2,14) for y in np.linspace(-B/2,B/2,9)])
CADENCE=6

def proper_sum(mats):
    u,s,v=np.linalg.svd(np.sum(mats,axis=0))
    return u@np.diag([1.,1.,np.linalg.det(u@v)])@v

def restore_baseline(poly,side,hsv,blue):
    """Use the white baseline to recover paint corners cut off by an occluding player."""
    channel=hsv[:,:,2]
    white=((hsv[:,:,1]<106)&(channel>138)).astype(np.uint8)
    white[:68]=0;white[335:]=0
    white[270:340,459:625]=0
    # The line must be adjacent to paint, not a diagonal edge in the stands.
    white&=(cv2.dilate(blue,np.ones((9,9),np.uint8))>0).astype(np.uint8)
    found=cv2.HoughLinesP(white*255,1,np.pi/180,21,minLineLength=31,maxLineGap=18)
    if found is None:return poly
    a,b=(1,3) if side>0 else (0,2)
    other=(0,2) if side>0 else (1,3)
    v0=poly[b]-poly[a]
    m0=float(v0[0]/max(v0[1],1))
    axis0=np.cross(np.r_[poly[0],1],np.r_[poly[1],1])
    axis1=np.cross(np.r_[poly[2],1],np.r_[poly[3],1])
    top,bottom=sorted([float(poly[a,1]),float(poly[b,1])])
    best=None
    for x,y,xx,yy in found.reshape(-1,4):
        if abs(yy-y)<23:continue
        slope=(xx-x)/(yy-y)
        if not .44<abs(slope)<2.24 or slope*side<=0 or abs(slope-m0)>.68:continue
        offset=x-slope*y
        line=np.array([1.,-slope,-offset])
        ps=[]
        for ax in (axis0,axis1):
            c=np.cross(line,ax)
            if abs(c[2])<.001:break
            ps.append(c[:2]/c[2])
        if len(ps)!=2:continue
        P=np.array(ps)
        ad=(P[:,0]-poly[[a,b],0])*side
        if min(ad)<-21 or max(ad)>159 or abs(ad[0]-ad[1])>59:continue
        if P[0,1]>=P[1,1]-27 or min(P[:,1])<90 or max(P[:,1])>325:continue
        yy2=np.linspace(P[0,1]+3,P[1,1]-3,32)
        xx2=np.rint(offset+yy2*slope).astype(int)
        y2=np.rint(yy2).astype(int)
        valid=(xx2>=8)&(xx2<W-9)&(y2>=70)&(y2<H-8)
        if valid.sum()<17:continue
        xx2=xx2[valid];y2=y2[valid]
        near=np.maximum.reduce([channel[y2,xx2+k] for k in (-2,-1,0,1,2)])
        sand=((blue[y2,xx2-6]>0)&(blue[y2,xx2+6]>0)).mean()
        hits=float((near>151).mean())
        if sand<.18 or hits<.34:continue
        length=min(120.,math.hypot(xx-x,yy-y))
        cost=82.*sand+52.*hits+.16*length-.12*max(0,float(np.mean(ad)))
        if best is None or cost>best[0]:best=(cost,P)
    if best is not None:
        p=poly.copy()
        p[[a,b]]=best[1]
        return p
    return poly


def observation(img):
    hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV)
    blue=cv2.inRange(hsv,(95,67,22),(134,255,153))
    blue[:66]=0
    blue[339:]=0
    blue[280:339,467:617]=0
    mask=cv2.morphologyEx(blue,cv2.MORPH_OPEN,np.ones((2,2),np.uint8))
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    quads=[]
    logos=[]
    for c in sorted(contours,key=cv2.contourArea,reverse=True)[:7]:
        area=cv2.contourArea(c)
        if area<5400:continue
        hull=cv2.convexHull(c)
        pts=cv2.approxPolyDP(hull,.024*cv2.arcLength(hull,True),True).reshape(-1,2)
        if pts[:,0].min()<7 or pts[:,0].max()>632 or pts[:,1].min()<108 or pts[:,1].max()>338:
            continue
        if len(pts)>=6 and cv2.contourArea(hull)>7500:
            x,y,w,h=cv2.boundingRect(hull)
            ratio=w/max(1,h)
            if 1.78<ratio<4.4 and cv2.contourArea(hull)/(w*h)>.63:
                logos.append((x+w/2,y+h/2,w,h))
        if len(pts)!=4:continue
        a=np.asarray(sorted(pts,key=lambda p:p[1]),dtype=np.float64)
        top=a[:2][np.argsort(a[:2,0])]
        low=a[2:][np.argsort(a[2:,0])]
        dx=low[:,0]-top[:,0]
        dy=low[:,1]-top[:,1]
        w1=top[1,0]-top[0,0]; w2=low[1,0]-low[0,0]
        if min(w1,w2)<105 or min(dy)<30 or max(dy)>125 or not .79<w2/max(w1,1)<1.7:continue
        if not ((dx>13).all() or (dx<-13).all()):continue
        # Two paint longer edges project approximately parallel in the image.
        m1=(top[1,1]-top[0,1])/w1
        m2=(low[1,1]-low[0,1])/w2
        if abs(m1-m2)>.12 or max(abs(m1),abs(m2))>.32 or abs(dx[0]-dx[1])>140:continue
        side=1 if dx[0]>0 else -1
        if side>0:
            world=np.array([(L/2-LANE,HALF,0),(L/2,HALF,0),
                            (L/2-LANE,-HALF,0),(L/2,-HALF,0)],dtype=np.float64)
        else:
            world=np.array([(-L/2,HALF,0),(-L/2+LANE,HALF,0),
                            (-L/2,-HALF,0),(-L/2+LANE,-HALF,0)],dtype=np.float64)
        poly=np.vstack((top,low))
        # Fit each supporting edge on the actual contour to reduce corner trimming errors.
        order=[0,1,3,2]
        bp=c.reshape(-1,2).astype(float)
        lines=[]
        for a,b in zip(order,order[1:]+order[:1]):
            A=poly[a];B0=poly[b];V=B0-A
            u=(bp-A)@V/max(np.dot(V,V),1e-6)
            d=np.abs(V[0]*(bp[:,1]-A[1])-V[1]*(bp[:,0]-A[0]))/max(np.linalg.norm(V),1e-6)
            z=bp[(u>.12)&(u<.88)&(d<4)]
            if len(z)>=7:
                vx,vy,x,y=cv2.fitLine(z.astype(np.float32),cv2.DIST_HUBER,0,.01,.01).ravel()
                lines.append(np.array([-vy,vx,vy*x-vx*y]))
            else:
                n=np.array([-V[1],V[0]])/np.linalg.norm(V)
                lines.append(np.r_[n,-n@A])
        for j,it in enumerate(order):
            cross=np.cross(lines[j-1],lines[j])
            if abs(cross[2])>1e-4:
                new=cross[:2]/cross[2]
                if np.linalg.norm(new-poly[it])<19:poly[it]=new
        poly=restore_baseline(poly,side,hsv,blue)
        quads.append(dict(side=side,world=world,uv=poly,area=area))
    mid=None
    if logos:
        # The thin midcourt line crosses the round center-court marking.
        bright=(hsv[:,:,1]<82)&(hsv[:,:,2]>172)
        bright[:85]=False;bright[324:]=False
        lines=cv2.HoughLinesP(bright.astype(np.uint8)*255,1,np.pi/180,27,minLineLength=28,maxLineGap=16)
        if lines is not None:
            best=None
            for lx,ly,lw,lh in logos:
                if lx<115 or lx>525:continue
                top=max(85,ly-lh*.9)
                bottom=min(320,ly+lh*.9)
                for x,y,xb,yb in lines.reshape(-1,4):
                    if abs(y-yb)<29 or abs(x-xb)/abs(y-yb)>.29:continue
                    slope=(xb-x)/(yb-y)
                    at=x+(ly-y)*slope
                    if abs(at-lx)>.13*lw:continue
                    span=max(y,yb)-min(y,yb)
                    overlap=max(0,min(max(y,yb),bottom)-max(min(y,yb),top))
                    score=overlap+.35*span-.9*abs(at-lx)
                    if score<35:continue
                    if best is None or score>best[0]:best=(score,slope,at-slope*ly,ly,lx)
            if best is not None:
                _,slope,offs,ly,lx=best
                mid=(slope,offs,ly,lx)
    return quads,mid,hsv

def floor_features(img,clahe,sift):
    hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV)
    wood=cv2.inRange(hsv,(0,12,134),(37,166,255))
    wood[:66]=0;wood[333:]=0
    wood[282:342,462:630]=0
    wood=cv2.morphologyEx(wood,cv2.MORPH_CLOSE,np.ones((11,15),np.uint8))
    cs,_=cv2.findContours(wood,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    parts=[c for c in cs if cv2.contourArea(c)>1400]
    mask=np.zeros_like(wood)
    if parts:cv2.fillConvexPoly(mask,cv2.convexHull(np.vstack(parts)),255)
    else:mask[84:320]=255
    mask[282:342,462:630]=0
    return sift.detectAndCompute(clahe.apply(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)),mask)

CHECK=np.float32([[[70,106],[570,106],[570,307],[70,307]]])
def motion_step(old,new,bf):
    a,x=old;b,y=new
    if x is None or y is None or len(y)<2:return np.eye(3),0
    pair=[m for hit in bf.knnMatch(x,y,k=2) if len(hit)==2 for m,n in [hit] if m.distance<n.distance*.755]
    if len(pair)<6:return np.eye(3),0
    aa=np.float32([a[k.queryIdx].pt for k in pair]);bb=np.float32([b[k.trainIdx].pt for k in pair])
    T,inside=cv2.findHomography(aa,bb,cv2.USAC_MAGSAC,2.4,maxIters=800,confidence=.995)
    if T is not None and inside is not None:
        good=inside.ravel()>0
        if good.sum()>=12 and min(np.ptp(aa[good],axis=0))>43:
            dif=np.linalg.norm(cv2.perspectiveTransform(CHECK,T)-CHECK,axis=2)
            if np.isfinite(dif).all() and dif.max()<126 and np.linalg.cond(T[:2,:2])<1.34:
                return T,int(good.sum())
    A,inn=cv2.estimateAffinePartial2D(aa,bb,method=cv2.RANSAC,ransacReprojThreshold=2.7)
    if A is not None and inn.sum()>8 and np.linalg.norm(A[:,2])<110:return np.vstack([A,[0,0,1.]]),int(inn.sum())
    return np.eye(3),0

def focal_guess(h,g):
    a,b=h[:2,0]-P0*h[2,0],h[:2,1]-P0*h[2,1]
    s=[h[2,0]*h[2,1],h[2,0]**2-h[2,1]**2]
    v=[-a@b,b@b-a@a]
    f2=np.dot(s,v)/max(1e-14,np.dot(s,s))
    if 470**2<f2<2070**2:
        return math.sqrt(f2)
    return float(np.clip(g,650,1800))

def Kmat(f):
    return np.array([[f,0,W/2],[0,f,H/2],[0,0,1.]])

def quad_hint(item,model_f):
    h=cv2.getPerspectiveTransform(item["world"][:,:2].astype(np.float32),item["uv"].astype(np.float32))
    f=focal_guess(h,model_f)
    K=Kmat(f)
    ok,r,t=cv2.solvePnP(item["world"],item["uv"],K,None,flags=cv2.SOLVEPNP_IPPE)
    if not ok:return None
    R=cv2.Rodrigues(r)[0]
    C=-R.T@t.ravel()
    pix=cv2.projectPoints(item["world"],r,t,K,None)[0].reshape(-1,2)
    error=float(np.median(np.linalg.norm(pix-item["uv"],axis=1)))
    if not (-12<C[0]<12 and -58<C[1]<-10 and 2.7<C[2]<23 and error<15):return None
    return C,np.r_[r.ravel(),f],error

def project(x,C,b):
    rot=cv2.Rodrigues(b[:3])[0]
    d=(x-C)@rot.T
    return d[:,:2]/np.maximum(d[:,2:],.01)*b[3]+P0

def rim_search(hsv,pred):
    x,y=map(float,pred)
    if not 15<x<625 or not 21<y<157:return None
    l,r=max(0,round(x)-37),min(W,round(x)+38)
    t,b=max(0,round(y)-25),min(H,round(y)+26)
    cut=hsv[t:b,l:r]
    orang=cv2.inRange(cut,(0,121,95),(22,255,255))
    n,labels,stats,ct=cv2.connectedComponentsWithStats(orang,8)
    choices=[]
    for i in range(1,n):
        bx,by,bw,bh,area=stats[i]
        if not 8<=area<=390 or not 5<=bw<=42 or not 2<=bh<=13 or bw/bh<1.45:continue
        u,v=ct[i]+[l,t]
        dist=math.hypot((u-x),1.3*(v-y))
        if dist>43:continue
        purity=area/(bw*bh)
        penalty=4*abs(math.log(max(1,bw)/17))
        choices.append((dist+penalty-2*purity,np.array([u,v])))
    return min(choices,key=lambda q:q[0])[1] if choices else None

def sample_images(source,indices):
    wanted=set(indices)
    cap=cv2.VideoCapture(str(source))
    result={}
    for f in range(indices[-1]+1):
        if not cap.grab():break
        if f in wanted:
            ok,bgr=cap.retrieve()
            if ok:result[f]=cv2.resize(bgr,(W,H),interpolation=cv2.INTER_AREA)
    if len(result)!=len(indices):raise RuntimeError("Could not decode camera samples")
    return [result[i] for i in indices]

def interp_vectors(t,x,targets):
    return np.stack([np.interp(targets,t,x[:,i]) for i in range(x.shape[1])],axis=1)

def omega_at(omega,frames):
    tf=omega["frames"]
    r=Rotation.from_matrix(omega["R_w2c"])
    qr=Slerp(tf,r)(np.clip(frames,tf[0],tf[-1])).as_matrix()
    f=np.interp(frames,tf,omega["K"][:,0,0]*W/omega["wh"][0])
    return qr,f

def build_camera(source,meta,omega,scratch,actual=True):
    """
    Estimate the translation of a broadcast's fixed optical center from the court.
    VGGT-Omega rotations/intrinsics initialize and regularize sampled poses.
    """
    indices=sorted({*range(0,meta["frames"],CADENCE),meta["frames"]-1}-set(meta.get("flash_frames",[])))
    images=sample_images(source,indices)
    sampled=np.array(indices)
    model_R,model_f=omega_at(omega,sampled)
    gray=cv2.createCLAHE(clipLimit=2.05,tileGridSize=(8,8))
    sift=cv2.SIFT_create(nfeatures=1050,contrastThreshold=.012)
    bf=cv2.BFMatcher(cv2.NORM_L2)
    G=[np.eye(3)];n_match=[]
    candidates=[];mids={}; last=None
    for i,(f,img) in enumerate(zip(indices,images)):
        key=floor_features(img,gray,sift)
        if last is not None:
            T,n=motion_step(last,key,bf)
            v=T@G[-1];G.append(v/v[2,2]);n_match.append(n)
        last=key
        quads,mid,hsv=observation(img)
        if mid:mids[i]=mid
        for item in sorted(quads,key=lambda x:-x["area"]):
            hint=quad_hint(item,model_f[i])
            if hint is None:continue
            C,params,err=hint
            hoop=np.array([(item["side"]*(L/2-1.575),0,3.048)])
            seen=rim_search(hsv,project(hoop,C,params)[0])
            candidates.append(dict(i=i,f=f,C=C,parameters=params,world=item["world"],uv=item["uv"],
                                   side=item["side"],resid=err,hoop=hoop,rim=seen))
            break
    if len(candidates)<9 or len({c["side"] for c in candidates})<2:
        raise RuntimeError(f"Only {len(candidates)} usable court quads or one end visible; cannot calibrate a shared mount")
    # Start from visual PnP solutions, with outlier suppression before estimating a shared mount.
    good=sorted(candidates,key=lambda z:z["resid"])
    rough=np.median([v["C"] for v in good[:max(10,len(good)*2//3)]],axis=0)
    subset=[v for v in candidates if abs(v["C"][0]-rough[0])<7.1 and abs(v["C"][2]-rough[2])<7.5]
    if len(subset)<10:subset=candidates
    sparse=subset[::max(1,len(subset)//46)]
    x0=np.r_[rough,np.concatenate([v["parameters"] for v in sparse])]
    lower=np.r_[[-8.,-60.,4.],np.tile([-6.,-6.,-6.,390.],len(sparse))]
    upper=np.r_[[8.,-11.,24.],np.tile([6.,6.,6.,2300.],len(sparse))]
    x0=np.clip(x0,lower+.001,upper-.001)
    def anchor_loss(x):
        center=x[:3]
        poses=x[3:].reshape(-1,4)
        out=[]
        for cand,state in zip(sparse,poses):
            out.extend((project(cand["world"],center,state)-cand["uv"]).ravel())
            if cand["rim"] is not None:
                out.extend((project(cand["hoop"],center,state)[0]-cand["rim"])*.62)
        return out
    from scipy.sparse import lil_matrix
    n=sum(8+(2 if c["rim"] is not None else 0) for c in sparse)
    jac=lil_matrix((n,len(x0)),dtype=int)
    row=0
    for i,v in enumerate(sparse):
        q=8+(2 if v["rim"] is not None else 0)
        jac[row:row+q,:3]=1;jac[row:row+q,3+i*4:7+i*4]=1
        row+=q
    sol=least_squares(anchor_loss,x0,bounds=(lower,upper),loss="soft_l1",f_scale=3.5,
                      jac_sparsity=jac.tocsr(),max_nfev=145)
    C=sol.x[:3]
    anchors=[]
    for c in candidates:
        i=c["i"]
        w=c["world"];uv=c["uv"]
        def loss(b):
            predicted=(project(w,C,b)-uv).ravel()
            if c["rim"] is not None:
                return np.r_[predicted,(project(c["hoop"],C,b)[0]-c["rim"])*.66]
            return predicted
        b=least_squares(loss,np.clip(c["parameters"],[-5.99]*3+[391.],[5.99]*3+[2299.]),
            bounds=([-6.]*3+[390.],[6.]*3+[2300.]),loss="soft_l1",f_scale=4,max_nfev=28).x
        err=float(np.median(np.linalg.norm(project(w,C,b)-uv,axis=1)))
        if err>10.6:continue
        a=dict(c);a.update(state=b,err=err);anchors.append(a)
    if len(anchors)<8:raise RuntimeError(f"Court mount left only {len(anchors)} valid anchors")
    anchor_idx=np.array([a["i"] for a in anchors])
    bases=[]
    hom=[]
    for a in anchors:
        i=a["i"]
        r=cv2.Rodrigues(a["state"][:3])[0]
        bases.append(model_R[i].T@r)
        h=Kmat(a["state"][3])@np.column_stack((r[:,:2],-r@C))
        hom.append(np.linalg.inv(G[i])@h)
    # Each model segment needs alignment to the court coordinate system. Interpolate
    # robust local alignments so non-metric pose drift cannot move the court globally.
    bases=np.stack(bases)
    smooth=[]
    for k in range(len(bases)):
        smooth.append(proper_sum(bases[max(0,k-1):min(len(bases),k+2)]))
    align=Slerp(anchor_idx,Rotation.from_matrix(smooth))(np.clip(np.arange(len(indices)),anchor_idx[0],anchor_idx[-1])).as_matrix()
    prior_R=model_R@align
    reference=np.stack([a["state"] for a in anchors])
    ref_f=np.interp(np.arange(len(indices)),anchor_idx,reference[:,3])
    model_ratio=np.median(reference[:,3]/model_f[anchor_idx])
    anchor_by={a["i"]:a for a in anchors}
    final=[]
    actual_anchor=[]
    for i,f in enumerate(indices):
        k=int(np.searchsorted(anchor_idx,i,side="right")-1)
        k0=max(0,k);k1=min(k+1,len(anchors)-1)
        g0=G[i]@hom[k0];g1=G[i]@hom[k1]
        g0/=g0[2,2];g1/=g1[2,2]
        frac=float(np.clip((i-anchor_idx[k0])/max(1,anchor_idx[k1]-anchor_idx[k0]),0,1))
        guide=g0*(1-frac)+g1*frac
        dst=cv2.perspectiveTransform(FLOOR[None,:,:2],guide)[0]
        good=(dst[:,0]>-42)&(dst[:,0]<682)&(dst[:,1]>58)&(dst[:,1]<409)
        if good.sum()<10:good=np.isfinite(dst).all(axis=1)
        pts=FLOOR[good]
        xy=dst[good]
        rprior=cv2.Rodrigues(prior_R[i])[0].ravel()
        lensprior=float(np.clip(model_f[i]*model_ratio,.78*ref_f[i],1.25*ref_f[i]))
        guess=np.r_[rprior,.82*ref_f[i]+.18*lensprior]
        anchor=anchor_by.get(i)
        mid=mids.get(i)
        def loss(b):
            e=(project(pts,C,b)-xy).reshape(-1)
            all=[e/max(1.,math.sqrt(len(pts)/15))]
            if anchor:
                all.append((project(anchor["world"],C,b)-anchor["uv"]).ravel()*1.7)
                if anchor["rim"] is not None:
                    all.append((project(anchor["hoop"],C,b)[0]-anchor["rim"])*1.10)
            if mid:
                slope,bias,y,x=mid
                midpts=np.array([[0,B/2,0.],[0,0,0.],[0,-B/2,0.]])
                mid_uv=project(midpts,C,b)
                prior_uv=project(midpts,C,guess)
                project_err=(mid_uv[:,0]-slope*mid_uv[:,1]-bias)
                if np.max(np.abs(prior_uv[:,0]-slope*prior_uv[:,1]-bias))<170:
                    all.append(project_err*1.52)
                    all.append(np.array([(mid_uv[1,1]-y)*.25]))
            current=cv2.Rodrigues(b[:3])[0]
            diff=cv2.Rodrigues(current@prior_R[i].T)[0].ravel()
            all.append(diff*(42 if anchor is None else 23))
            all.append(np.array([(b[3]-lensprior)*.009]))
            return np.concatenate(all)
        result=least_squares(loss,np.clip(guess,[-5.99]*3+[361.],[5.99]*3+[2399.]),
                bounds=([-6.]*3+[360.],[6.]*3+[2400.]),loss="soft_l1",f_scale=5.4,max_nfev=45)
        b=result.x
        final.append(b)
        if anchor:
            actual_anchor.append(dict(frame=f,side=anchor["side"],pixels=anchor["uv"].tolist(),
               rim=anchor["rim"].tolist() if anchor["rim"] is not None else None,
               p50=float(np.median(np.linalg.norm(project(anchor["world"],C,b)-anchor["uv"],axis=1)))))
    final=np.asarray(final)
    final=gaussian_filter1d(final,.62,axis=0,mode="nearest")
    dense_t=np.arange(meta["frames"])
    dense_R=Slerp(sampled,Rotation.from_rotvec(final[:,:3]))(np.clip(dense_t,sampled[0],sampled[-1])).as_matrix()
    dense_f=np.interp(dense_t,sampled,final[:,3])
    dense_w2c=np.repeat(np.eye(4)[None],len(dense_t),axis=0)
    dense_k=np.repeat(np.eye(3)[None],len(dense_t),axis=0)
    dense_w2c[:,:3,:3]=dense_R
    dense_w2c[:,:3,3]=-np.einsum("fij,j->fi",dense_R,C)
    dense_k[:,0,0]=dense_f;dense_k[:,1,1]=dense_f
    dense_k[:,0,2]=W/2;dense_k[:,1,2]=H/2
    np.savez_compressed(scratch/"court_cameras.npz",frame=dense_t,w2c=dense_w2c,K=dense_k,wh=[W,H],
                        sampled=sampled,omega_prior=prior_R,C=C)
    result=dict(method="VGGT-Omega orientation/focal prior, optical-court tracking, shared-center court/rim fit",
                samples=len(sampled),paint_candidates=len(candidates),accepted_anchors=len(anchors),
                rim_observations=sum(a["rim"] is not None for a in actual_anchor),
                midline_observations=len(mids),feature_steps=sum(i>0 for i in n_match),
                estimated_center=C.tolist(),model_focal_gain=float(model_ratio),
                coordinate_system="Court center origin; x along the playing length, y toward far sideline, z up, in meters.",
                anchors=actual_anchor,midline_frames=[int(sampled[i]) for i in mids])
    (scratch/"court_calibration.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print("COURT_READY",len(sampled),len(anchors),result["rim_observations"],len(mids),C,flush=True)
    return result

