"""Joint shot calibration from fixed landmarks and measured inter-frame image motion."""
import json,sys
from pathlib import Path
import cv2,numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.sparse import lil_matrix
from scipy.ndimage import gaussian_filter1d
from camera import fit_relative, camera_matrix
from rim_court_refine import hoop_rim
from court_calibrate import rim_search

CENTER=np.array([320.,180.])
SCREEN=np.array([[x,y,1.] for x in (85.,320.,555.) for y in (80.,260.)])

def warp(h,xy):
    v=np.column_stack([xy,np.ones(len(xy))])@h.T
    return v[:,:2]/v[:,2:]

def solve(video, state, use_saved_rim_boxes=True):
    steps=np.load(state/'source_flow.npz')['H']
    total=len(steps)
    chain=[np.eye(3)]
    for h in steps[1:]:
        g=h@chain[-1]
        chain.append(g/g[2,2])
    chain=np.asarray(chain)
    quads=json.loads((state/'court_observations.json').read_text())
    cs=np.array([q['C'] for q in quads])
    C=np.median(cs,axis=0)
    best=min(quads,key=lambda q:np.linalg.norm(np.asarray(q['C'])-C))
    p=np.array(best['pose'])
    p[3]=np.log(p[3])
    basis=camera_matrix(p,CENTER)
    knots=np.unique(np.r_[np.arange(0,total,30),total-1]).astype(int)
    guesses=[]
    for f in knots:
        h=chain[f]@np.linalg.inv(chain[best['frame']])
        guesses.append(fit_relative(h,basis,guesses[-1] if guesses else p,CENTER,(640,360)))
    guesses=np.array(guesses)
    xyz=[]; uv=[]; ki=[]; weight=[]
    def add(f,points,pix,confidence):
        j=np.argmin(abs(knots-f))
        mapped=warp(chain[knots[j]]@np.linalg.inv(chain[f]),pix)
        for a,b in zip(points,mapped):
            xyz.append(a);uv.append(b);ki.append(j);weight.append(confidence)
    for q in quads:
        if np.linalg.norm(np.asarray(q['C'])-C)<16:
            add(q['frame'],q['xyz'],q['uv'],1.)
    det=json.loads((state/'bodd_source.json').read_text()) if use_saved_rim_boxes else None
    rim_count=0
    cap=cv2.VideoCapture(str(video))
    rig=np.array([[-94*.3048/2+1.575,0.,3.048],[94*.3048/2-1.575,0.,3.048]])
    for f in range(total):
        if not cap.grab():raise RuntimeError(f)
        if f%6:continue
        j=np.argmin(abs(knots-f))
        axes=(rig-C)@camera_matrix(guesses[j],CENTER).T
        expected=warp(chain[f]@np.linalg.inv(chain[knots[j]]),axes[:,:2]/axes[:,2:])
        ok,img=cap.retrieve()
        if not ok: raise RuntimeError(f)
        im=cv2.resize(img,(640,360),interpolation=cv2.INTER_AREA)
        if det is None:
            hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
            for k,pixel in enumerate(expected):
                rim=rim_search(hsv,pixel)
                if rim is not None and np.linalg.norm(rim-pixel)<24:
                    add(f,rig[k:k+1],rim[None],.65)
                    rim_count+=1
            continue
        for d in det[str(f)]:
            if d['kind']!='hoop':continue
            r=hoop_rim(im,d)
            if r is None:continue
            k=int(np.argmin(np.linalg.norm(expected-r[0],axis=1)))
            if np.linalg.norm(expected[k]-r[0])<100:
                add(f,rig[k:k+1],r[0][None],.9)
                rim_count+=1
    cap.release()
    xyz,uv,ki,weight=map(np.asarray,(xyz,uv,ki,weight))
    m=len(knots)
    relative=chain[knots[1:]]@np.linalg.inv(chain[knots[:-1]])
    targets=np.array([warp(h,SCREEN[:,:2]) for h in relative])
    def residual(x):
        params=x[3:].reshape(m,4)
        R=Rotation.from_rotvec(params[:,:3]).as_matrix()
        focal=np.exp(params[:,3])
        vec=np.einsum('nij,nj->ni',R[ki],xyz-x[:3])
        error=(vec[:,:2]/vec[:,2:]*focal[ki,None]+CENTER-uv)*weight[:,None]
        rays=np.broadcast_to(SCREEN,(m-1,*SCREEN.shape)).copy()
        rays[:,:,:2]=(rays[:,:,:2]-CENTER)/focal[:-1,None,None]
        nxt=rays@(R[1:]@R[:-1].transpose(0,2,1)).transpose(0,2,1)
        rel=nxt[:,:,:2]/nxt[:,:,2:]*focal[1:,None,None]+CENTER-targets
        return np.r_[error.ravel(),rel.ravel()*1.7,(x[:3]-C)*.28]
    initial=np.r_[C,guesses.ravel()]
    jac=lil_matrix((len(residual(initial)),len(initial)),dtype=int)
    for i,j in enumerate(ki):
        jac[2*i:2*i+2,:3]=1
        jac[2*i:2*i+2,3+4*j:7+4*j]=1
    for j in range(m-1):
        offset=2*len(ki)+2*len(SCREEN)*j
        jac[offset:offset+2*len(SCREEN),3+4*j:11+4*j]=1
    jac[-3:,:3]=1
    fit=least_squares(residual,initial,jac_sparsity=jac.tocsr(),x_scale='jac',loss='soft_l1',f_scale=2.0,max_nfev=95,ftol=2e-6)
    C=fit.x[:3]; param=fit.x[3:].reshape(m,4)
    dense=[]
    for f in range(total):
        j=max(0,min(m-2,np.searchsorted(knots,f,side='right')-1))
        alpha=(f-knots[j])/(knots[j+1]-knots[j])
        both=[]
        for k in (j,j+1):
            both.append(fit_relative(chain[f]@np.linalg.inv(chain[knots[k]]),camera_matrix(param[k],CENTER),param[k],CENTER,(640,360)))
        dense.append((1-alpha)*both[0]+alpha*both[1])
    dense=gaussian_filter1d(np.array(dense),.75,axis=0,mode='nearest')
    R=Rotation.from_rotvec(dense[:,:3]).as_matrix()
    E=np.tile(np.eye(4),(total,1,1));E[:,:3,:3]=R;E[:,:3,3]=-(R@C)
    K=np.tile(np.eye(3),(total,1,1));K[:,0,0]=K[:,1,1]=np.exp(dense[:,3]);K[:,:2,2]=CENTER
    np.savez_compressed(state/'camera_fidelity.npz',frame=np.arange(total),C=C,w2c=E,K=K)
    print('CAMERA',len(ki),'observations',m,'knots',C,flush=True)
    cam=dict(frames=total,mount=C.tolist(),L=94*.3048,B=50*.3048,lane_half=8*.3048,lane_length=19*.3048,
             tracks=[dict(frame=i,R=R[i].tolist(),t=E[i,:3,3].tolist(),f=K[i,0,0]) for i in range(total)])
    (state/'final_camera.json').write_text(json.dumps(cam,separators=(',',':')))
    return dict(paint_frames=len(quads),rim_observations=rim_count,fitted_landmarks=len(ki),knots=m)

def main():
    solve(Path(sys.argv[1]),Path(sys.argv[2]))

if __name__=='__main__': main()
