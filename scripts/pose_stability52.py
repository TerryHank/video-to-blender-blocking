"""Smooth world-space root motion within an observed track, retaining supported changes in velocity."""
import numpy as np
from scipy.ndimage import gaussian_filter1d,median_filter
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

def stabilize(times,joints):
    out=joints.copy()
    starts=np.r_[0,np.flatnonzero(np.diff(times)>10)+1,len(times)]
    for a,b in zip(starts,starts[1:]):
        if b-a<3:continue
        t=times[a:b]
        raw=out[a:b]
        root=raw[:,[11,12],:].mean(axis=1)
        root[:,:2]=raw[:,[15,16],:2].mean(axis=1)
        uniform=np.arange(t[0],t[-1]+1)
        y=np.column_stack([np.interp(uniform,t,v) for v in root.T])
        n=len(y);difference=diags([np.ones(n-2),-2*np.ones(n-2),np.ones(n-2)],[0,1,2],shape=(n-2,n),format='csr')
        penalty=18*(difference.T@difference)
        observation=np.where(np.isin(uniform,t),1.,.12)
        target=y.copy()
        for _ in range(3):
            w=observation/np.maximum(1,np.linalg.norm(target-y,axis=1)/.16)
            target=spsolve((diags(w)+penalty).tocsc(),y*w[:,None])
        rel=raw-root[:,None,:]
        rel=gaussian_filter1d(median_filter(rel,size=(3,1,1),mode='nearest'),.85,axis=0,mode='nearest')
        out[a:b]=rel+target[t-t[0],None,:]
    return out

def fused_anchor(anchor,screen,measurement,intrinsic,rotation,center,ankles):
    if measurement is None:return anchor,False
    u,v,z,spread=measurement
    ray=np.array([(u-320)/intrinsic,(v-180)/intrinsic,1.])@rotation
    torso=center+z*ray
    depth_xy=torso[:2]
    error=np.linalg.norm(depth_xy-anchor)
    if spread>.20 or error>5. or not -.2<torso[2]<2.65:return anchor,False
    # An occluded ankle has less leverage than a well-observed torso depth.
    trust=float(np.clip(.66-.29*max(ankles[:,2])-.95*spread,.19,.64))
    delta=depth_xy-anchor
    return anchor+trust*delta*min(1.,1.8/max(.001,error)),True
