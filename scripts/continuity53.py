"""Link athlete tracklets and stabilize body proportions before building Blender rigs."""
import numpy as np
from scipy.ndimage import median_filter
from track_links53 import links as merge_edges
from scipy.signal import savgol_filter

EDGES=((5,7),(7,9),(6,8),(8,10),(11,13),(13,15),(12,14),(14,16))
PAIRS=np.array([[1,2],[3,4],[5,6],[7,8],[9,10],[11,12],[13,14],[15,16]])

def midpoint(joints):
    return joints[..., [11,12], :].mean(axis=-2)

def heading(frames,joints,tail):
    time=np.array(frames)
    root=midpoint(joints)[:,:2]
    n=min(7,len(time)-1)
    return (root[-1]-root[-1-n])/(time[-1]-time[-1-n]) if tail else (root[n]-root[0])/(time[n]-time[0])

def fill(parts):
    points={};bridged=0
    for k,part in enumerate(parts):
        tt=part['frames'];jj=part['joints']
        if k:
            left=parts[k-1];a=left['frames'][-1];b=tt[0]
            A=left['joints'][-1];B=jj[0]
            for f in range(a+1,b):
                s=(f-a)/(b-a)
                points[f]=A*(1-s)+B*s
                bridged+=1
        for f,q in zip(tt,jj):
            if f in points and k:
                a=tt[0];b=parts[k-1]['frames'][-1]
                w=(f-a+1)/max(1,b-a+2)
                points[f]=points[f]*(1-w)+q*w
            else:
                points[f]=q
    first,last=min(points),max(points)
    times=np.arange(first,last+1)
    # Observations are every few frames in some tracks. Every rendered frame receives a pose.
    available=np.array(sorted(points))
    source=np.stack([points[k] for k in available])
    dense=np.stack([np.interp(times,available,s) for s in source.reshape(len(available),51).T],axis=1).reshape(-1,17,3)
    return times,dense,bridged

def robust_motion(poses):
    xy=midpoint(poses)
    shape=poses-xy[:,None,:]
    # Compare observed side labels against nearby poses before robust temporal smoothing.
    for f in range(2,len(shape)-2):
        swaps=shape[f].copy()
        swaps[PAIRS.ravel()]=shape[f,PAIRS[:,::-1].ravel()]
        peer=(shape[f-2]+shape[f+2])*.5
        d=np.linalg.norm((shape[f]-peer)[[5,6,11,12,13,14]])
        e=np.linalg.norm((swaps-peer)[[5,6,11,12,13,14]])
        if e<.63*d:shape[f]=swaps
    if len(shape)>=7:
        median=median_filter(shape,size=(5,1,1),mode='nearest')
        err=np.linalg.norm(shape-median,axis=2)
        confidence=np.minimum(1.,.12/np.maximum(err,.00001))
        shape=median+(shape-median)*confidence[:,:,None]
        shape=savgol_filter(shape,7,2,axis=0,mode='interp')
        core=median_filter(xy,size=(5,1),mode='nearest')
        dx=xy-core
        xy=core+dx*np.minimum(1.,.13/np.maximum(np.linalg.norm(dx,axis=1),.00001))[:,None]
        xy=savgol_filter(xy,9 if len(xy)>=9 else 7,2,axis=0,mode='interp')
    for a,b in EDGES:
        direction=shape[:,b]-shape[:,a];norm=np.linalg.norm(direction,axis=1)
        good=norm>.12
        if not good.any():continue
        length=float(np.median(norm[good]))
        clipped=norm.clip(.78*length,1.23*length)
        shape[:,b]=shape[:,a]+direction*(clipped/np.maximum(.012,norm))[:,None]
    result=shape+xy[:,None,:]
    # Correct residual floor penetrations without pulling a jumping pose to the floor.
    result[:,:,2]+=np.maximum(0.,.033-result[:,[15,16],2].min(axis=1))[:,None]
    return result

def prepare(parts,observed=None):
    parts=sorted(parts,key=lambda p:p['frames'][0])
    for p in parts:
        p['joints']=np.array(p['joints'],dtype=float)
        p['front']=heading(p['frames'],p['joints'],False)
        p['tail']=heading(p['frames'],p['joints'],True)
        p['height']=np.median(p['joints'][:,0,2]-p['joints'][:,[15,16],2].min(axis=1))
        p['color']=np.array(p['color'])
    links=merge_edges(parts,observed)
    incoming=set(links.values())
    actors=[];bridged=0;rejected=0
    for i in range(len(parts)):
        if i in incoming:continue
        chain=[parts[i]]; j=i
        while j in links:
            j=links[j];chain.append(parts[j])
        observed=sum(len(c['frames']) for c in chain)
        elapsed=chain[-1]['frames'][-1]-chain[0]['frames'][0]+1
        if observed<6 or elapsed<12:
            rejected+=1;continue
        tt,joints,added=fill(chain)
        joints=robust_motion(joints)
        bridged+=added
        actors.append(dict(id=len(actors),team=chain[0]['team'],
                           segments=[dict(frames=tt.tolist(),joints=joints.round(4).tolist())]))
    return actors,dict(stitched_links=len(links),bridged_frames=bridged,discarded_short_tracks=rejected,raw_parts=len(parts))

