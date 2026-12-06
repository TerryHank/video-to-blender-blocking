"""Associate later tracklets under spatial, appearance and source-frame occlusion constraints."""
import numpy as np
from scipy.optimize import linear_sum_assignment

def links(parts,observed=None):
    size=len(parts)
    costs=np.full((size,size),10.)
    for i,a in enumerate(parts):
        end=a['frames'][-1];p=a['joints'][-1,[11,12]].mean(axis=0);va=a['tail']
        for j,b in enumerate(parts):
            start=b['frames'][0]
            span=start-end
            if b['frames'][-1]<=end or start<=a['frames'][0] or not -13<=span<=42:continue
            q=b['joints'][0,[11,12]].mean(axis=0);vb=b['front']
            same=a['source']==b['source']
            if a['team']!=b['team'] and ('staff' in (a['team'],b['team'])):continue
            c=float(np.linalg.norm((a['color']-b['color'])*[.3,.65,.9]))
            body=abs(a['height']-b['height'])
            delta=q[:2]-p[:2]
            if c>60 or body>.55 or np.linalg.norm(va-vb)>.28:continue
            if span<=0:
                lo,hi=start,end
                ts=np.arange(lo,hi+1)
                def centers(r):
                    xy=r['joints'][:,[11,12],:2].mean(axis=1).T
                    return np.array([np.interp(ts,r['frames'],z) for z in xy]).T
                dist=np.linalg.norm(centers(a)-centers(b),axis=1)
                if np.median(dist)>.46 or np.percentile(dist,90)>.74:continue
                if c>40:continue
                cost=.12+.44*float(np.median(dist))+.004*c+.19*body
            else:
                root=np.linalg.norm(delta)
                vel=min(np.linalg.norm(delta-va*span),np.linalg.norm(delta-vb*span))
                if root>.64+.145*span or vel>.62+.088*span:continue
                if observed is not None:
                    evidence=observed(a,b)
                else:evidence=0.
                if span>12 and evidence<.34 and (root>1.15 or span>22):continue
                cost=.10+.22*span/42+.26*vel+.004*c+.29*body-.28*evidence
            cost+=.09*(not same)+.15*(a['team']!=b['team'])
            if cost<.79:costs[i,j]=cost
    row,col=linear_sum_assignment(np.c_[costs,np.full((size,size),.79)])
    return {int(i):int(j) for i,j in zip(row,col) if j<size and costs[i,j]<.79}

