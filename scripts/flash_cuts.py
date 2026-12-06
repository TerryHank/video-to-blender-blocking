"""Exposure-normalized continuity checks for candidate hard cuts."""
import cv2
import numpy as np

def matching_structure(before,after):
    sift=cv2.SIFT_create(nfeatures=550,contrastThreshold=.018)
    clahe=cv2.createCLAHE(clipLimit=2.4,tileGridSize=(8,8))
    mask=np.full(before.shape,255,np.uint8)
    h,w=before.shape
    mask[int(.76*h):,int(.70*w):]=0
    a,x=sift.detectAndCompute(clahe.apply(before),mask)
    b,y=sift.detectAndCompute(clahe.apply(after),mask)
    if x is None or y is None or len(y)<4:
        return False,0
    bf=cv2.BFMatcher(cv2.NORM_L2)
    matches=[i for pair in bf.knnMatch(x,y,k=2) if len(pair)==2 for i,j in [pair] if i.distance<j.distance*.76]
    if len(matches)<9:
        return False,len(matches)
    aa=np.float32([a[v.queryIdx].pt for v in matches])
    bb=np.float32([b[v.trainIdx].pt for v in matches])
    H,mask=cv2.findHomography(aa,bb,cv2.USAC_MAGSAC,2.8,maxIters=750,confidence=.995)
    if H is None or mask is None:
        return False,0
    good=mask.ravel()>0
    n=int(good.sum())
    if n<10:return False,n
    span=np.ptp(aa[good],axis=0)
    return bool(n>=10 and n>=.45*len(matches) and span[0]>.25*w and span[1]>.19*h),n

def classify(candidates,luma):
    means=np.array([float(im.mean()) for im in luma])
    white=np.array([float((im>240).mean()) for im in luma])
    cuts=[0]
    flashes=[]
    audit=[]
    for f in sorted(set(candidates)-{0}):
        prev=max(0,f-1)
        scale=max(0,f-4)
        ref=float(np.median(means[scale:f]))
        ww=float(np.median(white[scale:f]))
        later=range(f+1,min(len(luma),f+6))
        returned=[i for i in later if abs(means[i]-ref)<15 and white[i]<ww+.10]
        rise=(means[f]-ref>=14 and white[f]-ww>.065) or white[f]-ww>.21
        stable,n=matching_structure(luma[prev],luma[returned[0]]) if rise and returned else (False,0)
        if rise and returned and stable:
            flashes.extend(range(f,returned[0]))
            audit.append(dict(frame=f,classification="flash",structure_inliers=n,returned=returned[0]))
            continue
        cuts.append(f)
        audit.append(dict(frame=f,classification="cut",structure_inliers=n))
    return cuts,sorted(set(flashes)),audit

