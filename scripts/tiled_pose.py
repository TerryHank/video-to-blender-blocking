import cv2,json,time,sys
import numpy as np
from pathlib import Path
src,weights,out=map(Path,sys.argv[1:])
cv2.setNumThreads(6)
net=cv2.dnn.readNetFromONNX(str(weights))
reader=cv2.VideoCapture(str(src))
res={}
tic=time.perf_counter()
def observations(tile,offset,gain):    
    net.setInput(cv2.dnn.blobFromImage(tile,1./255.,(640,640),swapRB=True,crop=False))
    a=net.forward()[0].T
    active=a[a[:,4]>.185]
    ret=[]
    for p in active:
        x,y,w,h=p[:4]
        x,y=x/gain+offset[0],y/gain+offset[1]
        w,h=w/gain,h/gain
        if not (14<w<175 and 35<h<300):continue
        if not (70<y+h/2<718):continue
        if x>920 and 568<y<672:continue
        joints=p[5:].reshape(17,3).copy()
        joints[:,:2]/=gain;joints[:,:2]+=offset
        credible=int(np.sum(joints[[5,6,11,12,13,14,15,16],2]>.35))
        if credible<4:continue
        box=np.array([x-w/2,y-h/2,w,h],np.float32)
        ret.append((box,joints,float(p[4])+.014*credible))
    return ret

# WBF by overlapping same person; retain accurate limb maxima instead of fusing left and right overlap.
for f in range(int(reader.get(cv2.CAP_PROP_FRAME_COUNT))):
    ok,img=reader.read()
    if not ok:break
    if f%3 and f!=int(reader.get(cv2.CAP_PROP_FRAME_COUNT))-1:continue
    img=cv2.resize(img,(1280,720),interpolation=cv2.INTER_AREA)
    small=cv2.resize(img,(640,360),interpolation=cv2.INTER_AREA)
    whole=cv2.copyMakeBorder(small,140,140,0,0,cv2.BORDER_CONSTANT,value=(114,114,114))
    det=observations(whole,(0,-280),.5)
    for x in (0,320,640):
        det.extend(observations(img[39:679,x:x+640],(x,39),1.))
    hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV)
    if not det:
        res[f]=[];continue
    chosen=cv2.dnn.NMSBoxes([v[0].tolist() for v in det],[v[2] for v in det],.22,.42)
    frame=[]
    for k in np.asarray(chosen).reshape(-1):
        bb,pts,conf=det[k]
        x,y,w,h=bb
        if y+h>722 or y+h<165:continue
        xx,yy=np.rint(pts[[5,6,11,12],:2].mean(axis=0)).astype(int)
        qw=max(4,round(w*.19));qh=max(5,round(h*.105))
        patch=hsv[max(0,yy-qh):min(720,yy+qh+1),max(0,xx-qw):min(1280,xx+qw+1)]
        if patch.size:
           light=float(np.percentile(patch[:,:,2],42))
           shirt=[float(np.median(patch[:,:,n])) for n in range(3)]
        else:light=138;shirt=[0,0,138]
        pts=pts.copy();pts[:,:2]/=2
        frame.append(dict(box=(bb/2).round(3).tolist(),points=pts.round(3).tolist(),score=round(conf,3),light=light,shirt=shirt))
    res[f]=frame
    if f%150==0:print("TILE_POSE",f,len(frame),round(time.perf_counter()-tic,1),flush=True)
out.write_text(json.dumps(res,separators=(",",":")),encoding="utf-8")
print("TILE_DONE",len(res),time.perf_counter()-tic,flush=True)

