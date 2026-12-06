"""Check new ball candidates against source color, shape and neighboring reliable observations."""
import json,sys,itertools
from pathlib import Path
from collections import Counter
import cv2,numpy as np

def main():
    video,state=map(Path,sys.argv[1:])
    path=state/'ball_evidence_final.json';doc=json.loads(path.read_text());points={int(f):v for f,v in doc['points'].items()}
    cap=cv2.VideoCapture(str(video));n=int(cap.get(7));imgs=[]
    for f in range(n):
        ok,im=cap.read();assert ok
        imgs.append(cv2.resize(im,(640,360),interpolation=cv2.INTER_AREA))
    def appearance(f,uv,diam):
        side=int(np.clip(round(diam),5,16))
        patch=cv2.getRectSubPix(imgs[f],(side,side),tuple(map(float,uv)))
        hsv=cv2.cvtColor(patch,cv2.COLOR_BGR2HSV)
        yy,xx=np.indices((side,side));inside=(xx-(side-1)/2)**2+(yy-(side-1)/2)**2<(.40*side)**2
        b,g,r=patch.astype(float).transpose(2,0,1)
        orange=(r-g>14)&(g>=b-2)&(r-b>25)&(hsv[:,:,0]<25)&(hsv[:,:,2]>45)&(hsv[:,:,2]<231)
        return orange[inside].mean()
    removed=[]
    for f,p in list(points.items()):
        if p[4]=='independent-detector' and appearance(f,p[:2],p[2])<.60:
            del points[f];removed.append(f)
    reliable={f:p for f,p in points.items() if p[4] in ('detected','tile-detected','independent-detector') and appearance(f,p[:2],p[2])>.56}
    for missing,group in itertools.groupby(range(n),lambda f:f not in points):
        ids=list(group)
        if not missing:continue
        for f in ids:
            near=sorted((k for k in reliable if abs(k-f)<=13),key=lambda k:abs(k-f))[:6]
            left=[k for k in near if k<f];right=[k for k in near if k>f]
            if not left or not right:continue
            a=max(left);b=min(right)
            t=(f-a)/(b-a)
            center=(1-t)*np.array(reliable[a][:2])+t*np.array(reliable[b][:2])
            dia=(1-t)*reliable[a][2]+t*reliable[b][2]
            uv=np.rint(center).astype(int);x,y=np.clip(uv-43,[0,0],[554,274])
            roi=imgs[f][y:y+86,x:x+86]
            c0,c1,c2=roi.astype(float).transpose(2,0,1)
            mask=((c2-c1>14)&(c1>=c0-2)&(c2-c0>25)&(c2<231)&(c2>45)).astype(np.uint8)
            count,_,stats,ct=cv2.connectedComponentsWithStats(mask)
            candidates=[]
            for j in range(1,count):
                xx,yy,w,h,area=stats[j]
                if not (.31*dia<=w<=1.75*dia and .31*dia<=h<=1.75*dia and .55<w/h<1.75 and area/(w*h)>.54):continue
                pos=ct[j]+[x,y];error=np.linalg.norm(pos-center)
                if error>3+min(16,2*min(b-f,f-a)):continue
                if appearance(f,pos,dia)<.66:continue
                size=int(np.clip(round(dia*1.6),9,29))
                patch=cv2.getRectSubPix(imgs[f],(size,size),tuple(pos.astype('f')))
                correlations=[]
                for k in near:
                    ref=cv2.getRectSubPix(imgs[k],(size,size),tuple(np.array(reliable[k][:2],np.float32)))
                    correlations.append(float(cv2.matchTemplate(patch,ref,cv2.TM_CCOEFF_NORMED)[0,0]))
                if max(correlations)<.53:continue
                candidates.append((max(correlations)-.025*error,pos))
            if candidates:
                quality,pos=max(candidates,key=lambda s:s[0])
                if quality>.40:points[f]=[*pos,dia,float(quality),'color-template-observation']
    manual_path=state/'reviewed_ball_pixels.json'
    if manual_path.exists():
        reviewed=json.loads(manual_path.read_text())
        for i in reviewed.get('rejected_detector_frames',[]):
            if i in points and points[i][4]=='independent-detector':
                del points[i];removed.append(i)
        for f,p in reviewed['observations'].items():
            i=int(f)
            if i not in points: points[i]=[p[0]/2,p[1]/2,p[2]/2,1.,'source-reviewed']
    report=dict(Counter(v[4] for v in points.values()));report.update(missing=n-len(points),rejected_candidates=len(removed))
    path.write_text(json.dumps(dict(points=points,report=report),separators=(',',':')))
    print(report,flush=True)
if __name__=='__main__':main()
