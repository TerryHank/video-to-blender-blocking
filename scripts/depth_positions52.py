"""Calibrate optical depth against visible court pixels and measure each observed torso."""
import json,sys
from pathlib import Path
import cv2,numpy as np
from scipy.ndimage import median_filter,gaussian_filter1d

def main():
    video,state=map(Path,sys.argv[1:])
    poses=json.loads((state/'pose_fused.json').read_text())
    camera=np.load(state/'camera_fidelity.npz');E,K,C=[camera[k] for k in ('w2c','K','C')]
    cap=cv2.VideoCapture(str(video))
    meta=json.loads((state/'depth/manifest.json').read_text())
    ratios=[];screen=[];floors=[]
    for shot in meta['shots']:
        a,b=shot['start'],shot['end']
        with np.load(state/'depth'/f'shot_{a:06d}.npz') as arr: block=arr['depth']
        for f in range(a,b):
            ok,image=cap.read()
            if not ok:raise RuntimeError(f)
            image=cv2.resize(image,(640,360),interpolation=cv2.INTER_AREA)
            z=cv2.resize(block[f-a].astype(np.float32),(640,360),interpolation=cv2.INTER_NEAREST)
            hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
            sample=np.zeros((360,640),bool);sample[85:345:9,4:635:9]=True
            sample&=(hsv[:,:,0]<31)&(hsv[:,:,1]>23)&(hsv[:,:,1]<162)&(hsv[:,:,2]>125)
            sample[279:341,458:624]=False
            rows=poses.get(str(f),[])
            for row in rows:
                x,y,ww,hh=np.rint(row['box']).astype(int)
                sample[max(0,y-3):min(360,y+hh+3),max(0,x-3):min(640,x+ww+3)]=False
            yy,xx=np.where(sample)
            ray=np.c_[xx,yy,np.ones(len(xx))]@np.linalg.inv(K[f]).T@E[f,:3,:3]
            true=-C[2]/np.minimum(ray[:,2],-.025)
            xyz=ray*true[:,None]+C
            pred=z[yy,xx]
            use=(abs(xyz[:,0])<14.3)&(abs(xyz[:,1])<7.62)&(pred>.1)&np.isfinite(pred)
            ratio=true[use]/pred[use]
            ratios.append(np.median(ratio) if len(ratio)>18 else np.nan)
            floors.append(int(len(ratio)))
            people=[]
            for row in rows:
                joints=np.array(row['points']);core=joints[[5,6,12,11]]
                x,y,ww,hh=row['box']
                c=core[core[:,2]>.28,:2].mean(axis=0) if sum(core[:,2]>.28)>=3 else [x+ww*.5,y+hh*.40]
                u,v=np.rint(c).astype(int)
                rx=max(2,round(ww*.10));ry=max(3,round(hh*.105))
                crop=z[max(0,v-ry):max(0,v+ry+1),max(0,u-rx):max(0,u+rx+1)]
                values=crop[np.isfinite(crop)&(crop>.1)]
                if len(values)<4: people.append(None); continue
                low,depth,high=np.percentile(values,[20,50,80])
                people.append([float(c[0]),float(c[1]),float(depth),float((high-low)/depth)])
            screen.append(people)
    idx=np.where(np.isfinite(ratios))[0]; scale=np.interp(np.arange(len(E)),idx,np.asarray(ratios)[idx])
    scale=np.exp(gaussian_filter1d(median_filter(np.log(scale),size=7),3.0))
    for f,rows in enumerate(screen):
        for row in rows:
            if row:row[2]*=float(scale[f])
    report=dict(torso=screen,scale=scale.tolist(),court_samples=floors,calibrated_frames=len(idx))
    (state/'depth_roots.json').write_text(json.dumps(report,separators=(',',':')))
    print('Depth scale percentiles',np.percentile(scale,[10,50,90]),'calibrated frames',len(idx))
if __name__=='__main__':main()
