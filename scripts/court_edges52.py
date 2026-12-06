"""Recover lane corners from two independently observed projected paint boundaries."""
import json,sys
from pathlib import Path
import cv2,numpy as np
from broadcast_anchors52 import court

def fit_line(im,mask,a,b,inside,ticks):
    direction=b-a;unit=direction/max(np.linalg.norm(direction),1e-8);norm=np.array([-unit[1],unit[0]])
    norm*=np.sign((inside-(a+b)/2)@norm)
    x=a+ticks[:,None]*direction
    r=np.arange(-20.,21.,.5)
    loc=x[:,None,:]+r[None,:,None]*norm
    def get(field,delta):
        uv=np.rint(loc+delta*norm).astype(int)
        return field[uv[:,:,1].clip(0,359),uv[:,:,0].clip(0,639)]
    good=(loc[:,:,0]>4)&(loc[:,:,0]<635)&(loc[:,:,1]>35)&(loc[:,:,1]<345)&(get(mask,0)==0)
    # Blue on the inside, hardwood on the outside.
    score=(get(im,2.7)+get(im,4.8)-get(im,-2.7)-get(im,-4.8))*.5
    score=np.where(good,score,-10.)-.005*abs(r)
    take=score.argmax(axis=1);ok=score[np.arange(len(x)),take]>.48
    p=loc[np.arange(len(x)),take][ok]
    if len(p)<7:return None
    for _ in range(3):
        vx,vy,xx,yy=cv2.fitLine(p.astype('f'),cv2.DIST_HUBER,0,.01,.01).ravel()
        line=np.array([-vy,vx,vy*xx-vx*yy]);dist=abs(p@line[:2]+line[2])
        if len(p[dist<2.5])<6:return None
        p=p[dist<2.5]
    if abs(vx*unit[1]-vy*unit[0])>.12:return None
    if np.ptp(p@unit)<max(16.,min(np.linalg.norm(direction)*.25,65.)):return None
    return line

def main():
    src,state,marks,out=map(Path,sys.argv[1:])
    d=np.load(state/'camera_before.npz');det=json.loads((state/'bodd_source.json').read_text())
    doc=json.loads(marks.read_text());reference_frames=set(map(int,doc.get('focus_full_resolution',{}))) | set(map(int,doc.get('audit',{}))) | set(doc.get('reserved_frame0',[]))
    cap=cv2.VideoCapture(str(src)); measurements={}
    audit={}
    for i in range(len(d['K'])):
        if not cap.grab():raise RuntimeError(i)
        if i%17 and i not in reference_frames:continue
        ok,im=cap.retrieve();assert ok
        im=cv2.resize(im,(640,360),interpolation=cv2.INTER_AREA)
        # BGR chromatic contrast is positive inside the navy paint, negative on wood.
        blue=np.clip((im[:,:,0].astype(float)-im[:,:,2].astype(float)+21)/67,0,1)
        mask=np.zeros((360,640),np.uint8);mask[278:337,462:625]=1
        for b in det[str(i)]:
            if b['kind'] not in ('player','referee'):continue
            x,y,w,h=np.rint(b['box']).astype(int);cv2.rectangle(mask,(x-2,y-2),(x+w+2,y+h+2),1,-1)
        for side in (-1,1):
            xyz=court(side);v=(xyz@d['w2c'][i,:3,:3].T+d['w2c'][i,:3,3])@d['K'][i].T
            if min(v[:,2])<=0:continue
            uv=v[:,:2]/v[:,2:];a,b,c,e=uv[:4];center=(a+b+c+e)*.25
            if max(a[0],b[0],c[0],e[0])<-12 or min(a[0],b[0],c[0],e[0])>652:continue
            seq=np.linspace(.04,.96,65)
            far=fit_line(blue,mask,a,c,center,seq);near=fit_line(blue,mask,b,e,center,seq)
            foul=fit_line(blue,mask,a,b,center,seq)
            # Outside the key the out-of-bounds baseline contrasts with the playing floor.
            baseline=fit_line(blue,mask,c,e,2*c-center,np.r_[np.linspace(-.85,-.07,41),np.linspace(1.08,1.82,41)])
            points=[]
            for k,(l,m) in enumerate(((foul,far),(foul,near),(baseline,far),(baseline,near))):
                q=None
                if l is not None and m is not None:
                    h=np.cross(l,m)
                    if abs(h[2])>.05:
                        p=h[:2]/h[2]
                        if np.linalg.norm(p-uv[k])<34 and 0<=p[0]<640 and 25<=p[1]<351:q=p.tolist()
                points.append(q)
            if sum(v is not None for v in points)<2:continue
            if i in reference_frames:audit[str(i)]=[side,*points]
            elif str(i) not in doc['train'] and min((abs(i-t) for t in reference_frames),default=999)>4:measurements[str(i)]=[side,*points]
    (state/'edge_audit.json').write_text(json.dumps(audit,indent=2))
    doc['train'].update(measurements)
    out.write_text(json.dumps(doc));print('added original RGB anchors',len(measurements),'scored',audit)
if __name__=='__main__':main()
