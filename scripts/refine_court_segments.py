"""Local camera correction using original-video marks at reviewed residual spans."""
import numpy as np,json,sys
from pathlib import Path
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
infile,marks_path,output=map(Path,sys.argv[1:])
spec=json.loads(marks_path.read_text(encoding="utf-8-sig"))
A=np.load(infile)
R0=A["w2c"][:,:3,:3];C=A["C"];f0=A["K"][:,0,0]
L=94*.3048;B=50*.3048;E=19*.3048;Y=8*.3048
positive=[[L/2-E,Y,0],[L/2,Y,0],[L/2,-Y,0],[L/2-E,-Y,0],[L/2-1.575,0,3.048]]
negative=[[-L/2,Y,0],[-L/2+E,Y,0],[-L/2+E,-Y,0],[-L/2,-Y,0],[-L/2+1.575,0,3.048]]
data={int(f):{k:({int(i):t for i,t in v.items()} if k in ("left","right") else v) for k,v in info.items()} for f,info in spec["frames"].items()}
s0=np.column_stack((Rotation.from_matrix(R0).as_rotvec(),f0))
def proj(v,R,f):
 Q=(v-C)@R.T
 return Q[:,:2]/np.maximum(Q[:,2:],.01)*f+[320,180]
corr={}
for f,marks in data.items():
    st=s0[f].copy()
    w=[];uv=[]
    for key,model in [("right",positive),("left",negative)]:
        for idx,o in marks.get(key,{}).items():
            w.append(model[idx]);uv.append(o)
    w=np.array(w).reshape(-1,3);uv=np.array(uv).reshape(-1,2)
    mid=marks.get("mid")
    def loss(b):
        R=Rotation.from_rotvec(b[:3]).as_matrix()
        res=[]
        if len(uv):res.extend(((proj(w,R,b[3])-uv)*1.4).ravel())
        if mid:
            a,c,cy=mid
            A1=np.asarray(a);C1=np.asarray(c);normal=np.array([C1[1]-A1[1],A1[0]-C1[0]])
            normal=normal/np.linalg.norm(normal)
            line=proj(np.array([(0,B/2,0),(0,0,0),(0,-B/2,0)]),R,b[3])
            res.extend(((line-A1)@normal*1.55).tolist())
            # Midcourt's intersection with far sideline and graphic center as independent row cues.
            res.extend([(line[0,1]-a[1])*.88,(line[1,1]-cy)*.56])
        res.extend(((b[:3]-st[:3])*24.).tolist())
        res.append((b[3]-st[3])*.012)
        return res
    lo=np.r_[st[:3]-.16,max(385,st[3]*.77)];hi=np.r_[st[:3]+.16,min(2400,st[3]*1.27)]
    new=least_squares(loss,st,bounds=(lo,hi),loss="soft_l1",f_scale=3.0,max_nfev=45).x
    print(f,round(np.linalg.norm(new[:3]-st[:3]),3),round(new[3]-st[3],1),flush=True)
    corr[f]=new-st
delta=np.zeros_like(s0)
for lo,hi in spec["windows"]:
    knots=sorted(k for k in corr if lo<=k<=hi)
    values=[corr[k] for k in knots]
    if knots[0]>lo:knots.insert(0,lo);values.insert(0,np.zeros(4))
    if knots[-1]<hi:knots.append(hi);values.append(np.zeros(4))
    delta[lo:hi+1]=PchipInterpolator(knots,np.stack(values),axis=0)(np.arange(lo,hi+1))
s=s0+delta
R=Rotation.from_rotvec(s[:,:3]).as_matrix()
T=-np.einsum("fij,j->fi",R,C)
K=A["K"].copy();K[:,0,0]=K[:,1,1]=s[:,3]
E=A["w2c"].copy();E[:,:3,:3]=R;E[:,:3,3]=T
np.savez_compressed(output,w2c=E,K=K,frame=A["frame"],wh=A["wh"],C=C)
