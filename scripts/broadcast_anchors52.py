"""Refine a fixed optical center and smooth shot-wide framing from source landmarks."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

def court(side):
    line=47*.3048; foul=line-19*.3048; half=8*.3048
    return np.array([[side*foul,half,0],[side*foul,-half,0],[side*line,half,0],[side*line,-half,0],[side*(line-1.575),0,3.048],[side*line,25*.3048,0]])

def observations(rows):
    for f,row in rows.items():
        for xyz,uv in zip(court(row[0]),row[1:]):
            if uv is not None:yield int(f),xyz,uv

def refine(state,marks=None):
    q=np.load(state/'camera_fidelity.npz');E=q['w2c'].copy();K=q['K'].copy();C=q['C'].copy()
    auto=json.loads((state/'court_observations.json').read_text())
    rows=[(r['frame'],xyz,uv,.28) for r in auto for xyz,uv in zip(r['xyz'],r['uv'])]
    if marks:
        rows.extend((f,xyz,uv,3.) for f,xyz,uv in observations(json.loads(marks.read_text())['train']))
    f=np.array([r[0] for r in rows]);xyz=np.array([r[1] for r in rows]);uv=np.array([r[2] for r in rows]);w=np.array([r[3] for r in rows])
    knots=np.unique(np.r_[np.arange(0,len(E),105),len(E)-1]);n=len(knots)
    blend=CubicSpline(knots,np.eye(n),bc_type='natural')(np.arange(len(E)))
    def calc(param,indices,points):
        bias=(blend[indices]@param[3:].reshape(n,4))/1000
        r=Rotation.from_rotvec(bias[:,:3]).as_matrix()@E[indices,:3,:3]
        z=np.einsum('nij,nj->ni',r,points-(C+param[:3]))
        return z[:,:2]/z[:,2:]*K[indices,0,0,None]*np.exp(bias[:,3,None])+[320,180]
    def cost(param):
        curve=param[3:].reshape(n,4)
        return np.r_[((calc(param,f,xyz)-uv)*w[:,None]).ravel(),
                     (np.diff(curve,axis=0)*.62).ravel(),(np.diff(curve,2,axis=0)*1.4).ravel(),
                     (curve*np.array([.035,.035,.08,.018])).ravel(),param[:3]*.45]
    result=least_squares(cost,np.zeros(3+4*n),loss='soft_l1',f_scale=3,x_scale='jac',max_nfev=100)
    bias=blend@result.x[3:].reshape(n,4)/1000
    C+=result.x[:3];rot=Rotation.from_rotvec(bias[:,:3]).as_matrix()@E[:,:3,:3]
    E[:,:3,:3]=rot;E[:,:3,3]=-(rot@C)
    K[:,0,0]*=np.exp(bias[:,3]);K[:,1,1]=K[:,0,0]
    np.savez_compressed(state/'camera_fidelity.npz',C=C,K=K,w2c=E,frame=np.arange(len(E)))
    cam=json.loads((state/'final_camera.json').read_text());cam['mount']=C.tolist()
    for i,t in enumerate(cam['tracks']):t.update(R=rot[i].tolist(),t=E[i,:3,3].tolist(),f=float(K[i,0,0]))
    (state/'final_camera.json').write_text(json.dumps(cam,separators=(',',':')))
    print('shared center',C,'absolute anchors',len(rows),'knots',n,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('state',type=Path);p.add_argument('--source-marks',type=Path)
    a=p.parse_args();refine(a.state,a.source_marks)
