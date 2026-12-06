"""Apply slowly varying rotation and zoom offsets from reviewed original-frame landmarks."""
import json,sys
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from broadcast_anchors52 import court

def main():
    state,marks=map(Path,sys.argv[1:])
    d=np.load(state/'camera_fidelity.npz');C=d['C'];K=d['K'].copy();E=d['w2c'].copy()
    obs=json.loads(marks.read_text())['focus_full_resolution']
    n=len(E);frame=np.arange(n);curve=np.zeros((n,4))
    for key,record in obs.items():
        i=int(key);valid=[t for t,v in enumerate(record[1:]) if v is not None]
        xyz=court(record[0])[valid];rays=(xyz-C)@E[i,:3,:3].T
        target=np.array([record[t+1] for t in valid])/2
        def err(x):
            q=rays@Rotation.from_rotvec(x[:3]/1000).as_matrix().T
            pix=q[:,:2]/q[:,2:]*K[i,0,0]*np.exp(x[3]/1000)+[320,180]
            return np.r_[(pix-target).ravel(),x*np.array([.012,.012,.12,.025])]
        fit=least_squares(err,np.zeros(4),loss='soft_l1',f_scale=1.4).x
        t=np.clip(abs(frame-i)/65,0,1)
        curve+=((1+np.cos(np.pi*t))*.5)[:,None]*fit
    R=Rotation.from_rotvec(curve[:,:3]/1000).as_matrix()@E[:,:3,:3]
    E[:,:3,:3]=R;E[:,:3,3]=-(R@C)
    K[:,0,0]*=np.exp(curve[:,3]/1000);K[:,1,1]=K[:,0,0]
    np.savez_compressed(state/'camera_fidelity.npz',C=C,K=K,w2c=E,frame=frame)
    cam=json.loads((state/'final_camera.json').read_text())
    for i,t in enumerate(cam['tracks']):t.update(R=R[i].tolist(),t=E[i,:3,3].tolist(),f=K[i,0,0])
    (state/'final_camera.json').write_text(json.dumps(cam,separators=(',',':')))
if __name__=='__main__':main()
