"""Extract paint corners and background flow from the original broadcast."""
import json,sys
from pathlib import Path
import cv2
import numpy as np
from camera import interframe
from court_calibrate import observation, quad_hint

def observe(video, state):
    steps,support,size=interframe(str(video))
    S=np.diag([640/size[0],360/size[1],1.])
    steps=S@steps@np.linalg.inv(S)
    np.savez_compressed(state/'source_flow.npz',H=steps,support=support)
    cap=cv2.VideoCapture(str(video))
    found=[]
    for f in range(len(steps)):
        ok,image=cap.read()
        if not ok: raise RuntimeError(f)
        if f%5: continue
        image=cv2.resize(image,(640,360),interpolation=cv2.INTER_AREA)
        quads,mid,_=observation(image)
        for q in sorted(quads,key=lambda a:-a['area']):
            z=quad_hint(q,850.)
            if z is None:continue
            found.append(dict(frame=f,xyz=q['world'].tolist(),uv=q['uv'].tolist(),C=z[0].tolist(),pose=z[1].tolist()))
            break
    (state/'court_observations.json').write_text(json.dumps(found))
    print('source paint observations',len(found),flush=True)
    cap.release()
    return found

def main():
    observe(Path(sys.argv[1]), Path(sys.argv[2]))

if __name__=='__main__':main()
