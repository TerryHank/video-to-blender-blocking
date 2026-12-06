from pathlib import Path
import json,numpy as np,sys
p,source=map(Path,sys.argv[1:])
raw=json.loads((p/"pose_fused.json").read_text(encoding="utf-8"))
m=json.loads((source/"manifest.json").read_text(encoding="utf-8"))
out={};n=0
for shot in m["shots"]:
 a,b=shot["start"],shot["end"]
 with np.load(source/f"shot_{a:06d}.npz") as z:
  block=z["depth"]
 h,w=block.shape[1:]
 for f in range(a,b):
  obs=raw.get(str(f))
  if obs is None:continue
  d=block[f-a]
  def read(x,y):
   a=int(round(x/640*(w-1)));b=int(round(y/360*(h-1)))
   if not (0<=a<w and 0<=b<h):return None
   z=d[max(0,b-2):b+3,max(0,a-2):a+3]
   z=z[np.isfinite(z)&(z>0)].astype(np.float32)
   return float(np.median(z)) if len(z)>=6 else None
  frame=[]
  for item in obs:
   jt=np.array(item["points"])
   c=jt[[5,6,11,12],:2].mean(axis=0);base=read(*c)
   hints=[]
   for x,y,conf in jt:
    measure=read(x,y) if base and conf>=.32 else None
    ratio=measure/base if measure else -1
    if not .91<ratio<1.09:hints.append(None)
    else:hints.append(round(float(ratio),5));n+=1
   frame.append(hints)
  out[f]=frame
(p/"fidelity_depth_hints.json").write_text(json.dumps(dict(ratios=out,valid=n,model=m["checkpoint"]),separators=(",",":")),encoding="utf-8")
print("TILE_DEPTH",len(out),n,flush=True)

