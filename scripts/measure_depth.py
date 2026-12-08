"""Sample marked regions and robustly estimate a plane in relative inverse depth."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


def rectangle(frame,box):
    h,w=frame.shape
    left,top,right,bottom=box
    ys,xs=np.mgrid[max(0,int(top*h)):min(h,math.ceil(bottom*h)):2,
                   max(0,int(left*w)):min(w,math.ceil(right*w)):2]
    z=np.asarray(frame[ys,xs],dtype=np.float32)
    valid=np.isfinite(z)&(z>0)
    return np.column_stack(((xs[valid]+.5)/w,(ys[valid]+.5)/h,z[valid]))


def plane(rows,focal,aspect):
    if len(rows)<30:
        return None
    x=(rows[:,0]-.5)*36/focal
    y=(.5-rows[:,1])*36/focal*aspect
    design=np.column_stack((x,y,np.ones_like(x)))
    expected=1/rows[:,2]
    testing=np.arange(len(rows))%4==1
    train=~testing
    for _ in range(5):
        coef=np.linalg.lstsq(design[train],expected[train],rcond=None)[0]
        estimate=design@coef
        err=np.abs(estimate-expected)/expected
        if np.count_nonzero(train)<25:
            return None
        limit=max(.035,2.8*np.median(err[train]))
        train=(err<limit)&~testing
    unit=coef/np.linalg.norm(coef)
    if unit[1]<0:
        unit=-unit
    good=testing&(estimate>0)
    predict=float(np.median(np.abs(np.log(estimate[good]/expected[good])))) if good.any() else None
    return {"coefficients":coef.tolist(),"pitch_down_deg":math.degrees(math.asin(np.clip(-unit[2],-1.,1.))),
            "roll_deg":math.degrees(math.atan2(unit[0],unit[1])),"heldout_log_error":predict,
            "inliers":int(train.sum()),"samples":len(rows),
            "inverse_depth_p10_p90_ratio":float(np.quantile(expected,.9)/np.quantile(expected,.1))}


def analyze(depth,plan,marks):
    ratio=plan["source"]["height"]/plan["source"]["width"]
    report=[]
    for row in marks["frames"]:
        f=row["frame"]
        shot=next(s for s in plan["shots"] if s["start"]<=f<s["end"])
        t=(f-shot["start"])/max(1,shot["end"]-shot["start"]-1)
        keys=np.asarray(shot["staging"]["camera"],float)
        focal=float(np.interp(t,keys[:,0],keys[:,7]))
        sample=np.asarray(depth[f],dtype=np.float32)
        regions={}
        for name,box in row.get("regions",{}).items():
            pixels=rectangle(sample,box)
            if len(pixels):
                p10,middle,p90=np.quantile(pixels[:,2],[.10,.50,.90])
                regions[name]={"box":box,"median":float(middle),"p10":float(p10),"p90":float(p90),"points":len(pixels)}
        ratios={key:regions[a]["median"]/regions[b]["median"] for a,b,key in row.get("pairs",[])
                if a in regions and b in regions}
        pixels=np.vstack([rectangle(sample,box) for box in row["ground"]]) if row.get("ground") else np.empty((0,3))
        report.append({"frame":f,"shot":shot["id"],"nominal_focal_mm":focal,"regions":regions,
                       "ratios":ratios,"plane":plane(pixels,focal,ratio)})
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("depth","plan","marks","out"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    load=lambda path:json.loads(path.read_text(encoding="utf-8"))
    manifest=load(args.depth/"manifest.json")
    plan=load(args.plan)
    assert manifest["source"]["sha256"]==plan["source"]["sha256"]
    frames=analyze(np.load(args.depth/"relative_depth.npy",mmap_mode="r"),plan,load(args.marks))
    args.out.write_text(json.dumps({"source_sha256":plan["source"]["sha256"],"frames":frames},ensure_ascii=False,indent=2),
                        encoding="utf-8")
    print("MEASURED",len(frames),"frames",flush=True)
