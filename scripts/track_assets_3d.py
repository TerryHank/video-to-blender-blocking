
"""Track named assets with SAM 3.1 and fuse axial depth with a calibrated camera."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import cv2
import numpy as np

from camera import HALF, SIDE, camera_matrix, project


def extent(mask):
    x,y,w,h = cv2.boundingRect(mask)
    return (x,y,x+w,y+h), mask[y:y+h,x:x+w]


@dataclass
class Observation:
    box: tuple
    png: bytes
    score: float


def decode_masks(outputs,width,height):
    ids=outputs.get('out_obj_ids',[])
    scores=outputs.get('out_probs',np.ones(len(ids)))
    raw=outputs.get('out_binary_masks',[])
    for oid,score,value in zip(ids,scores,raw):
        if hasattr(value,'detach'):
            value=value.detach().cpu().numpy()
        mask=np.asarray(value,dtype=np.uint8).reshape(height,width)
        box,chip=extent(mask)
        if cv2.countNonZero(chip)<5:
            continue
        ok,png=cv2.imencode('.png',chip*255,[cv2.IMWRITE_PNG_COMPRESSION,1])
        if not ok:
            raise RuntimeError('Cannot encode mask')
        yield int(oid),Observation(box,png.tobytes(),float(score))


def iou(a,b):
    a,b=np.asarray(a),np.asarray(b)
    intersect=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod()
    return intersect/max(1,(a[2:]-a[:2]).prod()+(b[2:]-b[:2]).prod()-intersect)


def join_window(previous,current,first_new,next_id):
    tab=defaultdict(list)
    for frame in set(previous)&set(current):
        if frame>=first_new:
            continue
        for old,a in previous[frame].items():
            for new,b in current[frame].items():
                overlap=iou(a.box,b.box)
                if overlap>.18:
                    tab[old,new].append(overlap)
    ranked=sorted(((float(np.mean(values))*min(1,len(values)/3),old,new)
                   for (old,new),values in tab.items()),reverse=True)
    mapped,used={},set()
    for value,old,new in ranked:
        if value>=.42 and old not in used and new not in mapped:
            used.add(old)
            mapped[new]=old
    for frame,rows in sorted(current.items()):
        if frame<first_new:
            continue
        canonical={}
        for oid,obs in rows.items():
            if oid not in mapped:
                mapped[oid]=next_id
                next_id+=1
            canonical[mapped[oid]]=obs
        previous[frame]=canonical
    return next_id


def materialize(cap,folder,a,b):
    cap.set(cv2.CAP_PROP_POS_FRAMES,a)
    for f in range(a,b):
        okay,frame=cap.read()
        if not okay or not cv2.imwrite(str(folder/f'{f-a:06d}.jpg'),frame,[cv2.IMWRITE_JPEG_QUALITY,97]):
            raise RuntimeError(f'Cannot read source frame {f}')


def track_sam31(args,width,height,n):
    import torch
    from sam3.model_builder import build_sam3_multiplex_video_predictor
    builder=build_sam3_multiplex_video_predictor
    import inspect
    options={'checkpoint_path':str(args.checkpoint),'use_fa3':False,'async_loading_frames':False,
             'use_rope_real':False,'compile':False,'warm_up':False,'max_num_objects':args.max_objects}
    predictor=builder(**{k:v for k,v in options.items() if k in inspect.signature(builder).parameters})
    init_state=predictor.model.init_state
    if 'offload_state_to_cpu' not in inspect.signature(init_state).parameters:
        # Some upstream multiplex builds inherit a dispatcher that passes this
        # keyword even though the underlying model only offloads video frames.
        def init_multiplex(*inputs,offload_state_to_cpu=False,**settings):
            return init_state(*inputs,**settings)
        predictor.model.init_state=init_multiplex
    result={name:{} for name in args.class_name}
    next_id={name:1 for name in args.class_name}
    cap=cv2.VideoCapture(str(args.video))
    for first in range(args.start,n,args.chunk):
        a=max(args.start,first-args.overlap)
        b=min(n,first+args.chunk)
        with TemporaryDirectory(prefix='asset-frames-',dir=args.output) as temporary:
            folder=Path(temporary)
            materialize(cap,folder,a,b)
            for name in args.class_name:
                sid=predictor.handle_request({'type':'start_session','resource_path':str(folder),
                                              'offload_video_to_cpu':True})['session_id']
                try:
                    prompt=predictor.handle_request({'type':'add_prompt','session_id':sid,'frame_index':0,
                                                    'text':name,'output_prob_thresh':args.threshold})
                    masks={a:dict(decode_masks(prompt['outputs'],width,height))}
                    for step in predictor.handle_stream_request({'type':'propagate_in_video','session_id':sid,
                             'propagation_direction':'forward','output_prob_thresh':args.threshold}):
                        f=a+int(step['frame_index'])
                        if a<=f<b:
                            masks[f]=dict(decode_masks(step['outputs'],width,height))
                    next_id[name]=join_window(result[name],masks,first,next_id[name])
                    print(f'{name}: source {a}..{b-1}, {len(masks)} frames, '
                          f'{sum(len(x) for x in masks.values())} mask instances',flush=True)
                finally:
                    predictor.handle_request({'type':'close_session','session_id':sid})
                    torch.cuda.empty_cache()
    cap.release()
    return result


def depth_scale(depth,matrices,centers,width,height,start,end):
    axes=np.meshgrid(np.linspace(-HALF+.6,HALF-.6,34),np.linspace(-SIDE+.5,SIDE-.5,16))
    court=np.c_[axes[0].ravel(),axes[1].ravel(),np.zeros(axes[0].size)]
    ratios=[]
    for frame in np.linspace(start,end-1,min(20,end-start),dtype=int):
        relative=court-centers[frame]
        uv=project(matrices[frame],relative)
        axial=relative@matrices[frame][2]
        good=(axial>0)&(uv[:,0]>0)&(uv[:,0]<width)&(uv[:,1]>0)&(uv[:,1]<height)
        if not good.any():
            continue
        d=depth[frame]
        ih,iw=d.shape
        x=np.minimum(iw-1,(uv[good,0]*iw/width).astype(int))
        y=np.minimum(ih-1,(uv[good,1]*ih/height).astype(int))
        samples=d[y,x].astype(float)
        ok=np.isfinite(samples)&(samples>2)
        ratios.extend((axial[good][ok]/samples[ok]).tolist())
    if len(ratios)<40:
        return 1.,len(ratios),None
    scale=float(np.median(ratios))
    scatter=float(np.median(np.abs(np.asarray(ratios)/scale-1)))
    return scale,len(ratios),scatter


def measurement(name,obs,depth,scale,matrix,center,shape):
    w,h=shape
    x,y,r,b=obs.box
    xy=np.array([(x+r)/2,(y+b)/2],dtype=float)
    if depth is not None:
        chip=cv2.imdecode(np.frombuffer(obs.png,np.uint8),cv2.IMREAD_GRAYSCALE)
        ph,pw=depth.shape
        dh,dw=max(1,round((b-y)*ph/h)),max(1,round((r-x)*pw/w))
        yy,xx=int(y*ph/h),int(x*pw/w)
        plane=depth[yy:yy+dh,xx:xx+dw]
        if plane.size:
            mask=cv2.resize(chip,tuple(plane.shape[::-1]),interpolation=cv2.INTER_AREA)>127
            values=plane[mask].astype(float)*scale
            values=values[np.isfinite(values)&(values>1)&(values<150)]
            if len(values)>=3:
                value=float(np.quantile(values,.42))
                uncertainty=max(.35,float(np.median(np.abs(values-value)))*1.7,value*.018)
                return np.r_[xy,value],uncertainty,'masked_depth'
    if name in ('basketball player','basketball referee'):
        xy[1]=b-2
        ray=np.linalg.solve(matrix,np.r_[xy,1.])
        if ray[2]<-.035:
            z=-center[2]/ray[2]
            return np.r_[xy,z],.42,'court_plane'
    return xy,None,'image_only'


class AssetState:
    def __init__(self):
        self.x=None
        self.cov=None
        self.last=None
        self.source=None
        self.size=None

    def update(self,observation,uncertainty,matrix,camera,dt,acceleration):
        if self.x is None and len(observation)==3:
            position=camera+np.linalg.solve(matrix,np.r_[observation[:2],1.])*observation[2]
            self.x=np.r_[position,[0.,0.,0.]]
            self.cov=np.diag([.22,.22,.32,12.,12.,12.])
            return True
        if self.x is None:
            return False
        self.predict(dt,acceleration)
        p=matrix@(self.x[:3]-camera)
        if p[2]<.05:
            return False
        predicted=np.r_[p[:2]/p[2],p[2]]
        rows=np.vstack(((matrix[:2]*p[2]-p[:2,None]*matrix[2])/p[2]**2,matrix[2]))
        k=len(observation)
        J=np.c_[rows[:k],np.zeros((k,3))]
        noise=np.diag([9.,9.,(uncertainty or 1.)**2][:k])
        residual=observation-predicted[:k]
        innovation=J@self.cov@J.T+noise
        gain=np.linalg.solve(innovation,J@self.cov).T
        if float(residual@np.linalg.solve(innovation,residual))<=25:
            self.x+=gain@residual
            error=np.eye(6)-gain@J
            self.cov=error@self.cov@error.T+gain@noise@gain.T
            return True
        return False

    def predict(self,dt,acceleration):
        if self.x is None:
            return
        trans=np.eye(6)
        trans[:3,3:]=dt*np.eye(3)
        noise=np.vstack((.5*dt*dt*np.eye(3),dt*np.eye(3)))*acceleration
        self.x=trans@self.x
        self.cov=trans@self.cov@trans.T+noise@noise.T


def process(args,tracks,matrices,centers,shape,fps,end):
    depth=None
    if args.depth:
        with np.load(args.depth) as archive:
            if not np.array_equal(archive['indices'],np.arange(len(matrices))):
                raise ValueError('Depth frame indices must match the camera timeline')
            depth=archive['depth']
        if depth.shape[0]!=len(matrices):
            raise ValueError('Depth and camera frame counts differ')
        scale,n,scatter=depth_scale(depth,matrices,centers,*shape,args.start,end)
    else:
        scale,n,scatter=1.,0,None
    states={}
    counts=Counter()
    with ZipFile(args.output/'asset_masks.zip','w') as masks, (args.output/'asset_tracks.jsonl').open('w',encoding='utf8') as data:
        for f in range(args.start,end):
            rows=[]
            matrix,center=matrices[f],centers[f]
            observed=set()
            for name,table in tracks.items():
                for oid,obs in table.get(f,{}).items():
                    key=name,oid
                    observed.add(key)
                    state=states.setdefault(key,AssetState())
                    if state.last is not None and f-state.last>args.coast+1:
                        state=states[key]=AssetState()
                    point,sigma,kind=measurement(name,obs,None if depth is None else depth[f],
                                                 scale,matrix,center,shape)
                    used=state.update(point,sigma,matrix,center,1/fps,15 if 'ball' in name and 'player' not in name else 4)
                    if len(point)==3 and used:
                        focal=np.linalg.norm(matrix[0]-.5*shape[0]*matrix[2])
                        size=(np.asarray(obs.box[2:])-obs.box[:2])*point[2]/focal
                        state.size=size if state.size is None else .82*state.size+.18*size
                    state.source=kind
                    state.last=f
                    file=f'{args.class_name.index(name):02d}/{f:06d}_{oid:04d}.png'
                    masks.writestr(file,obs.png)
                    counts[name]+=1
                    rows.append(record(name,oid,state,'observed',obs,file,used))
            for (name,oid),state in states.items():
                if (name,oid) not in observed and f-state.last<=args.coast:
                    state.predict(1/fps,15 if name=='basketball' else 4)
                    rows.append(record(name,oid,state,'predicted',None,None))
            data.write(json.dumps({'frame':f,'seconds':round(f/fps,5),'assets':rows},separators=(',',':'))+'\n')
    summary=dict(engine='SAM 3.1 Multiplex',frames=end-args.start,start=args.start,
                 fps=fps,counts=dict(counts),tracks=dict(Counter(name for name,_ in states)),
                 depth_scale=round(scale,5),court_scale_samples=n,
                 depth_scale_median_abs_relative_deviation=scatter,
                 depth_mode='DepthPro2 axial source data' if depth is not None else 'court geometry when applicable')
    (args.output/'asset_report.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    print(summary,flush=True)


def record(name,oid,state,status,obs,mask,used=False):
    return dict(id=f'{name}:{oid}',category=name,status=status,
                box=None if obs is None else obs.box,score=None if obs is None else obs.score,mask=mask,
                measurement=state.source if status=='observed' else None,
                filter_update=used,
                position_m=None if state.x is None else state.x[:3].round(4).tolist(),
                velocity_m_s=None if state.x is None else state.x[3:].round(4).tolist(),
                approximate_image_plane_size_m=None if state.size is None else state.size.round(4).tolist())


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for field in ('video','camera','checkpoint','output'):
        ap.add_argument(field,type=Path)
    ap.add_argument('--class-name',action='append',required=True)
    ap.add_argument('--depth',type=Path,help='Indexed axial depth NPZ with depth and indices arrays')
    ap.add_argument('--start',type=int,default=0)
    ap.add_argument('--count',type=int)
    ap.add_argument('--chunk',type=int,default=96)
    ap.add_argument('--overlap',type=int,default=10)
    ap.add_argument('--max-objects',type=int,default=16)
    ap.add_argument('--threshold',type=float,default=.55)
    ap.add_argument('--coast',type=int,default=12)
    args=ap.parse_args()
    document=json.loads(args.camera.read_text(encoding='utf8'))
    width,height=document['size']
    count=len(document['params'])
    end=min(count,args.start+args.count) if args.count else count
    if not 0<=args.start<end or not 0<=args.overlap<args.chunk:
        ap.error('Invalid source range or window overlap.')
    centers=np.asarray(document['centers'] if 'centers' in document else [document['center']]*count)
    matrices=np.asarray([camera_matrix(p,[width/2,height/2]) for p in document['params']])
    args.output.mkdir(parents=True,exist_ok=False)
    cv2.setNumThreads(3)
    tracks=track_sam31(args,width,height,end)
    process(args,tracks,matrices,centers,(width,height),document['fps'],end)


if __name__=='__main__':
    main()
