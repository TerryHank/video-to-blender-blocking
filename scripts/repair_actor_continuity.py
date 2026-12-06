
"""Repair actor visibility cuts using the original image and reconstructed observations."""
import argparse
from collections import Counter
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from camera import camera_matrix, project


def details(archive, video, tracks):
    """Read torso color only in the corresponding SAM foreground."""
    samples, duplicates = {}, {}
    with ZipFile(archive) as masks:
        manifest = json.loads(masks.read('manifest.json'))
        cap = cv2.VideoCapture(str(video))
        for frame in range(len(manifest)):
            ok, image = cap.read()
            if not ok:
                raise ValueError(f'Cannot decode original frame {frame}')
            foreground = []
            for entry in manifest[str(frame)]:
                actor = entry['id']
                if actor not in tracks or frame not in tracks[actor]:
                    continue
                x,y = entry['origin']
                w,h = entry['size']
                seg = cv2.imdecode(np.frombuffer(masks.read(entry['file']),np.uint8),cv2.IMREAD_GRAYSCALE)
                foreground.append((actor,x,y,w,h,seg,cv2.countNonZero(seg)))
                # Focus on jersey, avoiding the head, arms and the court behind the mask.
                l,r,t,b = int(w*.23), max(int(w*.77),1), int(h*.28), max(int(h*.58),1)
                chip = image[y+t:y+b,x+l:x+r]
                region = seg[t:b,l:r]>0
                if len(chip) and region.sum()>=20:
                    lab = cv2.cvtColor(chip,cv2.COLOR_BGR2LAB)[region]
                    color = np.quantile(lab,[.24,.48,.72],axis=0)
                    samples[actor,frame] = color
            for i,(aid,x,y,w,h,a,area) in enumerate(foreground):
                for bid,u,v,s,t,b,barea in foreground[i+1:]:
                    x0,y0,x1,y1=max(x,u),max(y,v),min(x+w,u+s),min(y+h,v+t)
                    if x1<=x0 or y1<=y0 or (x1-x0)*(y1-y0)<.52*max(area,barea):
                        continue
                    overlap=np.count_nonzero(a[y0-y:y1-y,x0-x:x1-x] & b[y0-v:y1-v,x0-u:x1-u])
                    if overlap>.52*(area+barea-overlap):
                        duplicates.setdefault(frame,[]).append((aid,bid))
        cap.release()
    return samples,duplicates


def shoulder_center(pose):
    return pose[..., [5, 6, 11, 12], :].mean(axis=-2)




def endpoint(history, is_tail):
    close=history[-8:] if is_tail else history[:8]
    ticks=np.asarray([row[0] for row in close])
    xy=np.asarray([row[2][[11,12],:2].mean(axis=0) for row in close])
    vel=np.zeros(2)
    if ticks[-1]-ticks[0]>=3:
        vel=np.median(np.diff(xy,axis=0)/np.diff(ticks)[:,None],axis=0)
        vel*=min(1.,.22/max(1e-5,np.linalg.norm(vel)))
    colors=[row[3] for row in close if row[3] is not None]
    return xy[-1 if is_tail else 0],vel,np.median(colors,axis=0) if colors else None


def consolidate(figures,appearance,duplicates,fps):
    histories={}
    for row in figures:
        oid=row['id']
        histories[oid]={f:(f,oid,np.asarray(pose,dtype=float),appearance.get((oid,f)))
                        for f,pose,obs in zip(row['frames'],row['joints'],row['observed']) if obs}
    pair_support=Counter(pair for pairs in duplicates.values() for pair in map(lambda p:tuple(sorted(p)),pairs))
    suppressed=0
    for (a,b),support in pair_support.most_common():
        if a not in histories or b not in histories:
            continue
        ra,rb=histories[a],histories[b]
        shared=set(ra)&set(rb)
        if support<6 or support<.76*len(shared) or support<.44*min(len(ra),len(rb)):
            continue
        if len(rb)>len(ra):
            a,b=b,a
            ra,rb=rb,ra
        histories[a]={**rb,**ra}
        suppressed+=len(shared)
        del histories[b]

    histories=[list(sorted(records.values(),key=lambda row:row[0])) for records in histories.values() if records]
    right=[endpoint(h,True) for h in histories]
    left=[endpoint(h,False) for h in histories]
    costs=np.full((len(histories),len(histories)),2.)
    for i,a in enumerate(histories):
        p,vel,color=right[i]
        for j,b in enumerate(histories):
            gap=b[0][0]-a[-1][0]
            if not 1<=gap<=round(.90*fps):
                continue
            q,vel2,color2=left[j]
            dist=np.linalg.norm(q-p)
            forward=np.linalg.norm(q-p-vel*min(gap,10))
            backward=np.linalg.norm(q-p-vel2*min(gap,10))
            error=.58*dist+.42*min(forward,backward)
            if error>.54+.119*gap or dist>.84+.26*gap or color is None or color2 is None:
                continue
            color_delta=float(np.mean(np.linalg.norm((color-color2)*[1.,1.3,1.3],axis=1)))
            if color_delta>32:
                continue
            costs[i,j]=error/(.63+.12*gap)+color_delta/60+.007*gap

    rows,cols=linear_sum_assignment(costs)
    links={}
    for i,j in zip(rows,cols):
        place=costs[i,j]
        if place<=1.08 and min(np.delete(costs[i],j).min(initial=2.),
                               np.delete(costs[:,j],i).min(initial=2.))>place+.10:
            links[i]=j
    targets=set(links.values())
    combined=[]
    for i,h in enumerate(histories):
        if i in targets:
            continue
        merged=list(h)
        while i in links:
            i=links[i]
            merged.extend(histories[i])
        combined.append(merged)
    return combined,suppressed


def fills(f, pose, fps, limit, whole):
    frames = [int(f[0])]
    values = [pose[0]]
    observed = [1]
    added = []
    for i,(left,right) in enumerate(zip(f,f[1:])):
        gap = int(right-left)
        # Bridging is limited to short occlusion holes with compatible 3D endpoints.
        jump = np.linalg.norm(shoulder_center(pose[i+1])-shoulder_center(pose[i]))
        if 1<gap<=limit and jump<.60 + gap*(7.4/fps):
            for x in range(int(left)+1,int(right)):
                fraction=(x-left)/gap
                frames.append(x)
                observed.append(0)
                values.append(pose[i]*(1-fraction)+pose[i+1]*fraction)
                added.append((whole,x))
        frames.append(int(right))
        observed.append(1)
        values.append(pose[i+1])
    return frames,np.round(values,4).tolist(),observed,added


def visibility_counts(rows, matrices, camera, shape):
    w,h=shape
    cuts=[]
    counts=Counter()
    for row in rows:
        f=row['frames']
        positions=shoulder_center(np.asarray(row['joints'],dtype=float))
        times=set(f)
        counts.update(f)
        for i,frame in enumerate(f):
            for sign in (-1,1):
                if frame+sign in times or not 0<=frame+sign<len(matrices):
                    continue
                # Check both sides of the transition in the same projection.
                uv=project(matrices[frame+sign],(positions[i]-camera)[None,:])[0]
                if .045*w<uv[0]<.955*w and .085*h<uv[1]<.89*h:
                    cuts.append({'frame':frame if sign<0 else frame+1,'id':row['id'],
                                 'kind':'show' if sign<0 else 'hide',
                                 'xy':np.rint(uv).astype(int).tolist()})
    return dict(interior_cuts=len(cuts),median_visible=float(np.median([counts[i] for i in range(len(matrices))])),
                empty_frames=sum(not counts[i] for i in range(len(matrices))),cuts=sorted(cuts,key=lambda x:x['frame']))


def repair(video, camera_path, mask_archive, tracks_path, output, report_path):
    camera_info=json.loads(camera_path.read_text(encoding='utf8'))
    document=json.loads(tracks_path.read_text(encoding='utf8'))
    camera=np.asarray(camera_info['center'])
    shape=camera_info['size']
    fps=float(camera_info['fps'])
    matrices=np.asarray([camera_matrix(p,[shape[0]/2,shape[1]/2]) for p in camera_info['params']])
    figures=document['figures']
    input_frames={row['id']:{f for f,observed in zip(row['frames'],row['observed']) if observed}
                  for row in figures}
    appearance,duplicates=details(mask_archive,video,input_frames)
    histories,rejected=consolidate(figures,appearance,duplicates,fps)
    color={row['id']:row['jersey'] for row in figures}
    old_frames={row['id']:set(row['frames']) for row in figures}
    repaired,repairs,all_fills=[],[],[]
    ephemeral=0
    for history in histories:
        if len(history)<7:
            ephemeral+=len(history)
            continue
        frames=np.array([o[0] for o in history])
        poses=np.array([o[2] for o in history])
        new_id=len(repaired)+1
        present,pose,observed,extra=fills(frames,poses,fps,round(1.20*fps),new_id)
        colors=[color[o[1]] for o in history]
        prior=set().union(*(old_frames[oid] for oid in set(o[1] for o in history)))
        all_fills.extend((oid,f) for oid,f in extra if f not in prior)
        repaired.append(dict(id=new_id,source_frames=len(frames),jersey=float(np.median(colors)),
                             frames=present,joints=pose,observed=observed))
        for a,b in zip(history,history[1:]):
            if a[1]!=b[1] or b[0]>a[0]+1:
                repairs.append(dict(before_id=a[1],after_id=b[1],new_id=new_id,
                                    start_frame=a[0],end_frame=b[0]))

    before=visibility_counts(figures,matrices,camera,shape)
    after=visibility_counts(repaired,matrices,camera,shape)
    stats=dict(frames=len(matrices),fps=fps,before=before,after=after,
               input_tracks=len(figures),output_tracks=len(repaired),linked=repairs,
               new_filled_frames=all_fills,duplicate_observations=rejected,short_unconfirmed_observations=ephemeral)
    document['figures']=repaired
    document['report']['continuity']=dict(
        before_cuts=before['interior_cuts'],after_cuts=after['interior_cuts'],
        new_filled_frames=len(all_fills),linked_fragments=sum(x["before_id"]!=x["after_id"] for x in repairs),duplicate_observations=rejected,short_unconfirmed_observations=ephemeral)
    output.write_text(json.dumps(document,separators=(',',':')),encoding='utf8')
    report_path.write_text(json.dumps(stats,separators=(',',':')),encoding='utf8')
    print(document['report']['continuity'],flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for field in ('video','camera','masks','tracks','output','report'):
        parser.add_argument(field,type=Path)
    args=parser.parse_args()
    repair(args.video,args.camera,args.masks,args.tracks,args.output,args.report)
