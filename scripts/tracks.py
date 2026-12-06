import argparse
import json
from collections import Counter

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import linear_sum_assignment

from camera import HALF, SIDE, camera_matrix, project
from player_position import match_people, observed_contact, smooth_movement

def rays(uv, inv):
    return np.c_[uv, np.ones(len(uv))] @ inv.T

def floor_at(uv, c, inv, z=0.):
    vec = rays(np.asarray(uv).reshape(-1,2), inv)
    return c + vec * ((z-c[2])/np.minimum(vec[:,2], -.05))[:,None]

def collect(boxes, scores, poses, colors, c, m, inv, width, height):
    found = []
    for box, score, pose, color in zip(boxes, scores, poses, colors):
        x1,y1,x2,y2 = box
        if y2-y1 < 53 or score < .29 or y2 < 135 or (x1 > .733*width and y1 > .80*height):
            continue
        feet = pose[[15,16]]
        good = feet[:,2] > .46
        if not good.any() and score < .61:
            continue
        px = feet[good,:2].mean(axis=0) if good.any() else [(x1+x2)/2,y2-6]
        foot = floor_at([px],c,inv,.10)[0]
        if abs(foot[0]) > HALF+2.4 or not -SIDE-1.2 < foot[1] < SIDE+.39:
            continue
        uv = project(m, (foot-c)[None,:] + [0,0,1.87])[0]
        apparent = max(12,px[1]-uv[1])
        ratio = (y2-y1)/apparent
        if ratio < .54 or ratio > 1.60:
            continue
        merit = score + .11 * np.mean(pose[5:,2]) - .20*abs(np.log(ratio))
        found.append((merit, foot[:2], pose, color, box))
    return sorted(found,key=lambda v:v[0],reverse=True)[:13]

def assign(detections):
    tracks = []
    for f, found in enumerate(detections):
        active = [i for i,t in enumerate(tracks) if f-max(t) <= 24]
        costs = np.full((len(active),len(found)), 15.)
        for row,i in enumerate(active):
            t = tracks[i]
            times = list(t)[-7:]
            last = times[-1]
            gap = f-last
            prev = t[last]
            velocity = np.zeros(2)
            if len(times)>2:
                dt = last-times[0]
                velocity = np.clip((prev[1]-t[times[0]][1])/dt,-.28,.28)
            expected = prev[1] + velocity*min(gap,9)
            jersey = np.median([t[k][3] for k in times],axis=0)
            for col, obs in enumerate(found):
                dist = np.linalg.norm(expected-obs[1])
                color = np.linalg.norm(jersey-obs[3]) / 170
                if dist < .65 + .17*gap:
                    costs[row,col] = dist + .48*color + gap*.024
        rows, cols = linear_sum_assignment(costs)
        used = set()
        for row,col in zip(rows,cols):
            if costs[row,col] < 2.65:
                tracks[active[row]][f] = found[col]
                used.add(col)
        for i, item in enumerate(found):
            if i not in used:
                tracks.append({f:item})
    # Connect track ends across short occlusions using position and jersey evidence.
    while True:
        pairs = []
        for i,a in enumerate(tracks):
            if len(a)<5:
                continue
            ae = max(a)
            at = list(a)[-8:]
            for j,b in enumerate(tracks):
                if len(b)<5:
                    continue
                bs = min(b)
                gap = bs-ae
                if not 1 <= gap <= 42:
                    continue
                bt = list(b)[:8]
                dst = np.linalg.norm(a[ae][1]-b[bs][1])
                clr = np.linalg.norm(np.median([a[k][3] for k in at],axis=0)-np.median([b[k][3] for k in bt],axis=0))
                if dst < .55 + .095*gap and clr < 83:
                    score = dst/(.55+.095*gap) + clr/150 + gap/110
                    pairs.append((score,i,j))
        if not pairs:
            break
        _,i,j=min(pairs)
        tracks[i].update(tracks[j])
        tracks[i]=dict(sorted(tracks[i].items()))
        tracks.pop(j)
    return [t for t in tracks if len(t) >= 12]

def pose_block(track, cameras, inverses, c, position_rows=None, counts=None, height=None):
    observed=np.array(list(track))
    raw=np.array([track[f][2] for f in observed],dtype=float)
    boxes=np.array([track[f][4] for f in observed])
    frames=np.arange(observed[0],observed[-1]+1)
    visits = np.searchsorted(observed, frames,side='right')
    valid = ((visits==len(observed)) | (frames==observed[np.maximum(visits-1,0)]) |
             (observed[np.minimum(visits,len(observed)-1)]-observed[np.maximum(visits-1,0)]<=15))
    joints=np.zeros((len(frames),17,2))
    box_seq=np.stack([np.interp(frames,observed,boxes[:,i]) for i in range(4)],axis=1)
    for j in range(17):
        good=raw[:,j,2]>.46
        if good.sum() >= 3:
            uv=(raw[:,j,:2]-boxes[:,:2])/(boxes[:,2:]-boxes[:,:2]).clip(1)
            local=np.array([np.interp(frames,observed[good],uv[good,i]) for i in range(2)]).T
        else:
            local=np.tile([.44 if j % 2 else .56, (.17 if j < 5 else .32 if j < 7 else .53 if j < 9
                          else .68 if j < 11 else .56 if j < 13 else .76 if j < 15 else .94)],(len(frames),1))
        joints[:,j]=gaussian_filter1d(box_seq[:,:2] + local*(box_seq[:,2:]-box_seq[:,:2]),.85,axis=0)
    world=np.zeros((len(frames),17,3))
    ground=np.zeros((len(frames),3))
    for k,f in enumerate(frames):
        feet=joints[k,15:17]
        low=feet[np.argmax(feet[:,1])]
        foot=floor_at([low],c,inverses[f],.115)[0]
        ground[k]=foot
    if position_rows is not None:
        corrections = []
        for f in observed:
            _,_,pose,_,box = track[f]
            feet=pose[[15,16]]
            good=feet[:,2]>.46
            if good.any():
                pixel = feet[good,:2].mean(axis=0)
            else:
                pixel = np.array([(box[0]+box[2])*.5,box[3]-6])
            base = floor_at([pixel],c,inverses[f],.115)[0]
            contact,method=observed_contact(position_rows[f].get(tuple(box)),box,good.any(),pixel,height)
            delta=np.zeros(2)
            if contact is not None:
                measured=floor_at([contact],c,inverses[f],.115)[0]
                error=np.linalg.norm(measured-base)
                if error<=.62:
                    delta=measured[:2]-base[:2]
                else:
                    method='pose'
            corrections.append(delta)
            counts[method]+=1
        corrections=np.array(corrections)
        track_delta=np.array([np.interp(frames,observed,corrections[:,k]) for k in (0,1)]).T
        ground[:,:2]+=gaussian_filter1d(track_delta,1.7,axis=0)
    ground=gaussian_filter1d(ground,1.1,axis=0)
    # A short-timescale support-depth estimate controls the scale. The lifted body
    # stays on the observed joint rays; its unseen limb depth remains approximate.
    for k,f in enumerate(frames):
        m=cameras[f]
        inv=inverses[f]
        vec=rays(joints[k],inv)
        d=float((ground[k]-c) @ m[2])
        dz = np.zeros(17)
        for j in (15,16):
            ground_depth=(.115-c[2])/min(vec[j,2],-.05)
            dz[j]=np.clip(ground_depth-d,-.42,.38)*.72
        dz[[13,14]]=dz[[15,16]]*.45
        xyz=c+vec*(d+dz[:,None])
        xyz[[15,16],2]=np.maximum(xyz[[15,16],2],.07)
        world[k]=xyz
    if position_rows is not None:
        smooth_movement(world,valid)
    return frames, valid, world

def find_ball(data, matrices, inverses, c, detected, width, height):
    centers=np.full((len(data),2),np.nan)
    diameters=np.full(len(data),np.nan)
    levels=np.zeros(len(data))
    prev=None
    for f,(boxes,conf) in enumerate(data):
        items=[]
        for box,score in zip(boxes,conf):
            x,y=(box[:2]+box[2:])/2
            dia=float(np.mean(box[2:]-box[:2]))
            if y < 66 or (x>.733*width and y>.793*height) or not 7 < dia < 44:
                continue
            floor=floor_at([[x,y]],c,inverses[f],1.25)[0]
            if abs(floor[0]) > HALF+3.5 or abs(floor[1])>SIDE+4.1:
                continue
            near=100.
            for _,_,pose,_,_ in detected[f]:
                wrist=pose[[9,10],:]
                for point in wrist[wrist[:,2]>.38,:2]:
                    near=min(near,float(np.linalg.norm(point-[x,y])))
            continuity=0 if prev is None or f-prev[0]>9 else np.linalg.norm(floor[:2]-prev[1][:2])
            merit=score+max(0.,.18-near/180)-min(.42,.08*continuity)
            if (score>.23 and near<75) or score>.51 or (score>.19 and continuity<.40 and prev is not None and f-prev[0]<=3):
                items.append((merit,float(score),x,y,dia,floor))
        if items:
            _,score,x,y,dia,floor=max(items,key=lambda a:a[0])
            levels[f]=score
            centers[f]=[x,y]
            diameters[f]=dia
            prev=(f,floor)
    indices=np.flatnonzero(np.isfinite(centers[:,0]))
    rec=[]
    if not len(indices):
        return rec,0
    # Reject one-frame detections without local support. Bridge only short gaps.
    valid=[]
    for i in indices:
        neighbors=indices[(np.abs(indices-i)<=4) & (indices!=i)]
        if len(neighbors) or levels[i]>.68:
            valid.append(i)
    xyz={}
    for f in valid:
        m=matrices[f]
        vec=rays(centers[f:f+1],inverses[f])[0]
        flat=floor_at(centers[f:f+1],c,inverses[f],1.15)[0]
        d=float((flat-c) @ m[2])
        focal=float(np.linalg.norm(m[0]-width/2*m[2]))
        diameter_depth=.242*focal/diameters[f]
        dst=.80*d+.20*np.clip(diameter_depth,d-2.5,d+2.5)
        nearest=(62.,None)
        for _,p,pose,_,_ in detected[f]:
            for wrist in pose[[9,10]]:
                error=np.linalg.norm(wrist[:2]-centers[f])
                if wrist[2]>.44 and error < nearest[0]:
                    nearest=(error,float((np.r_[p,0]-c) @ m[2]))
        if nearest[1] is not None and nearest[0]<38:
            dst=.46*dst+.54*nearest[1]
        xyz[f]=c+vec*dst
        xyz[f][2]=max(.122, xyz[f][2])
    for a,b in zip(valid[:-1],valid[1:]):
        if 1<b-a<=11 and np.linalg.norm(xyz[b]-xyz[a]) < .65*(b-a)+.55:
            for f in range(a+1,b):
                xyz[f]=xyz[a] + (xyz[b]-xyz[a])*(f-a)/(b-a)
    for f, p in sorted(xyz.items()):
        rec.append([int(f),*p.tolist(),int(f in valid)])
    return rec,len(valid)

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('camera')
    cli.add_argument('poses')
    cli.add_argument('balls')
    cli.add_argument('output')
    cli.add_argument('--people',help='YOLO Seg or Detect observations from the current video')
    args=cli.parse_args()
    with open(args.camera,encoding='utf-8') as f:
        cam=json.load(f)
    poses=np.load(args.poses,allow_pickle=True)
    balls=np.load(args.balls,allow_pickle=True)
    w,h=cam['size']
    c=np.array(cam['center'])
    mats=np.array([camera_matrix(p,[w/2,h/2]) for p in cam['params']])
    inv=np.linalg.inv(mats)
    found=[collect(*a,c,m,i,w,h) for a,m,i in zip(poses,mats,inv)]
    tracks=assign(found)
    data=None
    position_rows=None
    counts=Counter()
    if args.people:
        with open(args.people,encoding='utf-8') as f:
            data=json.load(f)
        if len(data['frames'])!=len(poses):
            raise ValueError('Position observations do not cover the same frames as pose detections')
        position_rows=[]
        for frame,extra in zip(poses,data['frames']):
            boxes=frame[0]
            matches=match_people(boxes,extra)
            position_rows.append({tuple(boxes[i]):value for i,value in matches.items()})
    figures=[]
    live_counts=Counter()
    for i,t in enumerate(tracks,1):
        fr,valid,xyz=pose_block(t,mats,inv,c,position_rows,counts,h)
        visible=fr[valid]
        live_counts.update(visible.tolist())
        jersey=float(np.median([np.mean(o[3]) for o in t.values()]))
        figures.append(dict(id=i,source_frames=len(t),jersey=jersey,frames=visible.tolist(),
                            observed=[int(f in t) for f in visible],joints=np.round(xyz[valid],4).tolist()))
    ball,observed=find_ball(balls,mats,inv,c,found,w,h)
    stats=dict(source_frames=len(poses), figure_tracks=len(tracks), median_people=float(np.median([live_counts[f] for f in range(len(poses))])),
               empty_frames=sum(live_counts[f]==0 for f in range(len(poses))), ball_observed=observed,
               ball_visible=len(ball), raw_ball_frames=sum(len(row[0])>0 for row in balls))
    if data:
        stats['position_model'] = data['weights']
        stats['position_observations'] = dict(counts)
    with open(args.output,'w',encoding='utf-8') as f:
        json.dump(dict(figures=figures,ball=ball,report=stats),f,separators=(',',':'))
    print(stats,flush=True)

if __name__ == '__main__':
    main()
