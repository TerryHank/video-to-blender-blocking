import argparse
import json

import cv2
import numpy as np
from camera import HALF, SIDE, camera_matrix
from tracks import collect, floor_at, rays

def color_candidates(image):
    hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    h,s,v=cv2.split(hsv)
    mask=(((h<=12)|(h>=174))&(s>=81)&(s<=210)&(v>=69)&(v<=169)).astype('uint8')
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    _,_,stats,centers=cv2.connectedComponentsWithStats(mask,connectivity=8)
    for (x,y,w,h,area),center in zip(stats[1:],centers[1:]):
        if 8<=w<=40 and 7<=h<=40 and .55 < w/h < 1.85 and .59 < area/(w*h) < .94:
            a,b=center
            rim=(a-x)/w,(b-y)/h
            if .32<rim[0]<.68 and .32<rim[1]<.68:
                yield np.array([a,b]), float((w+h)*.5), float(area/(w*h))

def candidates(video,poses,detector,mats,inv,c,w,h,seeds):
    cap=cv2.VideoCapture(video)
    cv2.setNumThreads(3)
    all_items=[]
    for f, (boxes,conf) in enumerate(detector):
        ok,image=cap.read()
        if not ok:
            raise RuntimeError('Original frame missing')
        persons=collect(*poses[f],c,mats[f],inv[f],w,h)
        wrists=[(point[:2],pos) for _,pos,pose,*_ in persons for point in pose[[9,10]] if point[2]>.46]
        src=[]
        for uv,dia,roundness in color_candidates(image):
            raw=0
            for box,score in zip(boxes,conf):
                if np.linalg.norm((box[:2]+box[2:])/2-uv) < max(11,dia*.7):
                    raw=max(raw,float(score))
            src.append((uv,dia,.27+raw*.64+(.1 if .66<roundness<.86 else 0)))
        for box,score in zip(boxes,conf):
            if score>.44:
                uv=(box[:2]+box[2:])/2
                x,y=np.rint(uv).astype(int)
                # Reject common false detections on shoes and sponsor lettering.
                p=image[max(0,y-4):y+5,max(0,x-4):x+5]
                if p.size:
                    b,g,r=np.median(p.reshape(-1,3),axis=0)
                    if 14<r-g<110 and r-b>22:
                        src.append((uv,float(np.mean(box[2:]-box[:2])),float(score)*.88))
        pool=[]
        for uv,dia,qual in src:
            x,y=uv
            if y<70 or (x>.727*w and y>.79*h):
                continue
            floor=floor_at([uv],c,inv[f],1.20)[0]
            if abs(floor[0]) > HALF+2.2 or abs(floor[1]) > SIDE+2.0:
                continue
            near=np.array([np.linalg.norm(point-uv) for point,_ in wrists])
            score=qual
            pos=None
            if len(near):
                k=near.argmin()
                score+=.40*np.exp(-near[k]/38)
                if near[k]<40:
                    pos=wrists[k][1]
            target=float((floor-c)@mats[f,2])
            focal=float(np.linalg.norm(mats[f,0]-w/2*mats[f,2]))
            expected=.242*focal/target
            score-=.16*abs(np.log(dia/expected))
            if score>.30:
                pool.append((float(score),uv,floor,dia,pos))
        pool=sorted(pool,key=lambda a:a[0],reverse=True)[:14]
        if f in seeds:
            uv=np.asarray(seeds[f],dtype=float)
            floor=floor_at([uv],c,inv[f],1.20)[0]
            near=np.array([np.linalg.norm(point-uv) for point,_ in wrists])
            pos=wrists[near.argmin()][1] if len(near) and near.min()<42 else None
            pool=[(4.,uv,floor,17.,pos)]
        all_items.append(pool)
    return all_items

def track(items,mats,inv,c):
    # Dynamic programming on a physically stabilized court plane, with gaps.
    n=len(items)
    costs=[]
    links=[]
    for i,pool in enumerate(items):
        cc=[]
        rr=[]
        for score,uv,world,dia,pos in pool:
            best=score-.72
            back=None
            for k in range(max(0,i-14),i):
                if not items[k]:
                    continue
                dt=i-k
                delta=np.linalg.norm(np.array([a[2][:2] for a in items[k]])-world[:2],axis=1)
                cost=np.asarray(costs[k])+score-.40-.047*(dt-1)-.67*(delta/(.6+.36*dt))**2
                b=int(np.argmax(cost))
                if cost[b]>best:
                    best=float(cost[b])
                    back=(k,b)
            cc.append(best)
            rr.append(back)
        costs.append(cc)
        links.append(rr)
    path={}
    claimed=set()
    ordered=sorted(((value,i,j) for i,l in enumerate(costs) for j,value in enumerate(l)),
                   key=lambda t:t[0],reverse=True)
    for value,f,j in ordered:
        if value<.24 or f in claimed:
            continue
        span=[]
        step=(f,j)
        while step is not None and step[0] not in claimed:
            i,k=step
            span.append((i,k))
            step=links[i][k]
        if not span or (len(span)<4 and max(items[i][k][0] for i,k in span)<.82):
            continue
        entire=range(span[-1][0],span[0][0]+1)
        if any(i in claimed for i in entire):
            continue
        claimed.update(entire)
        for i,k in span:
            path[i]=items[i][k]
    # Lift each observation at the local possessor depth, with the visible ball size as a loose cue.
    xyz={}
    directions={}
    dvalues={}
    for f,(score,uv,world,dia,pos) in sorted(path.items()):
        matrix=mats[f]
        vec=rays(uv[None],inv[f])[0]
        d=float((world-c)@matrix[2])
        if pos is not None:
            player=float((np.r_[pos,0]-c)@matrix[2])
            d=.27*d+.73*player
        directions[f]=vec
        dvalues[f]=d
    for f,d in dvalues.items():
        nn=[dvalues[k] for k in range(f-2,f+3) if k in dvalues]
        p=c+directions[f]*(.7*d+.3*np.median(nn))
        p[2]=max(.123,p[2])
        xyz[f]=p
    full=dict(xyz)
    order=sorted(xyz)
    for a,b in zip(order[:-1],order[1:]):
        if 1<b-a<=10 and np.linalg.norm(xyz[b]-xyz[a]) < .55*(b-a)+.45:
            for f in range(a+1,b):
                full[f]=xyz[a]+(xyz[b]-xyz[a])*(f-a)/(b-a)
    return [[f,*p.tolist(),int(f in xyz)] for f,p in sorted(full.items())], len(xyz)

def main():
    cli=argparse.ArgumentParser()
    for name in ('video','camera','pose','ball','tracks'):
        cli.add_argument(name)
    cli.add_argument('--seeds', help='JSON object mapping zero-based frames to [x, y] ball centers')
    a=cli.parse_args()
    cam=json.load(open(a.camera,encoding='utf-8'))
    tr=json.load(open(a.tracks,encoding='utf-8'))
    w,h=cam['size']
    c=np.array(cam['center'])
    mats=np.array([camera_matrix(p,[w/2,h/2]) for p in cam['params']])
    inv=np.linalg.inv(mats)
    seeds={}
    if a.seeds:
        with open(a.seeds,encoding='utf-8') as f:
            seeds={int(frame):uv for frame,uv in json.load(f).items()}
    items=candidates(a.video,np.load(a.pose,allow_pickle=True),np.load(a.ball,allow_pickle=True),
                     mats,inv,c,w,h,seeds)
    rec,n=track(items,mats,inv,c)
    tr['ball']=rec
    tr['report'].update(ball_observed=n,ball_visible=len(rec),ball_manual_seeds=len(seeds))
    print(tr['report'],flush=True)
    with open(a.tracks+'.refined.json','w',encoding='utf-8') as out:
        json.dump(tr,out,separators=(',',':'))

if __name__=='__main__':
    main()
