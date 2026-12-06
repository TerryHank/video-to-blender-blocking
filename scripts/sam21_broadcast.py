
"""Build basketball observations with SAM 2.1 image/video and independent ViTPose."""
import argparse
from collections import Counter
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import torch
from transformers import (
    Sam2Model, Sam2Processor, Sam2VideoModel, Sam2VideoProcessor,
    VitPoseForPoseEstimation, VitPoseImageProcessor,
)

from camera import HALF, SIDE, camera_matrix, project
from observe_player_positions import silhouette_foot
from tracks import floor_at, pose_block, rays


BALL_ID = 1
WINDOW = 48


def rectangle(mask):
    x, y, w, h = cv2.boundingRect(mask)
    return np.array([x, y, x+w, y+h], dtype=float)


def iou(a, b):
    intersect = np.maximum(0, np.minimum(a[2:], b[2:])-np.maximum(a[:2], b[:2])).prod()
    return intersect / max(1, (a[2:]-a[:2]).prod()+(b[2:]-b[:2]).prod()-intersect)


def foot_world(box, center, inverse, height=.12):
    return floor_at([[(box[0]+box[2])*.5, box[3]-4]], center, inverse, height)[0]


def player_shape(box, center, camera, inverse, shape):
    w, h = box[2:]-box[:2]
    if not 48 <= h <= 290 or not .13 <= w/h <= 1.25 or box[3] >= shape[0]-2:
        return False
    foot = foot_world(box, center, inverse)
    if abs(foot[0]) > HALF+2.0 or not -SIDE-1.2 < foot[1] < SIDE+.37:
        return False
    top = project(camera, (foot-center)[None,:]+[0,0,1.85])[0]
    return .56 < h / max(12,box[3]-top[1]) < 1.53


class Models:
    def __init__(self, sam_path, pose_path):
        self.image = Sam2Model.from_pretrained(sam_path, local_files_only=True).cuda().eval()
        self.ip = Sam2Processor.from_pretrained(sam_path, local_files_only=True)
        self.video = Sam2VideoModel.from_pretrained(sam_path, local_files_only=True).cuda().eval()
        self.vp = Sam2VideoProcessor.from_pretrained(sam_path, local_files_only=True)
        self.pose = VitPoseForPoseEstimation.from_pretrained(pose_path, local_files_only=True).cuda().eval()
        self.pp = VitPoseImageProcessor.from_pretrained(pose_path, local_files_only=True)

    def sam_points(self, image, points):
        if not len(points):
            return
        prepared = self.ip(images=image, return_tensors='pt').to('cuda')
        embedding = self.image.get_image_embeddings(prepared['pixel_values'])
        for offset in range(0,len(points),100):
            part = points[offset:offset+100]
            inputs = self.ip(
                original_sizes=prepared['original_sizes'].cpu().tolist(),
                input_points=[[[p] for p in part]],
                input_labels=[[[1] for _ in part]],return_tensors='pt',
            ).to('cuda')
            result = self.image(image_embeddings=embedding,input_points=inputs.input_points,
                                input_labels=inputs.input_labels,multimask_output=True)
            masks = result.pred_masks[0].float().cpu().numpy()
            scores = result.iou_scores[0].float().cpu().numpy()
            for group, values, point in zip(masks,scores,part):
                for mask,score in zip(group,values):
                    if score >= .55:
                        yield np.ascontiguousarray(mask>0,dtype=np.uint8),float(score),point

    def joints(self, rgb, boxes):
        xywh = np.asarray(boxes,dtype=np.float32).reshape(-1,4).copy()
        if not len(xywh):
            return []
        xywh[:,2:] -= xywh[:,:2]
        params = self.pp(rgb,boxes=[xywh],return_tensors='pt').to('cuda')
        # ViTPose++ uses expert 0 for the COCO 17-keypoint head.
        ids = torch.zeros(len(xywh),device='cuda',dtype=torch.long)
        result = self.pose(**params,dataset_index=ids)
        result.heatmaps = result.heatmaps.float()
        people = self.pp.post_process_pose_estimation(result,boxes=[xywh],threshold=None)[0]
        return [
            np.c_[row['keypoints'].float().cpu().numpy(), row['scores'].float().cpu().numpy()]
            for row in people
        ]

    def seed(self, session, f, pending):
        if not pending:
            return
        self.vp.add_inputs_to_inference_session(
            inference_session=session, frame_idx=f, obj_ids=list(pending),
            input_masks=[mask.astype(bool) for mask in pending.values()],
        )

    def track_frame(self, session, rgb, f):
        if not session.obj_ids:
            return {}
        values = self.vp(images=rgb,return_tensors='pt')['pixel_values'][0].cuda()
        output = self.video(inference_session=session,frame=values,frame_idx=f)
        low = output.pred_masks.float().cpu().numpy()
        low = low.reshape(len(session.obj_ids),*low.shape[-2:])
        return {
            int(oid): cv2.resize(mask,(rgb.shape[1],rgb.shape[0]),interpolation=cv2.INTER_LINEAR) > 0
            for oid,mask in zip(session.obj_ids,low)
        }


def person_seeds(rgb, models, center, camera, inverse):
    h,w = rgb.shape[:2]
    x,y = np.meshgrid(np.arange(12,w,27),np.arange(h*.25,h*.80,23))
    points = np.c_[x.ravel(),y.ravel()].tolist()
    picks = []
    for low,score,point in models.sam_points(rgb,points):
        box = rectangle(low)*np.array([w/low.shape[1],h/low.shape[0]]*2)
        if (not player_shape(box,center,camera,inverse,(h,w))
                or not box[1]+4 <= point[1] <= box[3]-6):
            continue
        area = cv2.countNonZero(low)/(max(1,(rectangle(low)[2:]-rectangle(low)[:2]).prod()))
        if area < .24:
            continue
        picks.append((score+.06*area,box,low))
    unique = []
    for score,box,low in sorted(picks,key=lambda p:p[0],reverse=True):
        if any(iou(box,old[1])>.48 for old in unique):
            continue
        unique.append((score,box,low))
        if len(unique) == 25:
            break
    joints = models.joints(rgb,[q[1] for q in unique])
    accepted = []
    for (score,box,low),pose in zip(unique,joints):
        body = pose[5:]
        mean = float(body[:,2].mean())
        if mean < .24 or (body[:,2]>.34).sum()<5 or max(pose[15:,2])<.23:
            continue
        mask = cv2.resize(low,(w,h),interpolation=cv2.INTER_NEAREST)
        accepted.append((box,mask,mean))
    return sorted(accepted,key=lambda a:a[2],reverse=True)[:15]


def ball_points(bgr, center, matrix, inv, wrists, motion):
    h,w = bgr.shape[:2]
    hue,sat,val = cv2.split(cv2.cvtColor(bgr,cv2.COLOR_BGR2HSV))
    warm = (((hue<=15)|(hue>=171))&(sat>=79)&(sat<=235)&(val>=62)&(val<=207)).astype('uint8')
    _,_,stats,centers = cv2.connectedComponentsWithStats(warm)
    picks = []
    for (x,y,bw,bh,area),uv in zip(stats[1:],centers[1:]):
        if not 4<=bw<=36 or not 4<=bh<=36 or y<67 or (x>.725*w and y>.78*h):
            continue
        fill=area/(bw*bh)
        if not .55 <= fill <= .99 or not .54 < bw/bh < 1.85:
            continue
        world=floor_at([uv],center,inv,1.2)[0]
        if abs(world[0])>HALF+2.1 or abs(world[1])>SIDE+1.7:
            continue
        depth=float((world-center)@matrix[2])
        focal=float(np.linalg.norm(matrix[0]-w/2*matrix[2]))
        expected=.24*focal/max(1,depth)
        diameter=(bw+bh)/2
        local_motion=motion[y:y+bh,x:x+bw]
        moving=float(np.mean(local_motion>15))
        contrast=float(np.mean(local_motion))
        merit=(.13+.40*moving+.18*min(1.,contrast/34.)-.19*abs(np.log(diameter/expected))
               -.16*abs(fill-.77))
        if len(wrists):
            merit+=.29*np.exp(-np.min(np.linalg.norm(wrists-uv,axis=1))/25)
        if merit>=.22:
            picks.append((float(merit),uv,diameter))
    return sorted(picks,key=lambda x:x[0],reverse=True)


def ball_seed(models, rgb, picks):
    h,w=rgb.shape[:2]
    for merit,uv,dia in picks[:3]:
        x,y = np.rint(uv).astype(int)
        radius=int(max(20,2.0*dia))
        left,right=max(0,x-radius),min(w,x+radius+1)
        top,bottom=max(0,y-radius),min(h,y+radius+1)
        tile=rgb[top:bottom,left:right]
        best=None
        for low,score,_ in models.sam_points(tile,[[int(x-left),int(y-top)]]):
            patch=cv2.resize(low,(right-left,bottom-top),interpolation=cv2.INTER_NEAREST)
            box=rectangle(patch)
            a,b=box[2:]-box[:2]
            if not .54*dia <= (a+b)/2 <= 1.85*dia or not .54 < a/max(1,b) < 1.9:
                continue
            if not patch[y-top,x-left] or area_ratio(patch,box)<.42:
                continue
            if best is None or score>best[0]:
                best=(score,patch)
        if best:
            mask=np.zeros((h,w),np.uint8)
            mask[top:bottom,left:right]=best[1]
            return mask
    return None


def area_ratio(mask,box):
    return float(cv2.countNonZero(mask)/max(1,(box[2:]-box[:2]).prod()))


def ball_observation(mask,picks):
    if mask is None:
        return None
    box=rectangle(mask)
    w,h=box[2:]-box[:2]
    if not 3 <= w <= 48 or not 3 <= h <= 48 or not .54<w/h<1.95:
        return None
    center=(box[:2]+box[2:])/2
    near=[merit for merit,uv,diameter in picks[:10]
          if merit>=.28 and np.linalg.norm(uv-center)<=max(5,.58*max(w,h))]
    if not near:
        return None
    return float(.54+max(near)), center, float((w+h)/2)


def crop_mask(archive,f,oid,mask,box):
    x1,y1,x2,y2=map(int,np.rint(box))
    data=cv2.imencode('.png',mask[y1:y2,x1:x2]*255,[cv2.IMWRITE_PNG_COMPRESSION,2])[1]
    name=f'masks/{f:06d}_{oid:04d}.png'
    archive.writestr(name,data.tobytes())
    return {'id':oid,'file':name,'origin':[x1,y1],'size':[x2-x1,y2-y1]}


def export_tracks(readings,balls,counts,cam,mats,inverses,center,out,start,frames):
    figures=[]
    height=cam['size'][1]
    contacts=[{} for _ in mats]
    for oid, rows in readings.items():
        for f,(score,foot,pose,color,box,contact) in rows.items():
            contacts[f][tuple(box)]=dict(box=box,score=score,foot=contact)
    for oid,rows in readings.items():
        if len(rows)<7:
            continue
        track={f:row[:5] for f,row in rows.items()}
        f,valid,xyz=pose_block(track,mats,inverses,center,contacts,counts,height)
        figures.append(dict(id=oid,source_frames=len(track),jersey=float(np.median([np.mean(r[3]) for r in rows.values()])),
                            frames=f[valid].tolist(),observed=[int(x in track) for x in f[valid]],
                            joints=np.round(xyz[valid],4).tolist()))
    ball_xyz={}
    for f,(score,uv,diameter) in balls.items():
        m,inv=mats[f],inverses[f]
        vec=rays(uv[None],inv)[0]
        world=floor_at([uv],center,inv,1.25)[0]
        nominal=(world-center)@m[2]
        focal=np.linalg.norm(m[0]-cam['size'][0]/2*m[2])
        depth=.76*nominal+.24*np.clip(.242*focal/diameter,nominal*.78,nominal*1.27)
        ball_xyz[f]=center+vec*depth
        ball_xyz[f][2]=max(.125,ball_xyz[f][2])
    filled=dict(ball_xyz)
    ordered=sorted(ball_xyz)
    for a,b in zip(ordered,ordered[1:]):
        if 1<b-a<=7 and np.linalg.norm(ball_xyz[a]-ball_xyz[b]) < .65*(b-a):
            for f in range(a+1,b):
                filled[f]=ball_xyz[a]+(ball_xyz[b]-ball_xyz[a])*((f-a)/(b-a))
    reconstructed=[[f,*p.tolist(),int(f in ball_xyz)] for f,p in sorted(filled.items())]
    report=dict(source_frames=len(mats),processed_frames=frames,first_frame=start,
                figure_tracks=len(figures),pose_model='ViTPose++ Small', segmentation='SAM 2.1',
                tracking='SAM 2.1 Video',position_observations=dict(counts),ball_observed=len(balls),
                ball_visible=len(filled),ball_frames={str(f):[round(float(v),2) for v in row[1]] for f,row in balls.items()},
                actor_frame_ids={str(f):[oid for oid,rows in readings.items() if f in rows and len(rows)>=7]
                                 for f in range(start,start+frames)})
    (out/'tracks.json').write_text(json.dumps(dict(figures=figures,ball=reconstructed,report=report),separators=(',',':')),encoding='utf8')
    (out/'observation_report.json').write_text(json.dumps(report,separators=(',',':')),encoding='utf8')
    print({k:v for k,v in report.items() if k not in ('ball_frames','actor_frame_ids')},flush=True)


def run(args):
    torch.set_num_threads(3)
    cv2.setNumThreads(3)
    cam=json.loads(args.camera.read_text(encoding='utf8'))
    w,h=cam['size']
    mats=np.array([camera_matrix(p,[w/2,h/2]) for p in cam['params']])
    inverses=np.linalg.inv(mats)
    center=np.asarray(cam['center'])
    end=min(len(mats),args.start+args.count) if args.count else len(mats)
    out=args.output
    out.mkdir(parents=True,exist_ok=True)
    cap=cv2.VideoCapture(str(args.video))
    cap.set(cv2.CAP_PROP_POS_FRAMES,args.start)
    carry={}
    previous_wrists=np.empty((0,2))
    previous_gray=None
    readings,balls,manifest={},{},{}
    next_id=2
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16),ZipFile(out/'object_masks.zip','w') as archive:
        models=Models(str(args.sam),str(args.pose))
        for f in range(args.start,end):
            ok,bgr=cap.read()
            if not ok:
                raise RuntimeError(f'Cannot decode source frame {f}')
            rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
            local=(f-args.start)%WINDOW
            matrix,inv=mats[f],inverses[f]
            gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
            if previous_gray is None:
                motion=np.zeros_like(gray)
            else:
                homography=matrix@inverses[f-1]
                projected=cv2.warpPerspective(previous_gray,homography,(w,h),borderMode=cv2.BORDER_REPLICATE)
                motion=cv2.absdiff(gray,projected)
            previous_gray=gray
            picks=ball_points(bgr,center,matrix,inv,previous_wrists,motion)
            pending={}
            if local==0:
                seeds=person_seeds(rgb,models,center,matrix,inv)
                if f>args.start:
                    # Let the previous SAM session observe the same frame as the new
                    # seed set. This keeps the handoff from treating pan as actor motion.
                    overlap=models.track_frame(session,rgb,WINDOW)
                    current={}
                    for oid,flag in overlap.items():
                        mask=np.ascontiguousarray(flag,dtype=np.uint8)
                        box=rectangle(mask)
                        if (oid==BALL_ID and ball_observation(mask,picks)) or (
                                oid!=BALL_ID and player_shape(box,center,matrix,inv,(h,w))):
                            current[oid]=(box,mask)
                    carry=current
                session=models.vp.init_video_session(inference_device='cuda',processing_device='cpu',
                    inference_state_device='cuda',dtype=torch.bfloat16,max_vision_features_cache_size=1)
                used=set()
                for box,mask,_ in seeds:
                    ranked=sorted(((iou(box,oldbox),oid) for oid,(oldbox,_) in carry.items()
                                   if oid!=BALL_ID and oid not in used),reverse=True)
                    if ranked and ranked[0][0]>.30:
                        oid=ranked[0][1]
                        used.add(oid)
                    else:
                        oid=next_id
                        next_id+=1
                    pending[oid]=mask
                for oid,(box,mask) in carry.items():
                    if oid!=BALL_ID and oid not in used and not any(iou(box,c[0])>.37 for c in seeds):
                        if len(pending)<15:
                            pending[oid]=mask
                old_ball=carry.get(BALL_ID)
                if old_ball is not None and ball_observation(old_ball[1],picks):
                    pending[BALL_ID]=old_ball[1]
            if picks and (BALL_ID not in session.obj_ids or BALL_ID not in carry or local%6==0):
                candidates=picks
                if BALL_ID in carry:
                    last_ball=carry[BALL_ID][0].reshape(2,2).mean(axis=0)
                    candidates=sorted(picks,key=lambda pick:pick[0]+.16*np.exp(-np.linalg.norm(pick[1]-last_ball)/48),reverse=True)
                hint=ball_seed(models,rgb,candidates)
                if hint is not None and ball_observation(hint,picks):
                    pending[BALL_ID]=hint

            models.seed(session,local,pending)
            predicted=models.track_frame(session,rgb,local)
            previous=carry
            carry={}
            entries=[]
            masks=[]
            for oid, flag in predicted.items():
                mask=np.ascontiguousarray(flag,dtype=np.uint8)
                box=rectangle(mask)
                if oid==BALL_ID:
                    hit=ball_observation(mask,picks)
                    if hit:
                        old=previous.get(BALL_ID)
                        # Avoid a re-prompt jumping across the court to a warm sign or jersey.
                        if old and np.linalg.norm(hit[1]-(old[0][:2]+old[0][2:])/2)>94:
                            continue
                        balls[f]=hit
                        carry[oid]=(box,mask)
                        entries.append(crop_mask(archive,f,oid,mask,box))
                    continue
                if player_shape(box,center,matrix,inv,(h,w)):
                    masks.append((oid,mask,box))
                    carry[oid]=(box,mask)
            previous_wrists=[]
            for (oid,mask,box),pose in zip(masks,models.joints(rgb,[one[2] for one in masks])):
                if np.mean(pose[5:,2])<.22 or (pose[5:,2]>.30).sum()<5:
                    continue
                feet=pose[15:,:]
                xy=feet[feet[:,2]>.42,:2].mean(axis=0) if (feet[:,2]>.42).any() else [(box[0]+box[2])/2,box[3]-4]
                world=floor_at([xy],center,inv,.12)[0]
                if abs(world[0])>HALF+2.25 or not -SIDE-1.35 < world[1] < SIDE+.43:
                    continue
                contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                contact=silhouette_foot(max(contours,key=cv2.contourArea).reshape(-1,2),box,w,h) if contours else None
                shoulders=pose[5:7,:2].mean(axis=0)
                hips=pose[11:13,:2].mean(axis=0)
                px,py=np.rint(.64*shoulders+.36*hips).astype(int)
                tile=bgr[max(0,py-4):py+5,max(0,px-4):px+5]
                color=np.median(tile.reshape(-1,3),axis=0) if tile.size else [0,0,0]
                readings.setdefault(oid,{})[f]=(.8,world[:2],pose,color,box,contact)
                previous_wrists.extend(pose[[9,10],:2][pose[[9,10],2]>.32])
                entries.append(crop_mask(archive,f,oid,mask,box))
            previous_wrists=np.asarray(previous_wrists).reshape(-1,2)
            manifest[str(f)]=entries
            if f==args.start or (f+1-args.start)%WINDOW==0:
                print(f'frame={f+1}/{end} active_people={len(masks)} observed_ball={len(balls)} ids={len(readings)}',flush=True)
        archive.writestr('manifest.json',json.dumps(manifest,separators=(',',':')))
    cap.release()
    export_tracks(readings,balls,Counter(),cam,mats,inverses,center,out,args.start,end-args.start)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('video','camera','sam','pose','output'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--start',type=int,default=0)
    parser.add_argument('--count',type=int)
    run(parser.parse_args())
