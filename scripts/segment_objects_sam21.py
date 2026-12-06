"""Produce per-object SAM 2.1 masks from detector boxes or original-frame prompts."""
import argparse
from collections import Counter
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import torch

from observe_player_positions import silhouette_foot


def read_prompts(path):
    if path is None:
        return {}
    prompts = json.loads(path.read_text(encoding='utf-8-sig'))
    return {int(frame):rows for frame,rows in prompts.items()}


def box_of(raw, width, height):
    box = np.asarray(raw, dtype=float)
    if box.shape != (4,) or not np.isfinite(box).all():
        raise ValueError('Expected a finite [left, top, right, bottom] pixel box')
    box = np.clip(box,0,[width,height,width,height])
    if min(box[2:]-box[:2]) < 2:
        return None
    return box.tolist()


def detect(detector, image, labels):
    if detector is None:
        return []
    result = detector.predict(image,imgsz=960,device=0 if torch.cuda.is_available() else 'cpu',
                               conf=.24,classes=labels,max_det=50,verbose=False)[0]
    detections=[]
    for box,score,cls in zip(result.boxes.xyxy.cpu().tolist(),result.boxes.conf.cpu().tolist(),
                             result.boxes.cls.cpu().tolist()):
        name=result.names[int(cls)]
        detections.append({'label':name,'box':box,'score':float(score),'source':'detector'})
    return detections


def extract_mask(mask, box):
    height,width = mask.shape
    x,y = np.floor(box[:2]).astype(int)
    right,bottom = np.ceil(box[2:]).astype(int)
    a,b,w,h = cv2.boundingRect(mask)
    pixels = cv2.countNonZero(mask)
    if pixels < 10 or cv2.countNonZero(mask[y:bottom,x:right]) < pixels*.5:
        return None
    return a,b,mask[b:b+h,a:a+w]


def run(args):
    from transformers import Sam2Model, Sam2Processor

    model_dir=args.model.resolve(strict=True)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    use_bfloat=device=='cuda' and torch.cuda.is_bf16_supported()
    model=Sam2Model.from_pretrained(str(model_dir),local_files_only=True).to(device).eval()
    processor=Sam2Processor.from_pretrained(str(model_dir),local_files_only=True)
    prompts=read_prompts(args.prompts)
    detector=None
    if args.detector:
        from ultralytics import YOLO
        detector=YOLO(str(args.detector))
    if detector is not None and detector.task!='detect':
        raise ValueError('Use a standard box detector for SAM prompts')
    labels=None
    if args.classes:
        if detector is None:
            raise ValueError('--classes requires --detector')
        labels=[int(key) for key,name in detector.names.items() if name in args.classes]
        if len(labels)!=len(set(args.classes)):
            raise ValueError('At least one requested class is absent from the detector')
    if detector is None and not prompts:
        raise ValueError('Supply a detector or original-frame prompts')

    cap=cv2.VideoCapture(str(args.video))
    expected=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not cap.isOpened() or expected<1:
        raise ValueError('Video has no decoded frames')
    if any(frame<0 or frame>=expected for frame in [*prompts,*(args.frames or [])]):
        raise ValueError('Prompt or requested frame is outside the source')
    selected=set(args.frames or range(expected))
    if detector is None and not args.frames:
        selected=set(prompts)
    out=args.output
    out.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(4)
    positions=[[] for _ in range(expected)]
    frames={}; counts=Counter(); detected_counts=Counter()
    with ZipFile(out/'object_masks.zip','w',allowZip64=True) as archive, torch.inference_mode():
        for frame in range(expected):
            if not cap.grab():
                raise RuntimeError(f'Could not decode frame {frame}')
            if frame not in selected:
                continue
            ok,image=cap.retrieve()
            if not ok:
                raise RuntimeError(f'Could not read frame {frame}')
            height,width=image.shape[:2]
            rows=detect(detector,image,labels)
            rows.extend(dict(p,score=1.,source='explicit-box') for p in prompts.get(frame,[]))
            prepared=[]
            for row in rows:
                box=box_of(row['box'],width,height)
                if box is not None:
                    prepared.append(dict(row,box=box))
            audit=[]
            if prepared:
                rgb=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
                inp=processor(images=rgb,input_boxes=[[r['box'] for r in prepared]],return_tensors='pt').to(device)
                if use_bfloat:
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        result=model(**inp,multimask_output=False)
                else:
                    result=model(**inp,multimask_output=False)
                masks=processor.post_process_masks(result.pred_masks.float().cpu(),inp['original_sizes'].cpu())[0]
                scores=result.iou_scores.float().cpu().numpy().reshape(-1)
                masks=masks.numpy().reshape(-1,height,width)
                assert len(masks)==len(scores)==len(prepared)
                for j,(row,mask,score) in enumerate(zip(prepared,masks,scores)):
                    name=row['label']
                    detected_counts[name]+=1
                    raw=np.ascontiguousarray(mask>0,dtype=np.uint8)
                    region=extract_mask(raw,row['box']) if score>=.43 else None
                    foot=None
                    item=dict(row,sam_iou=round(float(score),4),mask=None)
                    if region is not None:
                        x,y,chip=region
                        valid,encoded=cv2.imencode('.png',chip*255,[cv2.IMWRITE_PNG_COMPRESSION,2])
                        if not valid:
                            raise RuntimeError('Unable to encode mask')
                        path=f'masks/{frame:06d}_{j:03d}.png'
                        archive.writestr(path,encoded.tobytes())
                        item.update(mask=path,origin=[x,y],size=[chip.shape[1],chip.shape[0]])
                        counts[name]+=1
                        if name=='person':
                            contours,_=cv2.findContours(raw,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                            if contours:
                                polygon=max(contours,key=cv2.contourArea).reshape(-1,2)
                                foot=silhouette_foot(polygon,row['box'],width,height)
                    if name=='person' and row['source']=='detector':
                        positions[frame].append(dict(box=row['box'],score=row['score'],foot=foot))
                    audit.append(item)
                del inp,result,masks
            frames[str(frame)]=audit
            if frame%100==0:
                print(f'Frame {frame+1}/{expected}, masks {sum(counts.values())}',flush=True)
        cap.release()
        report=dict(version='SAM 2.1',frames=expected,processed_frames=len(frames),device=device,
                    model=model_dir.name,mask_counts=dict(counts),prompt_counts=dict(detected_counts),
                    layout='Each PNG is a binary instance crop. Use origin to paste into original frame.')
        scene=dict(report=report,frames=frames)
        archive.writestr('manifest.json',json.dumps(scene,separators=(',',':'),ensure_ascii=False))
    (out/'people.json').write_text(json.dumps(dict(task='segment',weights=model_dir.name,
              frames=positions),separators=(',',':')),encoding='utf-8')
    (out/'segmentation_report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('video',type=Path)
    p.add_argument('model',type=Path,help='Local Transformers SAM 2.1 checkpoint folder')
    p.add_argument('output',type=Path)
    p.add_argument('--detector',type=Path,help='Automatically create object box prompts')
    p.add_argument('--classes',nargs='+',help='Optional detector class names')
    p.add_argument('--prompts',type=Path,help='Optional frame-keyed JSON of labelled pixel boxes')
    p.add_argument('--frames',nargs='+',type=int,help='Optional zero-based frames to process')
    run(p.parse_args())


if __name__=='__main__':
    main()

