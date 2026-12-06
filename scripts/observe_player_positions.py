"""Measure person boxes and lower silhouettes from the current source video."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def silhouette_foot(polygon, box, width, height):
    if len(polygon) < 6:
        return None
    left, top, right, bottom = box
    box_width, box_height = right-left, bottom-top
    # A clipped silhouette cannot establish contact with the floor.
    if bottom >= height-3 or box_width < 8 or box_height < 24:
        return None
    origin = np.maximum(0, np.floor([left, top])).astype(int)
    end = np.minimum([width,height], np.ceil([right,bottom])).astype(int)
    rw,rh = end-origin
    if min(rw,rh) < 5:
        return None
    mask = np.zeros((rh,rw), np.uint8)
    cv2.fillPoly(mask, [np.rint(polygon-origin).astype(np.int32)], 1)
    y,x = np.nonzero(mask)
    if len(x) < .14*rw*rh:
        return None
    cutoff = np.percentile(y, 96)
    lower = y >= cutoff
    if lower.sum() < 6 or cutoff < .73*rh:
        return None
    band = np.percentile(x[lower], [12,88])
    if band[1]-band[0] > .68*rw:
        return None
    return [round(float(np.median(x[lower])+origin[0]),2),
            round(float(np.percentile(y,99)+origin[1]),2)]


def main():
    from ultralytics import YOLO
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video',type=Path)
    parser.add_argument('weights',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    detector = YOLO(str(args.weights))
    if detector.task not in ('segment','detect'):
        raise ValueError(f'Expected YOLO Seg or YOLO Detect, got {detector.task}')
    capture = cv2.VideoCapture(str(args.video))
    expected = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if expected < 1:
        raise ValueError('Video has no decodable frames')
    cv2.setNumThreads(3)
    frames = []
    while True:
        batch = []
        for _ in range(4):
            ok,image = capture.read()
            if not ok:
                break
            batch.append(image)
        if not batch:
            break
        results = detector.predict(batch,device=0,imgsz=960,half=True,conf=.24,classes=[0],
                                   max_det=60,retina_masks=True,verbose=False)
        for image,result in zip(batch,results):
            boxes = result.boxes.xyxy.cpu().numpy()
            confidence = result.boxes.conf.cpu().numpy()
            polygons = result.masks.xy if result.masks is not None else [None]*len(boxes)
            height,width = image.shape[:2]
            rows = []
            for box,score,polygon in zip(boxes,confidence,polygons):
                if box[3]-box[1] < 32:
                    continue
                foot = silhouette_foot(polygon,box,width,height) if polygon is not None else None
                rows.append({'box':[round(float(v),2) for v in box],'score':round(float(score),4),'foot':foot})
            frames.append(rows)
        if len(frames)%200 == 0:
            print(detector.task,len(frames),flush=True)
    capture.release()
    if len(frames)!=expected:
        raise ValueError(f'Position observations cover {len(frames)}/{expected} frames')
    result={'task':detector.task,'weights':args.weights.name,'frames':frames}
    args.output.write_text(json.dumps(result,separators=(',',':')),encoding='utf-8')
    print(detector.task,len(frames),sum(len(rows) for rows in frames),
          sum(b['foot'] is not None for rows in frames for b in rows),flush=True)


if __name__=='__main__':
    main()

