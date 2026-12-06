import argparse
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

parser = argparse.ArgumentParser()
parser.add_argument('video', type=Path)
parser.add_argument('weights', type=Path)
parser.add_argument('output', type=Path)
parser.add_argument('--ball', action='store_true')
args = parser.parse_args()
cv2.setNumThreads(1)
model = YOLO(str(args.weights))
video = cv2.VideoCapture(str(args.video))
detections = []
size = 1280 if args.ball else 960

while video.isOpened():
    batch = []
    for _ in range(4):
        ok, image = video.read()
        if not ok:
            break
        batch.append(image)
    if not batch:
        break
    predictions = model.predict(batch, imgsz=size, device=0, half=True,
                                conf=0.10 if args.ball else 0.22, verbose=False,
                                classes=[32] if args.ball else None, max_det=120)
    for image, result in zip(batch, predictions):
        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        if args.ball:
            detections.append((boxes, scores))
            continue
        keypoints = result.keypoints.data.cpu().numpy()
        colors = []
        for x1, y1, x2, y2 in boxes:
            # Jersey crop around the upper torso, with background rejected later.
            a, b = int(x1 * .68 + x2 * .32), int(x1 * .32 + x2 * .68)
            c, d = int(y1 * .72 + y2 * .28), int(y1 * .49 + y2 * .51)
            crop = image[c:d, a:b]
            colors.append(np.median(crop.reshape(-1, 3), axis=0) if crop.size else [0, 0, 0])
        detections.append((boxes, scores, keypoints, np.asarray(colors)))
    if len(detections) % 120 == 0:
        print(len(detections), flush=True)

video.release()
if not detections:
    raise RuntimeError('No decoded frames')
np.save(args.output, np.array(detections, dtype=object))
print('Done', len(detections), args.output, flush=True)
