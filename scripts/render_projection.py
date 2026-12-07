"""Render a same-frame V6 reprojection review from the original footage."""

import argparse
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('video', type=Path)
    cli.add_argument('run', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    motion = json.loads((args.run/'motion-v6.json').read_text())
    meta = json.loads((args.run/'perception-receipt.json').read_text())
    with np.load(args.run/'camera_fidelity.npz') as pose:
        world_to_camera, intrinsics = pose['w2c'], pose['K']
    n = meta['frames']
    people = [[] for _ in range(n)]
    for actor in motion['figures']:
        for f, joints in zip(actor['frames'],actor['joints']):
            people[f].append((np.asarray(joints), actor['jersey']>=120))
    ball = {row[0]: row[1:] for row in motion['ball']}
    height, width = 360, 640
    camera = cv2.VideoCapture(str(args.video))
    edges = ((5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),
             (11,13),(13,15),(12,14),(14,16))
    h,w=height+32, width*3
    cmd=['ffmpeg','-v','error','-nostdin','-n','-f','rawvideo','-pixel_format','bgr24',
         '-video_size',f'{w}x{h}','-framerate',str(meta['fps']),'-i','pipe:0','-i',str(args.video),
         '-map','0:v:0','-map','1:a:0?','-c:v','libx264','-preset','veryfast','-crf','20',
         '-pix_fmt','yuv420p','-c:a','copy','-movflags','+faststart',str(args.output)]

    def projected(points, f, shift):
        extrinsic = world_to_camera[f]
        camera_xyz = points@extrinsic[:3,:3].T+extrinsic[:3,3]-[shift,0,0]
        uv = camera_xyz@intrinsics[f].T
        pixels = np.rint((uv[:,:2]/np.maximum(.01,uv[:,2:])).clip(-30000,30000)).astype(int)
        return [tuple(p) for p in pixels], (uv[:,2]>0)

    court = np.asarray([[-14.3256,-7.62,0],[14.3256,-7.62,0],
                        [14.3256,7.62,0],[-14.3256,7.62,0],[-14.3256,-7.62,0]])
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as movie:
        for f in range(n):
            ok, rgb = camera.read()
            if not ok:
                raise RuntimeError(f'Missing input frame {f}')
            raw = cv2.resize(rgb,(width,height),interpolation=cv2.INTER_AREA)
            views = [raw]
            for shift, im in ((0.,raw.copy()),(.9,np.full_like(raw, (31,24,19)))):
                outline, valid=projected(court,f,shift)
                if shift and valid.all():
                    cv2.fillConvexPoly(im,np.asarray(outline[:-1],dtype=np.int32),(60,60,63),cv2.LINE_AA)
                for joints, bright in people[f]:
                    pixels, visible = projected(joints,f,shift)
                    color=(225,235,252) if bright else (255,172,55)
                    for a,b in edges:
                        if visible[a] and visible[b]:
                            cv2.line(im,pixels[a],pixels[b],(13,13,13),4,cv2.LINE_AA)
                            cv2.line(im,pixels[a],pixels[b],color,2,cv2.LINE_AA)
                    if visible[0]:
                        cv2.circle(im,pixels[0],4,color,-1,cv2.LINE_AA)
                if f in ball:
                    x,y,z,observed=ball[f]
                    points, front=projected(np.asarray([[x,y,z]]),f,shift)
                    if front[0]:
                        cv2.circle(im,points[0],5,(35,175,255) if observed else (0,245,245),2,cv2.LINE_AA)
                views.append(im)
            image=np.zeros((h,w,3),np.uint8)
            image[32:]=np.concatenate(views,axis=1)
            labels=(f'ORIGINAL  {f+1}/{n}',f'V6 SOURCE REPROJECTION  |  {len(people[f])} tracks',
                    'V6 RIGHT VIEW +0.9 m  |  PROJECTIONS')
            for i,label in enumerate(labels):
                cv2.putText(image,label,(i*width+14,22),cv2.FONT_HERSHEY_SIMPLEX,.54,(240,243,247),1,cv2.LINE_AA)
            movie.stdin.write(image.tobytes())
        movie.stdin.close()
        if movie.wait():
            raise RuntimeError('FFmpeg failed to encode the review')
    camera.release()
    print('V6 projection review', n, args.output, flush=True)


if __name__ == '__main__':
    main()
