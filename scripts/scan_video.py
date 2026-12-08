"""Collect source-frame evidence for reviewing hard cuts and continuous action."""

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def contact(path, thumbnails, rows, fps):
    width=thumbnails[0].shape[1]
    height=thumbnails[0].shape[0]
    columns=max(len(row) for row in rows)
    board=np.full((len(rows)*(height+24),columns*width,3),24,np.uint8)
    for j,row in enumerate(rows):
        for i,frame in enumerate(row):
            x,y=i*width,j*(height+24)
            board[y+24:y+24+height,x:x+width]=thumbnails[frame]
            cv2.putText(board,f"{frame:04d}  {frame/fps:06.3f}s",(x+9,y+17),
                        cv2.FONT_HERSHEY_SIMPLEX,.52,(232,235,245),1,cv2.LINE_AA)
    ok,encoded=cv2.imencode(".jpg",board,[cv2.IMWRITE_JPEG_QUALITY,92])
    if not ok:
        raise IOError(path)
    encoded.tofile(path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--cuts",nargs="*",type=int,default=[])
    parser.add_argument("--around",nargs="*",type=int,default=[])
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    cap=cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise OSError(f"Cannot decode {args.video}")
    fps=Fraction(cap.get(cv2.CAP_PROP_FPS)).limit_denominator(100000)
    width,height=(int(cap.get(v)) for v in (cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT))
    thumbs=[]
    scores=[0.]
    previous=None
    while True:
        ok,frame=cap.read()
        if not ok:
            break
        small=cv2.resize(frame,(84,48),interpolation=cv2.INTER_AREA)
        lab=cv2.cvtColor(small,cv2.COLOR_BGR2LAB).astype(np.float32)
        hsv=cv2.cvtColor(small,cv2.COLOR_BGR2HSV)
        hist=cv2.calcHist([hsv],[0,1],None,[24,8],[0,180,0,256])
        hist/=max(1.,float(hist.sum()))
        if previous is not None:
            before,before_hist=previous
            scores.append(float(.50*np.mean(np.abs(lab-before))/40+
                                .50*cv2.compareHist(hist,before_hist,cv2.HISTCMP_BHATTACHARYYA)))
        previous=lab,hist
        thumbs.append(cv2.resize(frame,(432,round(432*height/width)),interpolation=cv2.INTER_AREA))
    cap.release()
    count=len(thumbs)
    if not count or not fps:
        raise ValueError("Source contains no decodable video frames")
    candidates=[]
    for f,score in enumerate(scores[1:],1):
        local=scores[max(1,f-8):f]+scores[f+1:min(count,f+9)]
        median=np.median(local) if local else 0.
        if score>=.40 or (score>=.09 and score>=2.05*median and
                          score==max(scores[max(1,f-2):f+3])):
            candidates.append({"frame":f,"time":round(f/float(fps),6),"score":round(score,5)})
    with args.video.open("rb") as source:
        sha=hashlib.file_digest(source,"sha256").hexdigest()
    report={"source_sha256":sha,"width":width,"height":height,"rate":str(fps),
            "frame_count":count,"candidate_boundaries":candidates}
    (args.output/"source_review.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    anchors=sorted(set(int(i["frame"]) for i in candidates)|set(args.around))
    for start in range(0,len(anchors),6):
        picks=anchors[start:start+6]
        rows=[[max(0,min(count-1,f+k)) for k in (-4,-1,0,3)] for f in picks]
        contact(args.output/f"cuts_{start//6+1:02d}.jpg",thumbs,rows,float(fps))
    bounds=[0,*args.cuts,count]
    if bounds!=sorted(set(bounds)):
        raise ValueError("Cuts must be sorted, unique, and internal to the clip")
    if args.cuts:
        for i in range(0,len(bounds)-1,4):
            rows=[sorted(set(round(t) for t in np.linspace(lo,hi-1,5)))
                  for lo,hi in zip(bounds[i:i+4],bounds[i+1:i+5])]
            contact(args.output/f"shots_{i//4+1:02d}.jpg",thumbs,rows,float(fps))
    else:
        choose=list(range(0,count,max(1,round(float(fps)))) )
        choose.append(count-1)
        groups=[choose[i:i+6] for i in range(0,len(choose),6)]
        contact(args.output/"timeline.jpg",thumbs,groups,float(fps))
    print(json.dumps(report,ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
