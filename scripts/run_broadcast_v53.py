"""Run Skill 5.3 on a single fixed-center NBA broadcast shot, starting from RGB video."""
import argparse
import hashlib
import shutil
import json
import os
from fractions import Fraction
from pathlib import Path
import subprocess
import sys

import cv2

HERE=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('video',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('runtime',type=Path,help='JSON paths for the installed models, Python, Blender and FFmpeg')
    p.add_argument('--source-marks',type=Path,help='Optional reviewed original-frame court marks')
    p.add_argument('--ball-review',type=Path,help='Optional original-frame confirmations and rejected candidates')
    a=p.parse_args()
    video,out=a.video.resolve(),a.output.resolve()
    cfg=json.loads(a.runtime.read_text(encoding='utf-8-sig'))
    state=out/'work'
    state.mkdir(parents=True,exist_ok=False)
    cap=cv2.VideoCapture(str(video))
    n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    rate=Fraction(cap.get(cv2.CAP_PROP_FPS)).limit_denominator(1001)
    cap.release()
    env=os.environ.copy()
    env.update(PYTHONUTF8='1',HF_HUB_OFFLINE='1')
    py=cfg.get('depth_python',sys.executable)
    def run(script,*args,extra=()):
        current=env.copy()
        current['PYTHONPATH']=os.pathsep.join([str(HERE),*extra])
        with (state/(script+'.log')).open('wb') as log:
            subprocess.run([str(py),'-u',str(HERE/script),*map(str,args)],env=current,stdout=log,stderr=subprocess.STDOUT,check=True)
    timeline={'frames':n,'starts':[0],'fps':[rate.numerator,rate.denominator],'render_width':1280,'render_height':720}
    for name in ('cuts.json','scene.json'):
        (state/name).write_text(json.dumps(timeline),encoding='utf8')
    run('broadcast_observations.py',video,state)
    run('bodd_source.py',video,cfg['bodd_onnx'],state/'bodd_source.json')
    run('pose_all.py',video,cfg['pose_checkpoint'],state/'pose_medium.json',extra=cfg.get('pose_pythonpath',[]))
    run('tiled_pose.py',video,cfg['pose_onnx'],state/'pose_tiled.json')
    run('solve_broadcast.py',video,state)
    shutil.copyfile(state/'camera_fidelity.npz',state/'camera_before.npz')
    marks=state/'source_marks.json'
    if a.source_marks:shutil.copyfile(a.source_marks,marks)
    else:marks.write_text(json.dumps({'train':{},'focus_full_resolution':{}}))
    run('court_edges52.py',video,state,marks,state/'expanded_marks.json')
    run('broadcast_anchors52.py',state,'--source-marks',state/'expanded_marks.json')
    run('focus52.py',state,marks)
    run('fuse_pose_evidence.py',video,state/'bodd_source.json',state/'pose_medium.json',state/'pose_tiled.json',state/'pose_fused.json')
    run('track_ball_candidates.py',state/'bodd_source.json',state/'ball_evidence.json')
    run('retry_ball_gaps.py',video,cfg['bodd_onnx'],state/'bodd_source.json',state/'ball_evidence.json',state/'ball_evidence_final.json')
    run('recover_ball.py',video,cfg['bodd_onnx'],state)
    run('recover_ball_tiles.py',video,cfg['bodd_onnx'],state)
    run('basketball_gap52.py',video,cfg['sports_ball_checkpoint'],state,extra=cfg.get('pose_pythonpath',[]))
    if a.ball_review:shutil.copyfile(a.ball_review,state/'reviewed_ball_pixels.json')
    run('verify_ball_pixels52.py',video,state)
    run('infer_depth_pro2.py',video,state/'cuts.json',cfg['depth_model'],cfg['depth_focal'],state/'depth',
        '--width','768','--window','6','--overlap','2','--device','cuda:0',extra=cfg.get('depth_pythonpath',[]))
    run('fidelity_depth.py',state,state/'depth')
    run('depth_positions52.py',video,state)
    run('motion_v52.py',state)
    run('reconnect_broadcast.py',state)
    run('motion_v53.py',state)
    subprocess.run([cfg['blender'],'-b','--factory-startup','--disable-autoexec','--python-exit-code','1','--python',str(HERE/'build_v53.py'),'--',str(state),str(out)],check=True)
    native,=state.glob('native-*.mp4')
    subprocess.run([cfg['ffmpeg'],'-loglevel','error','-i',str(native),'-i',str(video),'-map','0:v:0','-map','1:a:0?','-c','copy','-movflags','+faststart',str(out/'basketball_v53.mp4')],check=True)
    with video.open('rb') as handle:
        digest=hashlib.file_digest(handle,'sha256').hexdigest()
    (out/'source.json').write_text(json.dumps(dict(sha256=digest,frames=n,version='5.3'),indent=2),encoding='utf8')
if __name__=='__main__':main()
