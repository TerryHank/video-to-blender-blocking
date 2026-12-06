
"""Run source-only basketball reconstruction with SAM 2.1 and ViTPose++."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from run_broadcast_v54 import PACKAGE, run


def native(executable, args):
    # Models may run in WSL while Blender and FFmpeg use their Windows builds.
    if os.name != 'nt' and str(executable).lower().endswith('.exe'):
        args = [subprocess.check_output(('wslpath','-w',str(value)),text=True).strip()
                if isinstance(value,Path) else value for value in args]
    return [executable,*args]


def main(version='5.7', repair_continuity=False):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video',type=Path)
    parser.add_argument('--runtime',type=Path,default=os.environ.get('VIDEO_TO_BLENDER_CONFIG'))
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if not args.runtime:
        parser.error('Set --runtime or VIDEO_TO_BLENDER_CONFIG.')
    cfg=json.loads(args.runtime.read_text(encoding='utf-8-sig'))
    src=args.video.resolve(strict=True)
    suffix=version.replace('.','')
    out=(args.output or Path('outputs')/f'{src.stem}-skill-v{suffix}').resolve()
    work=out/'work'
    work.mkdir(parents=True,exist_ok=False)
    camera=work/'camera.json'
    evidence=out/'segmentation'
    run([sys.executable,'-u',PACKAGE/'camera_v54.py',src,work],work/'camera.log')
    run([sys.executable,'-u',PACKAGE/'sam21_broadcast.py',src,camera,cfg['sam21_checkpoint'],
         cfg['vitpose_checkpoint'],evidence],work/'observation.log')
    cam=json.loads(camera.read_text())
    report=json.loads((evidence/'observation_report.json').read_text())
    tracks=evidence/'tracks.json'
    if repair_continuity:
        repaired=evidence/'tracks_continuous.json'
        run([sys.executable,'-u',PACKAGE/'repair_actor_continuity.py',src,camera,
             evidence/'object_masks.zip',tracks,repaired,out/'actor_continuity.json'],work/'continuity.log')
        tracks=repaired
        report['continuity']=json.loads(tracks.read_text())['report']['continuity']
    count=len(cam['params'])
    if count!=report['processed_frames']:
        raise RuntimeError('Source solve and SAM do not cover the same timeline.')
    blender,ffmpeg=cfg['blender'],cfg['ffmpeg']
    scene=out/f'basketball_v{suffix}.blend'
    clip=out/f'basketball_v{suffix}.mp4'
    run(native(blender,['-b','--factory-startup','--disable-autoexec','--python-exit-code','1',
                        '-P',PACKAGE/'build_scene.py','--',camera,tracks,scene,
                        '//work/render/frame_']),work/'build.log')
    render=work/'render'
    render.mkdir()
    run(native(blender,['-b','--factory-startup',scene,'--disable-autoexec','-t','10',
                        '-o',render/'frame_','-F','JPEG','-a']),work/'render.log')
    if len(list(render.glob('frame_*.jpg'))) != count:
        raise RuntimeError('Blender render is missing frames.')
    run(native(ffmpeg,['-v','error','-y','-framerate',cam['fps'],'-i',render/'frame_%04d.jpg',
                       '-i',src,'-map','0:v:0','-map','1:a:0?','-c:v','libx264','-preset','fast',
                       '-crf','17','-pix_fmt','yuv420p','-c:a','copy','-movflags','+faststart',clip]),work/'encode.log')
    with src.open('rb') as stream:
        digest=hashlib.file_digest(stream,'sha256').hexdigest()
    (out/'run_report.json').write_text(json.dumps({
        'version':version,'input':src.name,'sha256':digest,'frames':count,'fps':cam['fps'],
        'camera':cam['report'],'motion':{k:v for k,v in report.items() if k not in ('actor_frame_ids','ball_frames')},
    },ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
