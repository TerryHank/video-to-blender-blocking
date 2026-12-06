"""Reconstruct an editable fixed-camera basketball shot using only the original clip."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


PACKAGE = Path(__file__).resolve().parent


def run(command, log):
    with log.open('wb') as stream:
        ret = subprocess.run([str(arg) for arg in command], stdout=stream, stderr=subprocess.STDOUT)
    if ret.returncode:
        raise RuntimeError(f'{log.stem} failed\n' + log.read_text(encoding='utf-8', errors='replace')[-3000:])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('video', type=Path, help='Original video')
    cli.add_argument('--output', type=Path, help='Destination for rendered media and editable Blender scene')
    cli.add_argument('--runtime', type=Path, help='Installation settings for models and Blender. Defaults to VIDEO_TO_BLENDER_CONFIG.')
    args = cli.parse_args()
    source = args.video.resolve(strict=True)
    config_path = args.runtime or os.environ.get('VIDEO_TO_BLENDER_CONFIG')
    if not config_path:
        cli.error('Set VIDEO_TO_BLENDER_CONFIG to the installation runtime JSON.')
    config = json.loads(Path(config_path).read_text(encoding='utf-8-sig'))
    output = (args.output or Path('outputs') / f'{source.stem}-skill-v54').resolve()
    state = output / 'work'
    state.mkdir(parents=True, exist_ok=False)
    blender, ffmpeg = config['blender'], config['ffmpeg']
    python = config.get('python', config.get('depth_python', sys.executable))
    environment = os.environ
    environment['PYTHONUTF8'] = '1'
    environment['YOLO_CONFIG_DIR'] = str(state / 'yolo-config')
    if config.get('pose_pythonpath'):
        environment['PYTHONPATH'] = os.pathsep.join(config['pose_pythonpath'])
    def python_step(script, *arguments):
        run([python,'-u',PACKAGE / script,*arguments], state / f'{script}.log')
    camera, pose, ball, tracks = (state / file for file in ('camera.json', 'pose.npy', 'ball.npy', 'tracks.json'))
    python_step('camera_v54.py',source,state)
    python_step('detect.py',source,config['pose_checkpoint'],pose)
    python_step('detect.py',source,config['sports_ball_checkpoint'],ball,'--ball')
    python_step('tracks.py',camera,pose,ball,tracks)
    python_step('ball_refine.py',source,camera,pose,ball,tracks)

    refined = tracks.with_suffix('.json.refined.json')
    time = json.loads(camera.read_text(encoding='utf-8'))
    report = json.loads(refined.read_text(encoding='utf-8'))['report']
    frames = len(time['params'])
    if report['source_frames'] != frames:
        raise RuntimeError('Camera and input pose frame counts differ')
    fps = str(time['fps'])
    scene = output / 'basketball_v54.blend'
    clay = output / 'basketball_v54.mp4'
    prefix = state / 'frames' / 'frame_'
    run([blender,'-b','--factory-startup','--disable-autoexec','--python-exit-code','1','-P',PACKAGE/'build_scene.py',
         '--',camera,refined,scene,'//work/frames/frame_'],state/'build.log')
    run([blender,'-b',scene,'--disable-autoexec','-t','10','-o',prefix,'-F','PNG','-a'],state/'render.log')
    if len(list(prefix.parent.glob('frame_*.png'))) != frames:
        raise RuntimeError('Blender did not render the complete source timeline')
    run([ffmpeg,'-v','error','-y','-framerate',fps,'-i',str(prefix)+'%04d.png','-i',source,'-map','0:v:0','-map','1:a:0?',
         '-c:v','libx264','-preset','veryfast','-crf','17','-pix_fmt','yuv420p','-c:a','copy',
         '-movflags','+faststart',clay],state/'encode.log')
    with source.open('rb') as data:
        digest = hashlib.file_digest(data,'sha256').hexdigest()
    meta=dict(version='5.4', input=source.name, input_sha256=digest, frames=frames, fps=time['fps'],
              camera=time['report'], motion=report, host=__import__('socket').gethostname())
    (output/'run_report.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(meta,ensure_ascii=False),flush=True)


if __name__ == '__main__':
    main()

