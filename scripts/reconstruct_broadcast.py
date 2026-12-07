"""Combine V5.6 camera and pose with SAM 3.1 masks for Omniverse V6."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def short_ball_gaps(rows, fps):
    """Fill bounded missing samples between two detections with a gravity arc."""
    radius = .121
    result = []
    segments = []
    for left, right in zip(rows, rows[1:]):
        result.append(left)
        interval = right[0] - left[0]
        seconds = interval / fps
        if interval < 2 or seconds > .47 or not (left[4] and right[4]):
            continue
        slope = [(right[k] - left[k]) / seconds for k in range(1, 4)]
        if max(math.dist((0, 0, 0), (slope[0], slope[1], slope[2] + sign * 4.905 * seconds))
               for sign in (-1, 1)) > 22:
            continue
        if min(left[3], right[3]) < radius:
            continue
        for offset in range(1, interval):
            t = offset / fps
            result.append([
                left[0] + offset,
                left[1] + slope[0] * t,
                left[2] + slope[1] * t,
                left[3] + slope[2] * t + 4.905 * t * (seconds - t),
                0,
            ])
        segments.append({'left_frame': left[0], 'right_frame': right[0],
                         'filled': interval - 1, 'model': 'gravity_arc'})
    return [*result, *rows[-1:]], segments


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('video', type=Path)
    cli.add_argument('--runtime', required=True, type=Path)
    cli.add_argument('--work', required=True, type=Path)
    cli.add_argument('--sam31-result', required=True, type=Path, help='Outputs of segment_sam31.py for this original')
    cli.add_argument('--v5-scripts', type=Path,
                     default=Path(__file__).resolve().parent / 'v56')
    cli.add_argument('--resume', action='store_true', help='Resume only this V6 run with identical inputs')
    args = cli.parse_args()
    video, engine, state = args.video.resolve(strict=True), args.v5_scripts.resolve(strict=True), args.work.resolve()
    config = read_json(args.runtime)
    masks = args.sam31_result.resolve(strict=True)
    people, candidates, mask_report, archive = (masks/name for name in (
        'people.json','ball_boxes.json','segmentation_report.json','object_masks.zip'))
    source_hash = digest(video)
    mask_info = read_json(mask_report)
    if mask_info['version'] != 'SAM 3.1 Multiplex' or mask_info['source_sha256'] != source_hash:
        cli.error('Provide SAM 3.1 Multiplex outputs for this exact source video')
    pose_model = Path(config['pose_checkpoint']).resolve(strict=True)
    scripts = ('camera_v54.py', 'detect.py', 'tracks.py', 'ball_refine.py')
    provenance = {'video': video.name, 'source_sha256': source_hash, 'runtime_sha256': digest(args.runtime),
                  'model_sha256': {'pose': digest(pose_model), 'sam31': mask_info['model_sha256']},
                  'sam31_evidence_sha256': {p.name: digest(p) for p in (people, candidates, mask_report, archive)},
                  'v5_engine_sha256': {
                      path.name: digest(path) for path in sorted(engine.glob('*.py'))
                  }, 'version': '6.0', 'perception': 'V5.6'}
    identity = state / 'run-identity.json'
    if args.resume:
        if read_json(identity) != provenance:
            cli.error('The video, V5 source, or runtime differs from the recorded run')
    else:
        state.mkdir(parents=True, exist_ok=False)
        write_json(identity, provenance)
    for script in scripts:
        (engine / script).resolve(strict=True)
    done_file = state / 'completed-steps.json'
    done = read_json(done_file) if args.resume and done_file.is_file() else {}
    python = config.get('python', config.get('depth_python', sys.executable))
    env = dict(os.environ, PYTHONUTF8='1', YOLO_CONFIG_DIR=str(state / 'yolo-config'))
    if config.get('pose_pythonpath'):
        env['PYTHONPATH'] = os.pathsep.join(config['pose_pythonpath'])
    step_order = ('camera', 'pose', 'tracks', 'ball_refine')

    def step(name, script, arguments, products):
        if done.get(name) and all(p.is_file() and p.stat().st_size > 0 for p in products):
            return
        # A rerun invalidates all downstream markers in this run.
        for downstream in step_order[step_order.index(name):]:
            done.pop(downstream, None)
        write_json(done_file, done)
        print(f'V6 {name}: running', flush=True)
        log = state / f'{name}.log'
        with log.open('wb') as stream:
            result = subprocess.run([str(p) for p in (python, '-u', engine / script, *arguments)],
                                    env=env, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode or not all(p.is_file() and p.stat().st_size > 0 for p in products):
            raise RuntimeError(f'{name} failed ({result.returncode}); {log}\n' +
                               log.read_text(encoding='utf-8', errors='replace')[-2500:])
        done[name] = True
        write_json(done_file, done)
        print(f'V6 {name}: complete', flush=True)

    import numpy as np

    camera, pose, ball, tracks = (state / name for name in ('camera.json', 'pose.npy', 'ball-sam31.npy', 'tracks.json'))
    refined = tracks.with_suffix('.json.refined.json')
    step('camera', 'camera_v54.py', [video, state], [camera, state / 'camera_fidelity.npz'])
    step('pose', 'detect.py', [video, pose_model, pose], [pose])
    frame_count = len(read_json(camera)['params'])
    ball_rows = read_json(candidates)
    if not frame_count == mask_info['processed_frames'] == len(ball_rows):
        raise ValueError('Camera and SAM 3.1 outputs differ in frame count')
    if not any(ball_rows):
        raise ValueError('SAM 3.1 did not propose a basketball on any source frame')
    proposals = np.empty((frame_count,2), dtype=object)
    for frame, rows in enumerate(ball_rows):
        proposals[frame,0] = np.asarray([row['box'] for row in rows], dtype=float).reshape(-1,4)
        proposals[frame,1] = np.asarray([row['score'] for row in rows], dtype=float)
    np.save(ball, proposals)
    step('tracks', 'tracks.py', [camera, pose, ball, tracks, '--people', people], [tracks])
    step('ball_refine', 'ball_refine.py', [video, camera, pose, ball, tracks], [refined])
    motion, camera_data = map(read_json, (refined, camera))
    if motion['report']['source_frames'] != frame_count:
        raise ValueError('Camera, motion and masks differ in frame count')
    with ZipFile(archive) as zipped:
        manifest = json.loads(zipped.read('manifest.json'))
    if len(manifest['frames']) != frame_count:
        raise ValueError('The SAM mask manifest does not cover the full clip')
    fps = float(camera_data['fps'])
    original = motion['ball']
    motion['ball'], segments = short_ball_gaps(original, fps)
    write_json(state / 'motion-v6.json', motion)
    report = {**provenance, 'frames': frame_count, 'fps': fps, 'camera': camera_data['report'],
              'segmentation': mask_info, 'motion': motion['report'], 'ball_before_after': [
                  len(original), len(motion['ball'])], 'ball_image_supported_frames': sum(bool(row[4]) for row in original),
              'ball_gravity_segments': segments,
              'ball_unresolved_frames': frame_count - len(motion['ball'])}
    write_json(state / 'perception-receipt.json', report)
    print(json.dumps({k: v for k, v in report.items() if k != 'v5_engine_sha256'}), flush=True)


if __name__ == '__main__':
    main()
