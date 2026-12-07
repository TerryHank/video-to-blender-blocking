"""Build an NBA broadcast camera and v1-compatible tracks from the current video."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from broadcast_observations import observe
from solve_broadcast import solve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('work', type=Path)
    args = parser.parse_args()
    capture = cv2.VideoCapture(str(args.video))
    width, height = (int(capture.get(key)) for key in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    capture.release()
    if fps <= 0 or width <= 0 or height <= 0 or not 1.72 < width / height < 1.84:
        raise ValueError('The automatic broadcast calibration expects a decodable 16:9 source.')
    observed = observe(args.video, args.work)
    if len(observed) < 4:
        raise ValueError('Insufficient visible court landmarks. Use the general video reconstruction branch.')
    stats = solve(args.video, args.work, use_saved_rim_boxes=False)
    with np.load(args.work / 'camera_fidelity.npz') as scene:
        r = Rotation.from_matrix(scene['w2c'][:, :3, :3]).as_rotvec()
        lens = np.log(scene['K'][:, 0, 0] * width / 640)
        result = dict(center=scene['C'].tolist(), params=np.c_[r, lens].tolist(), size=[width, height],
                      fps=fps, report=dict(stats, model='fixed optical center', pose_frames=len(r)))
    (args.work / 'camera.json').write_text(json.dumps(result), encoding='utf-8')


if __name__ == '__main__':
    main()

