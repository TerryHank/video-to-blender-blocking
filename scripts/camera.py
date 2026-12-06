import argparse
import json

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

HALF = 47 * .3048
SIDE = 25 * .3048
LANE = 8 * .3048
FOUL = HALF - 19 * .3048
RIM = HALF - 5.25 * .3048

def court_points(side):
    return np.array([[side * FOUL, LANE, 0], [side * FOUL, -LANE, 0],
                     [side * HALF, LANE, 0], [side * HALF, -LANE, 0],
                     [side * HALF, SIDE, 0], [side * RIM, 0, 3.048]])

def camera_matrix(p, center):
    r = Rotation.from_rotvec(p[:3]).as_matrix()
    f = np.exp(p[3])
    return np.array([[f, 0, center[0]], [0, f, center[1]], [0, 0, 1]]) @ r

def project(matrix, delta):
    p = delta @ matrix.T
    return p[:, :2] / p[:, 2, None]

def calibrate(anchors, center):
    cams, pts, uv = [], [], []
    for i, anchor in enumerate(anchors):
        world = list(court_points(anchor['side'])) + [[0, SIDE, 0]]
        for point, px in zip(world, anchor['points']):
            if px is not None:
                cams.append(i)
                pts.append(point)
                uv.append(px)
    cams, pts, uv = np.asarray(cams), np.asarray(pts), np.asarray(uv)
    c = np.array([0., -30., 10.])
    initial = [*c]
    for anchor in anchors:
        z = np.array([anchor['side'] * 10., 0., 0.]) - c
        z /= np.linalg.norm(z)
        x = np.cross(z, [0, 0, 1])
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        initial.extend([*Rotation.from_matrix([x, y, z]).as_rotvec(), np.log(3000.)])

    def residual(x):
        matrices = np.array([camera_matrix(p, center) for p in x[3:].reshape(-1, 4)])
        p = np.einsum('nij,nj->ni', matrices[cams], pts - x[:3])
        return (p[:, :2] / p[:, 2, None] - uv).ravel()

    fit = least_squares(residual, initial, loss='soft_l1', f_scale=4., max_nfev=120)
    return fit.x[:3], fit.x[3:].reshape(-1, 4), np.linalg.norm(residual(fit.x).reshape(-1, 2), axis=1)

def interframe(video):
    cap = cv2.VideoCapture(video)
    ok, image = cap.read()
    if not ok:
        raise RuntimeError('Video could not be decoded')
    height, width = image.shape[:2]
    scale = .625
    def grey(bgr):
        return cv2.cvtColor(cv2.resize(bgr, None, fx=scale, fy=scale), cv2.COLOR_BGR2GRAY)
    prev = grey(image)
    mask = np.full(prev.shape, 255, dtype=np.uint8)
    mask[:int(.08 * mask.shape[0])] = 0
    mask[int(.91 * mask.shape[0]):] = 0
    mask[int(.79 * mask.shape[0]):, int(.72 * mask.shape[1]):] = 0
    y_blocks = np.linspace(0, prev.shape[0], 5, dtype=int)
    x_blocks = np.linspace(0, prev.shape[1], 5, dtype=int)
    transforms = [np.eye(3)]
    quality = [0]
    cv2.setNumThreads(3)
    while True:
        ok, image = cap.read()
        if not ok:
            break
        curr = grey(image)
        # Spread observations across the image so one moving player cannot dominate.
        items = []
        for ya, yb in zip(y_blocks[:-1], y_blocks[1:]):
            for xa, xb in zip(x_blocks[:-1], x_blocks[1:]):
                p = cv2.goodFeaturesToTrack(prev[ya:yb, xa:xb], 40, .004, 7,
                                            mask=mask[ya:yb, xa:xb])
                if p is not None:
                    items.append(p + np.array([xa, ya], np.float32))
        if not items:
            transforms.append(np.eye(3))
            quality.append(0)
            prev = curr
            continue
        p = np.concatenate(items).astype(np.float32)
        q, status, _ = cv2.calcOpticalFlowPyrLK(prev, curr, p, None, winSize=(25,25), maxLevel=3)
        back, back_status, _ = cv2.calcOpticalFlowPyrLK(curr, prev, q, None, winSize=(25,25), maxLevel=3)
        good = status.ravel().astype(bool) & back_status.ravel().astype(bool)
        good &= np.linalg.norm(p[:,0] - back[:,0], axis=1) < 1.0
        p, q = p[good,0] / scale, q[good,0] / scale
        h, inliers = (cv2.findHomography(p, q, cv2.USAC_MAGSAC, 1.7, maxIters=1000)
                      if len(p) >= 4 else (None, None))
        nin = int(inliers.sum()) if inliers is not None else 0
        if nin < 24:
            affine, inliers = (cv2.estimateAffinePartial2D(p, q, ransacReprojThreshold=2.)
                               if len(p) >= 2 else (None, None))
            h = np.vstack([affine, [0,0,1]]) if affine is not None else np.eye(3)
        transforms.append(h / h[2,2])
        quality.append(nin)
        prev = curr
        if len(transforms) % 300 == 0:
            print('Motion frames', len(transforms), flush=True)
    return np.array(transforms), quality, (width, height)

def fit_relative(H, anchor, guess, center, size):
    f = np.exp(guess[3])
    pinhole = np.array([[f,0,center[0]],[0,f,center[1]],[0,0,1]])
    samples = np.array([[u*size[0],v*size[1],1] for u in (.1,.3,.5,.7,.9) for v in (.15,.4,.7,.88)])
    # Sample in the current view to avoid extrapolating across the pan.
    rays = samples @ np.linalg.inv(pinhole @ Rotation.from_rotvec(guess[:3]).as_matrix()).T
    target = project(H @ anchor, rays)
    good = np.isfinite(target).all(axis=1) & (np.abs(target).max(axis=1) < 5000)
    return least_squares(lambda p:(project(camera_matrix(p,center), rays[good])-target[good]).ravel(),
                         guess, max_nfev=12, loss='soft_l1', f_scale=4.).x

def solve_camera(links, frames, anchor_params, size):
    center = np.asarray(size) / 2
    n = len(links)
    result = np.zeros((n,4))
    def walk(start, end, params):
        step = 1 if end > start else -1
        a = camera_matrix(params, center)
        h = np.eye(3)
        progress = [params]
        for i in range(start + step, end + step, step):
            local = links[i] if step == 1 else np.linalg.inv(links[i+1])
            h = local @ h
            h /= h[2,2]
            params = fit_relative(h, a, params, center, size)
            progress.append(params)
        return np.array(progress)
    for a, b, p, q in zip(frames[:-1], frames[1:], anchor_params[:-1], anchor_params[1:]):
        forward = walk(a,b,p)
        backward = walk(b,a,q)[::-1]
        phase = np.linspace(0,1,b-a+1)[:,None]
        phase = phase * phase * (3-2*phase)
        result[a:b+1] = forward*(1-phase) + backward*phase
    if frames[0]:
        result[:frames[0]+1] = walk(frames[0],0,anchor_params[0])[::-1]
    if frames[-1] < n-1:
        result[frames[-1]:] = walk(frames[-1],n-1,anchor_params[-1])
    return gaussian_filter1d(result, .8, axis=0)

def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('video')
    cli.add_argument('observations')
    cli.add_argument('output')
    cli.add_argument('--cached-motion')
    args = cli.parse_args()
    with open(args.observations, encoding='utf-8') as f:
        data = json.load(f)
    source = cv2.VideoCapture(args.video)
    fps = source.get(cv2.CAP_PROP_FPS)
    source.release()
    if fps <= 0:
        raise RuntimeError('Cannot read source frame rate')
    if args.cached_motion:
        cache = np.load(args.cached_motion)
        links, support, size = cache['links'], cache['support'].tolist(), tuple(cache['size'])
    else:
        links, support, size = interframe(args.video)
        np.savez(args.output + '.motion.npz', links=links, support=support, size=size)
    center = np.asarray(size)/2
    C, anchor_params, fit_error = calibrate(data['anchors'], center)
    frames = [x['frame'] for x in data['anchors']]
    params = solve_camera(links, frames, anchor_params, size)
    errors = []
    for row in data['holdouts']:
        m = camera_matrix(params[row['frame']], center)
        selected = [(p, uv) for p, uv in zip(court_points(row['side']), row['points']) if uv is not None]
        xyz, uv = map(np.array, zip(*selected))
        err = np.linalg.norm(project(m, xyz-C) - uv, axis=1)
        errors.extend(err.tolist())
        print('Holdout', row['frame'], np.round(err,1))
    stats = dict(frame_count=len(params), camera_center_m=C.tolist(),
                 fitted_median_px=float(np.median(fit_error)), holdout_n=len(errors),
                 holdout_median_px=float(np.median(errors)), holdout_p95_px=float(np.percentile(errors,95)),
                 holdout_max_px=max(errors), interframe_median_inliers=float(np.median(support[1:])))
    print(stats, flush=True)
    with open(args.output,'w',encoding='utf-8') as f:
        json.dump(dict(center=C.tolist(), size=list(map(int, size)), fps=fps, params=params.tolist(), report=stats), f)

if __name__ == '__main__':
    main()
