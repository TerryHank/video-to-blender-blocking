"""Refine short camera-orientation windows against source-image static landmarks."""

import argparse
import json
from pathlib import Path

import numpy as np


def rotation(v):
    x, y, z = v
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    theta = np.linalg.norm(v)
    if theta < 1e-8:
        return np.eye(3) + skew
    return np.eye(3) + np.sin(theta) / theta * skew + (1 - np.cos(theta)) / theta**2 * (skew @ skew)


def weights(knots, frames):
    # Each interval has zero slope at its endpoints, including the splice onto the prior.
    right = np.clip(np.searchsorted(knots, frames, side="right"), 1, len(knots) - 1)
    left = right - 1
    t = (frames - knots[left]) / (knots[right] - knots[left])
    t = t * t * (3 - 2 * t)
    basis = np.zeros((len(frames), len(knots)))
    basis[np.arange(len(frames)), left] = 1 - t
    basis[np.arange(len(frames)), right] = t
    return basis[:, 1:-1]


def view_points(poses, K, pixels, offsets):
    output = []
    for (f, name, world, xy, axes), delta in zip(pixels, offsets):
        prior = poses[f]
        view = rotation(delta).T @ prior[:3, :3].T @ (world - prior[:3, 3])
        if view[2] <= 0.02:
            raise ValueError(f"{name} at frame {f} projects behind the camera")
        p = K[f] @ view
        output.append((p[:2] / p[2] - xy) * axes)
    return np.array(output).reshape(-1, 2)


def peak_step(poses):
    a = poses[:-1, :3, :3]
    b = poses[1:, :3, :3]
    cos = (np.sum(a * b, axis=(1, 2)) - 1) / 2
    return round(float(np.rad2deg(np.arccos(np.clip(cos, -1, 1))).max()), 5)


def refine_window(poses, K, xyz, scale, window):
    knots = np.array(window["knots"], dtype=int)
    if len(knots) < 3 or not np.all(np.diff(knots) > 0) or knots[0] < 0 or knots[-1] >= len(poses):
        raise ValueError("Window needs increasing in-range start, interior and end knots")

    def observations(label):
        mask = {"xy": [1, 1], "x": [1, 0], "y": [0, 1]}
        rows = [(p["frame"], p["name"], xyz[p["name"]], np.array(p["xy"]) * scale,
                 mask[p.get("axes", "xy")]) for p in window[label]]
        if any(not knots[0] <= f <= knots[-1] for f, *_ in rows):
            raise ValueError(f"{label} lies outside the window")
        return rows

    train = observations("fit")
    holdout = observations("holdout")
    if ({(f, name) for f, name, *_ in train} & {(f, name) for f, name, *_ in holdout}
            or not train or not holdout):
        raise ValueError("Fit and holdout need separate observations")
    design = weights(knots, np.array([obs[0] for obs in train]))
    variables = np.zeros(3 * (len(knots) - 2))

    def residual(p):
        interior = p.reshape(-1, 3)
        observed = view_points(poses, K, train, design @ interior).ravel()
        padded = np.vstack((np.zeros(3), interior, np.zeros(3)))
        prior = (interior * [270, 270, 460]).ravel()
        variation = (np.diff(padded, axis=0) * 210).ravel()
        return np.r_[observed, prior, variation]

    for _ in range(12):
        r = residual(variables)
        jac = np.stack([(residual(variables + direction * 1e-5) - r) / 1e-5
                        for direction in np.eye(len(variables))], axis=-1)
        w = np.ones_like(r)
        w[:2 * len(train)] = (1 + (r[:2 * len(train)] / 14) ** 2) ** -0.25
        step = np.linalg.lstsq(jac * w[:, None], -r * w, rcond=None)[0]
        variables += step
        if np.linalg.norm(step) < 1e-7:
            break

    indexes = np.arange(knots[0], knots[-1] + 1)
    deltas = weights(knots, indexes) @ variables.reshape(-1, 3)
    clip = poses[indexes].copy()
    for i, delta in enumerate(deltas):
        clip[i, :3, :3] = clip[i, :3, :3] @ rotation(delta)

    def compare(rows):
        zeros = np.zeros((len(rows), 3))
        before = view_points(poses, K, rows, zeros)
        after = view_points(poses, K, rows, deltas[[f - knots[0] for f, *_ in rows]])
        return [{"frame": f, "landmark": label,
                 "before_px": round(float(np.linalg.norm(p)), 3),
                 "after_px": round(float(np.linalg.norm(q)), 3)}
                for (f, label, *_), p, q in zip(rows, before, after)]

    return indexes, clip, {
        "knots": knots.tolist(), "fit": compare(train), "holdout": compare(holdout),
        "max_correction_degrees": round(float(np.rad2deg(np.linalg.norm(deltas, axis=1).max())), 4),
        "largest_one_frame_turn_deg": [peak_step(poses[indexes]), peak_step(clip)],
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("initial", "marks", "output", "report"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    marks = json.loads(args.marks.read_text(encoding="utf-8"))
    with np.load(args.initial, allow_pickle=False) as inp:
        original = dict(inp)
    poses = original["c2w"].astype(float)
    K = original["K_rgb"]
    if not len(poses) or poses.shape != (len(K), 4, 4) or K.shape[1:] != (3, 3):
        raise ValueError("Invalid c2w or K_rgb shape")
    if "frame0" in original and not np.array_equal(original["frame0"], np.arange(len(poses))):
        raise ValueError("Expected consecutive zero-based source frames")
    scale = np.array(original["source_size"]) / np.array(marks["mark_size"])
    xyz = {name: np.array(point) for name, point in marks["world"].items()}
    output = poses.copy()
    reports = []
    last = -1
    for window in sorted(marks["windows"], key=lambda w: w["knots"][0]):
        frames, clip, report = refine_window(poses, K, xyz, scale, window)
        if frames[0] < last:
            raise ValueError("Rotation windows must not overlap")
        output[frames] = clip
        reports.append(report)
        last = frames[-1]
    original["c2w"] = output
    original["w2c"] = np.linalg.inv(output)
    np.savez_compressed(args.output, **original)
    holdout = [row for report in reports for row in report["holdout"]]
    median = [round(float(np.median([row[key] for row in holdout])), 3)
              for key in ("before_px", "after_px")]
    report = {"source_size": original["source_size"].tolist(), "source_frame_count": len(output),
              "holdout_count": len(holdout), "holdout_median_px_before_after": median,
              "windows": reports}
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
