"""Write two editable camera paths into the open Blender scene."""

import argparse
import json
from pathlib import Path
import sys

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector
import numpy as np


def bake(scene, evidence, right_meters):
    width, height = map(int, evidence["source_size"])
    poses, K = evidence["c2w"], evidence["K_rgb"]
    lens_ratio = float(np.median(K[:, 0, 0] / K[:, 1, 1]))
    scene.render.pixel_aspect_x = max(1, 1 / lens_ratio)
    scene.render.pixel_aspect_y = max(1, lens_ratio)
    scene.render.resolution_x, scene.render.resolution_y = width, height
    scene.render.fps = round(float(evidence["fps"]))
    scene.render.fps_base = scene.render.fps / float(evidence["fps"])
    scene.frame_start, scene.frame_end = 1, len(poses)
    group = bpy.data.collections.new("V8.2 Camera Paths")
    scene.collection.children.link(group)
    objects = []
    basis = Matrix.Diagonal((1, -1, -1, 1))
    edit = bpy.context.preferences.edit
    before = edit.keyframe_new_interpolation_type
    try:
        edit.keyframe_new_interpolation_type = "LINEAR"
        for name, offset in (("V8.2 Source Camera", 0), ("V8.2 Right Camera", right_meters)):
            lens = bpy.data.cameras.new(name)
            lens.sensor_fit, lens.sensor_width = "HORIZONTAL", 36
            lens.clip_start, lens.clip_end = 0.065, 350
            obj = bpy.data.objects.new(name, lens)
            group.objects.link(obj)
            obj.rotation_mode = "QUATERNION"
            obj["offset_right_world_units"] = offset
            previous = None
            for frame, (position, k) in enumerate(zip(poses, K), 1):
                matrix = Matrix(position.tolist()) @ basis
                quaternion = matrix.to_quaternion()
                if previous is not None and quaternion.dot(previous) < 0:
                    quaternion.negate()
                previous = quaternion.copy()
                obj.rotation_quaternion = quaternion
                obj.location = matrix.translation + offset * matrix.col[0].to_3d()
                lens.lens = float(k[0, 0]) * lens.sensor_width / width
                lens.shift_x = (width / 2 - float(k[0, 2])) / width
                lens.shift_y = (float(k[1, 2]) - height / 2) * lens_ratio / width
                for field in ("location", "rotation_quaternion"):
                    obj.keyframe_insert(field, frame=frame)
                for field in ("lens", "shift_x", "shift_y"):
                    lens.keyframe_insert(field, frame=frame)
            objects.append(obj)
    finally:
        edit.keyframe_new_interpolation_type = before
    scene.camera = objects[0]
    scene.frame_set(1)
    return objects


def verify(scene, evidence, cameras, right_meters):
    poses, K = evidence["c2w"], evidence["K_rgb"]
    width, height = map(int, evidence["source_size"])
    checks = []
    for index in sorted(set(np.linspace(0, len(poses) - 1, min(len(poses), 12), dtype=int))):
        scene.frame_set(int(index) + 1)
        left, right = cameras
        centre = np.array(left.matrix_world.translation)
        offset = np.array(right.matrix_world.translation) - centre
        forward = -np.array(left.matrix_world.col[2])[:3]
        k = K[index]
        world = poses[index, :3, :3] @ [0, 0, 10] + poses[index, :3, 3]
        v = world_to_camera_view(scene, left, Vector(world))
        checks.append({
            "source_frame": int(index),
            "position_error": float(np.linalg.norm(centre - poses[index, :3, 3])),
            "forward_error": float(np.linalg.norm(forward - poses[index, :3, 2])),
            "right_offset_error": float(np.linalg.norm(offset - right_meters * poses[index, :3, 0])),
            "principal_point_error_px": float(np.linalg.norm([v.x * width - k[0, 2],
                                                              (1 - v.y) * height - k[1, 2]])),
        })
    scene.frame_set(1)
    return {"frame_count": len(poses), "camera_names": [obj.name for obj in cameras],
            "source_frame0_blender_frame": [0, 1], "reopened_audit_frames": checks}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("evidence", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--right-meters", type=float, default=3)
    cli.add_argument("--check", action="store_true", help="Audit the same named cameras in a reopened file")
    args = cli.parse_args(sys.argv[sys.argv.index("--") + 1:])
    scene = bpy.context.scene
    with np.load(args.evidence, allow_pickle=False) as data:
        evidence = dict(data)
    if args.check:
        cameras = [scene.objects[name] for name in ("V8.2 Source Camera", "V8.2 Right Camera")]
    else:
        cameras = bake(scene, evidence, args.right_meters)
    verification = verify(scene, evidence, cameras, args.right_meters)
    print("CAMERA_AUDIT " + json.dumps(verification), flush=True)
    if not args.check:
        bpy.context.preferences.filepaths.save_version = 0
        bpy.ops.wm.save_as_mainfile(filepath=str(args.output.resolve()))


if __name__ == "__main__":
    main()
