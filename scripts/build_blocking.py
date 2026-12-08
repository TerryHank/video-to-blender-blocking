import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Matrix


def set_keys(obj, entries, mapping):
    for entry in entries:
        for field, attr in mapping:
            if field in entry:
                value = entry[field]
                if field == "rotation_deg":
                    value = [math.radians(x) for x in value]
                setattr(obj, attr, value)
                obj.keyframe_insert(attr, frame=entry["frame"])


def make_object(scene, row, objects, materials):
    name = row["name"]
    if name in objects:
        raise ValueError(f"Object name is repeated: {name}")
    shape = row.get("shape", "box")
    if shape == "empty":
        obj = bpy.data.objects.new(name, None)
        obj.empty_display_size = 0.25
    else:
        if shape == "box":
            bpy.ops.mesh.primitive_cube_add(size=1)
        elif shape == "cylinder":
            bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=.5, depth=1)
        elif shape == "sphere":
            bpy.ops.mesh.primitive_uv_sphere_add(radius=.5)
        else:
            raise ValueError(f"Unknown primitive: {shape}")
        obj = bpy.context.object
        obj.name = name
        obj.data.name = name
        obj.data.transform(Matrix.Diagonal((*row["size"], 1.0)))
        tone = row.get("tone", .72)
        if tone not in materials:
            mat = bpy.data.materials.new(f"Clay {tone:g}")
            mat.diffuse_color = (tone, tone, tone, 1)
            materials[tone] = mat
        obj.data.materials.append(materials[tone])
        if row.get("bevel", 0) > 0:
            bevel = obj.modifiers.new("Edge bevel", "BEVEL")
            bevel.width = row["bevel"]
            bevel.segments = 2

    group_name = row.get("collection", "Scene")
    group = scene.collection.children.get(group_name)
    if group is None:
        group = bpy.data.collections.new(group_name)
        scene.collection.children.link(group)
    for previous in list(obj.users_collection):
        previous.objects.unlink(obj)
    group.objects.link(obj)
    if "parent" in row:
        obj.parent = objects[row["parent"]]
    obj.location = row.get("location", (0, 0, 0))
    obj.rotation_euler = [math.radians(v) for v in row.get("rotation_deg", (0, 0, 0))]
    set_keys(obj, row.get("keys", []),
             (("location", "location"), ("rotation_deg", "rotation_euler")))
    objects[name] = obj


def make_shots(scene, shots):
    group = bpy.data.collections.new("Cameras")
    scene.collection.children.link(group)
    starts = [s["start"] for s in shots]
    if not starts or starts[0] != 1 or starts != sorted(set(starts)):
        raise ValueError("Shots must start at frame 1 with unique increasing start frames")
    for shot in shots:
        name = shot["name"]
        data = bpy.data.cameras.new(name)
        data.clip_start = .03
        camera = bpy.data.objects.new(name, data)
        group.objects.link(camera)
        data.sensor_fit = "HORIZONTAL"
        data.sensor_width = 36
        keys = shot["keys"]
        if keys[0]["frame"] != shot["start"]:
            raise ValueError(f"{name} requires a camera key at its starting frame")
        solved = "camera_to_world_cv" in keys[0]
        previous_rotation = None
        if solved:
            camera.rotation_mode = "QUATERNION"
        else:
            target = bpy.data.objects.new(name + " | Aim", None)
            target.empty_display_size = .22
            group.objects.link(target)
            track = camera.constraints.new("TRACK_TO")
            track.target = target
            track.track_axis = "TRACK_NEGATIVE_Z"
            track.up_axis = "UP_Y"

        for key in keys:
            frame = key["frame"]
            if solved:
                pose = Matrix(key["camera_to_world_cv"]) @ Matrix.Diagonal((1, -1, -1, 1))
                camera.location = pose.to_translation()
                rotation = pose.to_quaternion()
                if previous_rotation is not None:
                    rotation.make_compatible(previous_rotation)
                previous_rotation = rotation.copy()
                camera.rotation_quaternion = rotation
                camera.keyframe_insert("rotation_quaternion", frame=frame)
            else:
                camera.location = key["position"]
                target.location = key["target"]
                target.keyframe_insert("location", frame=frame)
            data.lens = key["lens_mm"]
            data.shift_x = key.get("shift_x", 0)
            data.shift_y = key.get("shift_y", 0)
            camera.keyframe_insert("location", frame=frame)
            for prop in ("lens", "shift_x", "shift_y"):
                data.keyframe_insert(prop, frame=frame)
        marker = scene.timeline_markers.new(name, frame=shot["start"])
        marker.camera = camera
        if shot["start"] == 1:
            scene.camera = camera


def main():
    brief, output = map(Path, sys.argv[sys.argv.index("--") + 1:])
    spec = json.loads(brief.read_text(encoding="utf-8"))
    if bpy.data.filepath:
        raise ValueError("Open the builder in a new Blender process")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.name = spec["title"]
    scene.unit_settings.system = spec.get("unit_system", "METRIC")
    scene.frame_start, scene.frame_end = 1, spec["frames"]
    scene.render.fps = spec["fps"]
    scene.render.fps_base = spec.get("fps_base", 1)
    scene.render.pixel_aspect_x, scene.render.pixel_aspect_y = spec.get("pixel_aspect", (1, 1))
    scene.render.resolution_x, scene.render.resolution_y = spec["resolution"]
    scene.render.resolution_percentage = 100
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = "//frames/frame_"
    shade = scene.display.shading
    shade.light = "STUDIO"
    shade.color_type = "MATERIAL"
    shade.show_shadows = True
    shade.show_cavity = True
    shade.cavity_type = "BOTH"
    shade.background_type = "WORLD"
    if scene.world is None:
        scene.world = bpy.data.worlds.new("Clay backdrop")
    scene.world.color = (.105, .105, .105)
    bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"

    objects, materials = {}, {}
    for row in spec["objects"]:
        make_object(scene, row, objects, materials)
    make_shots(scene, spec["shots"])
    for mark in spec.get("markers", []):
        scene.timeline_markers.new(mark["label"], frame=mark["frame"])
    note = bpy.data.texts.new("Video reconstruction")
    note.write(spec["description"] + "\n")
    if spec.get("assumptions"):
        note.write("\n制作假设\n" + "\n".join(spec["assumptions"]) + "\n")

    scene.frame_set(1)
    for area in bpy.context.window.screen.areas:
        if area.type == "VIEW_3D":
            area.spaces.active.region_3d.view_perspective = "CAMERA"
            area.spaces.active.shading.color_type = "MATERIAL"
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(output.resolve()))
    print(f"Saved {output}: {scene.frame_end} frames at {scene.render.fps} fps", flush=True)


if __name__ == "__main__":
    main()
