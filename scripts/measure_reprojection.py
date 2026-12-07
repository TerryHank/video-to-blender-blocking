import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector


def surface_hit(scene, camera, graph, pixel, width, height, static_names):
    corners = camera.data.view_frame(scene=scene)
    xs = [c.x for c in corners]
    ys = [c.y for c in corners]
    u, v = pixel
    x = min(xs) + (max(xs) - min(xs)) * u / width
    y = max(ys) - (max(ys) - min(ys)) * v / height
    transform = camera.matrix_world
    if camera.data.type == "ORTHO":
        origin = transform @ Vector((x, y, 0))
        direction = transform.to_3x3() @ Vector((0, 0, -1))
    else:
        origin = transform.translation
        direction = transform.to_3x3() @ Vector((x, y, corners[0].z))
    hit, loc, _, _, obj, _ = scene.ray_cast(
        graph, origin, direction.normalized(), distance=camera.data.clip_end
    )
    if not hit or obj.hide_render or obj.type != "MESH":
        return None
    if static_names and obj.name not in static_names:
        return None
    return loc, obj.name


def report_stats(errors, total):
    stats = {"total": total, "projected": len(errors),
             "coverage": len(errors) / total if total else None}
    for q in (50, 90):
        stats[f"p{q}_px"] = float(np.percentile(errors, q)) if errors else None
    return stats


def measure(spec, scene):
    width, height = spec["width"], spec["height"]
    scene.render.resolution_x, scene.render.resolution_y = width, height
    scene.render.resolution_percentage = 100
    offset = spec.get("frame_offset", scene.frame_start)
    static_names = set(spec.get("static_objects", []))
    by_shot = {}
    samples = {}
    pairs = []

    for pair_index, pair in enumerate(spec["pairs"]):
        a, b = pair["a"], pair["b"]
        shot = str(pair.get("shot", "default"))
        start, stop = pair["p"], pair["q"]
        if not all(scene.frame_start <= f + offset <= scene.frame_end for f in (a, b)):
            raise ValueError(f"Frame pair {a}–{b} falls outside the scene timeline")
        if len(start) != len(stop):
            raise ValueError(f"Frame pair {a}–{b} has unequal point lists")
        scene.frame_set(a + offset)
        bpy.context.view_layer.update()
        graph = bpy.context.evaluated_depsgraph_get()
        camera = scene.camera.evaluated_get(graph)
        hits = [surface_hit(scene, camera, graph, pixel, width, height, static_names) for pixel in start]

        scene.frame_set(b + offset)
        bpy.context.view_layer.update()
        graph = bpy.context.evaluated_depsgraph_get()
        camera = scene.camera.evaluated_get(graph)
        errors = []
        for i, (hit, target) in enumerate(zip(hits, stop)):
            if hit is None:
                continue
            point, name = hit
            uv = world_to_camera_view(scene, camera, point)
            if uv.z <= 0:
                continue
            px, py = uv.x * width, (1 - uv.y) * height
            error = math.hypot(px - target[0], py - target[1])
            if not math.isfinite(error):
                continue
            errors.append(error)
            samples[f"{pair_index}:{i}"] = {
                "px": error, "object": name,
                "outside_frame": not (0 <= uv.x <= 1 and 0 <= uv.y <= 1),
            }

        pairs.append({"a": a, "b": b, "shot": shot, **report_stats(errors, len(start))})
        group = by_shot.setdefault(shot, {"errors": [], "total": 0})
        group["errors"].extend(errors)
        group["total"] += len(start)

    worst = sorted((row for row in pairs if row["p90_px"] is not None),
                   key=lambda row: row["p90_px"], reverse=True)[:5]
    return {"resolution": [width, height],
            "overall": report_stats([x["px"] for x in samples.values()], sum(r["total"] for r in pairs)),
            "shots": {k: report_stats(v["errors"], v["total"]) for k, v in by_shot.items()},
            "worst_pairs": worst, "pairs": pairs, "samples": samples}


def main():
    observations, output = map(Path, sys.argv[sys.argv.index("--") + 1:])
    spec = json.loads(observations.read_text(encoding="utf-8-sig"))
    scene = bpy.data.scenes[spec["scene"]] if "scene" in spec else bpy.context.scene
    bpy.context.window.scene = scene
    summary = measure(spec, scene)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary["overall"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
