# 把视频推断结果装配进 Blender

`scripts/build_blocking.py` 是可选的 Blender 装配工具。运行前由执行者从参考视频求得场景和相机，再写入内部 JSON。工具将测得的相机矩阵、代理几何和动画写入新工程。

- 顶层 `title`、`description` 记录镜头和具体视频输入。`fps`、`frames`、`resolution` 定义时间轴与画面尺寸。可选 `fps_base` 记录分数帧率分母，`pixel_aspect` 为 Blender 像素宽高比，`assumptions` 写明尺度和遮挡近似。Blender 帧从 1 开始。
- `objects` 逐项使用唯一 `name` 与 `collection`。代理形状 `shape` 可用 `box`、`cylinder`、`sphere`、`empty`。用 `size`、`location`、可选 `rotation_deg` 描述恢复尺寸和姿态。`parent` 在列表中先定义，子物体变换使用局部坐标。`keys` 每项可给出 `frame` 及 `location` 或 `rotation_deg`，由视觉跟踪或代理运动计算。
- `shots` 逐项使用 `name`、`start`、`keys`。首镜从第 1 帧开始，`keys[0].frame` 和对应镜头起始一致。精确相机关键帧使用 `frame`、`camera_to_world_cv`（4×4 行数组）、`lens_mm` 和按需要的 `shift_x`、`shift_y`。同一镜头内每帧使用相同的字段。依据可见构图人工匹配的代理镜头也可用 `position`、`target`、`lens_mm`，在工程标明推定。
- 可选 `markers` 按 `frame`、`label` 标记切点、遮挡和接触等核验位置。Blender 会保存相机切镜标记和输入说明。

```text
blender -b --factory-startup --python-exit-code 1 --python <skill>/scripts/build_blocking.py -- recovered.json scene.blend
blender -b scene.blend --python-exit-code 1 -o //frames/frame_ -F PNG -a
```

复杂网格、骨骼蒙皮、逐镜头畸变或光学设置可以直接用 Blender 数据接口扩展。渲染后用当前源片进行同帧复核。
