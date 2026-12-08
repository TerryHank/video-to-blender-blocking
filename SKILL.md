---
name: video-to-blender-v8-2
description: Refine original-video camera motion by shot using static landmarks, synchronized relative depth, and held-out reprojection. Use for V8.2 运镜精修, video matchmove, editable Blender cameras, and matched-camera or translated-camera reconstruction review.
metadata:
  version: "8.2"
---

# 原片运镜精修 V8.2

以 V8.1 的逐镜提示词、原片轨迹和相对深度为基础。把静态几何、相机内外参、动态人物和道具分开求解。工程和对比视频应当引用同一时间轴与相机文件。

1. **确认帧号与镜头。** 用 `scripts/scan_video.py` 找切镜候选，回看原片确认。记录 SHA-256、时间戳、帧率、画面大小和零基帧区间。逐镜描述开头、中段和收尾的运镜、人物动作以及空间物体，用 `scripts/check_prompts.py` 校验提示词。根据视差判断固定光心、变焦、转头或真实机位移动。
2. **建立初解和几何。** 从原片获得相机内外参，记录求解器和尺度证据。已有同一原片的可信解时可作初值，核对哈希和坐标。可使用 `scripts/infer_depth.py` 生成逐帧相对深度，用 `scripts/measure_depth.py` 核对地面及遮挡关系。用相对深度、重复地标或已知尺寸构建地面和静态物件。先固定用于本轮相机验证的几何。角色和观众位置来自独立跟踪，按需要重新投影验证。
3. **局部精修运镜。** 先选择可跨帧确认的球门、场线、门框等静态锚点。保留部分帧或地标用于独立验收。在已有位移和焦距、当前观测主要约束取景时，用 `scripts/refine_motion.py` 拟合连续的局部旋转。短窗口首末平滑回接初解。具备横跨多个深度平面的平移证据或明确变焦时，应使用相应的位姿与内参求解器。输入格式和指标见[运镜精修](references/camera-refinement.md)。
4. **写入可编辑工程并渲染。** 将原运镜和沿逐帧相机右轴平移的机位写为独立动画，保留人物与场景的位置关系。Blender 可使用 `scripts/bake_blender_camera.py` 将同一批逐帧内外参写为相机关键帧。Video2ThreeJS 可用逐帧外参、`fx/fy/cx/cy` 和源画面大小建立相同的投影矩阵。对比时检查进出通道、掠过细杆、急转、遮挡和场线重合。
5. **核对交付。** 复开工程核对相机帧数、首末帧和机位间距。用同一批留出地标报告精修前后像素误差，并标出有新观测支持的时间段。成片保留源音轨和真实帧映射，报告几何、人体轨迹与未观测表面的限制。附带的白模由用户作为参考时，在保留原片求解结果后做对照。

逐镜提示词格式见[镜头提示词](references/shot-prompt.md)，逐帧相对深度与取样约定见[深度证据](references/depth-evidence.md)。
