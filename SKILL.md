---
name: video-to-blender-v8-1
description: Reconstruct an editable Blender scene from original footage using continuous-shot prompts and synchronized relative-depth evidence. Use for V8.1 video-to-Blender, depth-assisted camera framing, actor and prop placement, or 原片提示词加相对深度重建.
metadata:
  version: "8.1"
---

# 原片提示词与相对深度辅助 Blender 重建 V8.1

以原片的真实剪辑划分镜头。每镜写从开头到结尾的连续提示词，并记录人物动作、物体、构图、镜头运动与观测帧。把这些观察用于 Blender 建模之前的布置方案。已有 V8 时可以将它作为精修初值，同时保留用于评估的原始成片。

1. **确定时间轴与提示词。** 用 `scripts/scan_video.py` 查硬切并人工确认。追摇、闪光和短遮挡保留为镜内节拍。记录原片 SHA-256 和零基、左闭右开帧区间。提示词含全片描述、每镜相机变化、逐角色动作和空间物体。用 `scripts/check_prompts.py` 校验覆盖。
2. **逐镜生成相对深度。** 用 `python scripts/infer_depth.py SOURCE SHOT_PROMPTS MODEL_SRC WEIGHTS OUTPUT`。使用已配置的 CUDA PyTorch、OpenCV、Depth Pro 2 L 源码和权重。每个镜头独立进行时序推理，保存每帧浮点相对深度、同帧预览图与清单。数值按每帧有效深度中位数归一化，越小表示越近。
3. **测量几何证据。** 回到原片确认地面、屋顶、门框和道具的像素区域，并看对应深度。用 `scripts/measure_depth.py` 记录邻域的深度分位数、同帧深度比和候选地面倾角。地面采样覆盖多个位置并避开人物、天空和深度断边。深度法线使用当前像素焦距估计，应用时同时核对原片的构图和遮挡线索。跨帧尺度来自同镜头的重复地标、已知尺寸或代理地面，镜头之间分别处理。
4. **用 Blender Skill 修订。** 用 blender-core、scene-setup、animation、rendering 和 asset-qa。记录受证据影响的对象坐标、大小、遮挡顺序和相机取景，以及只依据原片构图做出的修订。保留可编辑的几何、镜头切换和动作。使用近、远点比值或平面锚点回投时，结合动作接触和碰撞检查。对模型深度含混的边带，使用原片可见证据与原布置。
5. **重开文件和全片核验。** 检查镜头切换、目标物、人物入画、地面接触及关键遮挡。逐帧渲染。已有 V8 基线时，用 `scripts/compare_depth.py` 将原片、深度、V8 和 V8.1 逐帧拼接，保留原音轨。报告参数依据、已改善的位置和仍可见的误差。可按[数据约定](references/depth-evidence.md)保存可复核的证据和每镜调整记录。
