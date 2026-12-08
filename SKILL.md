---
name: video-to-blender-blocking
description: Reconstruct an editable Blender scene, camera and animation from an original video using Depth Pro 2 relative depth first. Use for depth-first clay blocking, video matchmove and frame-synchronous validation.
metadata:
  version: "2.2"
---

# 相对深度优先反推 Blender V2.2

用户提供原片即可开始。先用 Depth Pro 2 生成深度视频、与原片同帧的深度图，以及白模阶段读取的浮点相对深度和有效掩码。再结合相对深度与原片证据恢复可编辑的 Blender 相机、场景和动画。按用户要求交付白模与同帧对比。

1. **记录原片时间轴。** 核对分辨率、帧率、PTS、音轨和切点，建立原片、深度帧和 Blender 帧号映射。
2. **先输出相对深度。** 按要求的范围逐帧或分镜推理。按[文件和运行说明](references/relative-depth.md)保存深度视频、帧图、浮点相对深度及有效掩码。模型阶段可用统一名义焦距，实际相机与场景尺度在下一步求解。
3. **对齐相机与相对深度。** 用当前原片的静态点、线和角点求固定光心或移动机位，再用可复核的静态锚点把不同帧的相对深度对齐到同一镜头的场景单位。切镜分别处理。绝对尺度由独立标定或可验证的尺寸给出，证据缺失时保留相对单位。
4. **用相对深度做可编辑白模。** 以深度连续面和突变边区分地面、前景遮挡件、背景、主体和道具。对齐后融合静态面。场线、薄杆、轮廓和重复结构结合原片单独拟合。用原片轮廓、姿态与接触约束主体运动，保持骨架和实体同步显隐，道具独立跟踪。
5. **复开和同帧验收。** 核对原片、深度帧和工程同步。用留出的静态锚点、独立视图或右移机位检查厚度、遮挡和漂移。全片交付核对帧数、切点与原声。独立测试在保存原片解算结果后读取参考白模。

按原片证据选择固定光心体育转播、移动场馆机位或多切镜动画，见[通用和三个案例提示词](references/case-prompts.md)。相机及轨迹求解见[通用反推方法](references/reconstruction-methods.md)。已求得相机与可编辑几何参数时，按[Blender 装配数据说明](references/scene-interchange.md)将结果写入工程。
