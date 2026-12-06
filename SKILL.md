---
name: video-to-blender-blocking
description: Reconstruct an editable Blender camera, scene and animated subjects from one original video. Use for source-video matchmove, white-model reconstruction and frame-synchronous validation.
metadata:
  version: "5.8"
---

# 原片反推 Blender

用户只交原视频即可开始。机位、场景和动作都从当前视频提取，公开的场地尺寸可以作为几何先验。角色模板、相机和观测文件由执行过程生成。用户自愿给出的案例可用于对照验收。

1. **读原片并划分镜头。** 核对分辨率、帧率、PTS、切点和音轨，将原片索引与 Blender 时间轴对齐。根据静态画面的近远视差，区分固定光心的摇移或变焦、移动机位和多切镜。
2. **匹配相机。** 固定机位用静态角点、线或已知地面求共享光心、朝向和焦距。移动镜头从静态特征和可用视差求位姿，再用可见结构统一尺度和朝向。切镜两侧分别拟合。缺少足够视差时，从当前画面确定相对尺度并记录约束。
3. **建成可编辑的场景。** 先做地面和影响遮挡、接触的结构，再搭远景和角色。主体按可见关节建立可编辑骨架或分件。道具独立建模并跟踪。
4. **先跟踪同一人，再求动作。** 用 [SAM 2.1 分割与跟踪](references/sam21-object-masks.md) 得到人物与道具的掩码。篮球分支在关键帧自动发现球员，使用 SAM 2.1 视频掩码传播身份，以独立 ViTPose++ 预测关节。分段后根据原片球衣、掩码重叠和场地位置修复重复身份与短时遮挡。人体落点结合轮廓脚端和地面接触，关节沿原像素射线升三维。道具、腾空和落脚分别核对。深度证据可辅助遮挡或位置约束。
5. **同帧验收。** 复开工程，以原片核对机位、场线、落脚、人物连续性和道具。抽查每镜前后及遮挡最重的片段，记录未观测区间、短插值和明显误差。按请求渲染同帧对比并核验帧数及音轨。

## 对应分支

- **固定机位 NBA 篮球转播**用 [从原片自动重建](references/basketball.md)。从当前视频提取场线和篮圈，在同一机位下用 SAM 2.1、ViTPose++ 和白模装配脚本完成重建。
- **移动机位、非标准场地、非人主体或多切镜**按 [通用反推方法](references/reconstruction-methods.md) 求解，再用 [Blender 装配数据说明](references/scene-interchange.md) 组装。该分支根据视频逐镜选择证据和代理结构，必要的中间数据在工作目录里生成。
