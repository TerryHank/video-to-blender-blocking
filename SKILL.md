---
name: video-to-blender-blocking
description: Reconstruct an editable Blender scene, camera motion, and subject animation from a user-supplied reference video. Use for video-to-Blender matchmove, clay blocking, shot reconstruction, and frame-synchronous validation.
metadata:
  version: "5.3"
---

# 参考视频反推 Blender

用户提供参考视频即可开始。相机、场景和动作从当前素材取证。给出的标定、尺寸和焦段可作为约束。白模交付按 [制作与验收标准](references/delivery-standard.md) 自检。对按本标准验收的生产白模，记录人工制作、授权和复核证据；自动试制单列其状态。用户要求达到参考案例质量时，粗模完成后按 [参考案例验收与精修](references/reference-match-acceptance.md) 逐项校正和记录差距。

## 通用反推流程

1. **建立时间轴。** 核对分辨率、帧率、PTS、音轨和切点，建立原片与 Blender 帧号映射。用静态近远景视差区分固定光心、移动机位和切镜。留出首尾、急转、变焦、遮挡和出入画附近的核验帧。
2. **相机与坐标。** 从静态背景取点、线、角点，避开运动主体。按机位类型求相机，统一世界坐标和尺度。用可见固定结构校正机位、焦距与漂移；切点分开校对构图、速度和遮挡。少视差镜头标记采用的相对机位与空间约束。见 [闪光与场地机位校准](references/court-camera-calibration.md) 处理曝光闪光、Omega 初值与固定机位的场线篮架约束。
3. **场景和主体。** 从原片列出影响构图、遮挡、支撑、交互与透视的固定、可动物件。固定结构稳定并可独立编辑。保留前中后景及光源位置，需要轴向位置、遮挡或局部关节深度时，按 [视频深度辅助流程](references/depth-assisted-workflow.md) 取证。主体按作用与动作选统一的模型等级，采用角色色板并跨镜保持身份、比例、颜色和体态。
4. **连续动作。** 按实例跟踪轮廓、关节和关键道具。根运动、局部姿态与支撑/离地证据写入可编辑层级。持续匹配原片到每镜末尾，核对翻转、手脚、视线、附着、遮挡和出入画。注明不可见部分与插值。体育广角远景采用 [专项目标与连续证据](references/specialized-sports-observation.md) 补齐球员、裁判、篮圈与小球。
5. **定位尾部误差。** 把结构、姿态和关键事件投回原片，按原分辨率记录留出点 P50、P90 和可投影覆盖率。发现集中偏差时分别查相机、结构和动作，再复核。区分时间轴和空间关系问题。
6. **渲染与自检。** 复开工程，按源帧全段渲染。对比采用上原片下白模，保留对应音轨。检查短边、帧率、码率、音频、切点、帧数、时长和画面稳定性，特别逐帧检查片尾最后一秒。以统一 ID 打包原片、白模、对比和工程，验收证据置于包外。

详见 [机位、结构、动作与精修](references/reconstruction-methods.md)、[Blender 装配](references/scene-interchange.md) 和 [重投影核验](references/reprojection-audit.md)。

对于固定机位的 NBA 篮球转播，v5.1 的[原片重跑与镜头稳定核验](references/broadcast-v51.md)覆盖场线标定、逐帧姿态、小球缺测补查及全片同帧比较。

广角篮球转播使用 [v5.2 深度定位与镜头复核](references/broadcast-v52.md)，对应脚本为 scripts/run_broadcast_v52.py。

当画面中球员反复消失、重复出现或手脚突跳时，按 [v5.3 人物连续性](references/broadcast-v53.md) 重建并重新核验。
