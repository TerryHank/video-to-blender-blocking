---
name: video-to-blender-v8
description: Recover full-clip and continuous-shot prompts from an original video, then use those prompts to build an editable Blender scene and a synchronized render. Use for video-to-prompt, shot boundaries, cinematography breakdown, prompt-driven blocking, or 原片逐镜反推提示词再搭 Blender.
metadata:
  version: "8.0"
---

# 原片逐镜反推提示词与 Blender 重建 V8

使用原片确定镜头切换、构图、空间线索和动作。把提示词作为观察与建模之间的交付物。每个连续镜头都有覆盖从首帧到末帧的完整描述。

## 1. 先确认剪辑

- 记录输入哈希、源帧号、流帧率、显示时间戳、音轨和解码帧数。用 ffprobe 复核。VFR 以显示时间戳为时间依据并在交付中记录取样映射。
- 执行 `python scripts/scan_video.py source.mp4 review`，查看 `cuts_*.jpg` 和 `timeline.jpg`。脚本依赖 OpenCV 与 NumPy，变化分数用于定位复核区间。
- 逐个确认剪辑边界前后两侧。追摇、闪光、遮挡、失焦及加减速继续放在当前镜头，作为镜内节拍。相位突变、动作或视点有明确拼接时才开下一段。短镜头也保留。帧边界用左闭右开的 `[start,end)`。
- 用已确认的边界加 `--cuts` 再采样开场、过渡和收尾。对难辨的交界加 `--around` 观察相邻帧。未发现切换的素材用一个覆盖全部帧的镜头。

## 2. 在建立 Blender 对象前先写提示词

- 给全片一段总体提示词。说明连续场景或空间关系、角色与行动目标、主要道具、风格、光线以及剪辑节奏。
- 每镜一段可独立使用的连续提示词。写明原片帧区间和时间、开场构图、动作与物体、末帧构图和剪接关系。人物按身份写脚步、躯干、手、头和视线的可见变化，特别注明与道具的抓握、释放和遮挡。物体按画面位置和前中远景写明轮廓、材质、朝向及是否随动作改变。
- 给每镜单独写运镜。描述开场机高、朝向、远近景别，镜内的推拉、摇移、升降、跟随、抖动、滚转和结束构图。使用地标与前后景视差来支持位移。没有足够证据时，以画面变化描述景别与焦距的不确定性。给主要动作和运镜变化附原片帧号。
- 在同一份数据中写可建模的转译。提供地物和角色 ID、相对尺寸和站位、角色起中末状态、相机锚点、遮挡顺序。区分画面观察、由观察估计的尺寸/移动，以及构造背侧时的设计假设。
- 按[提示词文件约定](references/shot-prompt.md)写机器可读数据与人读稿。用 `scripts/check_prompts.py` 校验镜头连续覆盖和节拍顺序。

## 3. 使用 Blender Skill 搭建

- 用 blender-core 路由到 scene-setup、animation、rendering 和 asset-qa。以分镜提示词的地物与动作锚点建立可编辑网格、独立摄影机和动画。在道具、角色根和相机中记录对应镜头 ID。共享角色有固定资产 ID 及一致尺寸。源片用于先前观察和之后的审片。
- 始末姿态、运动方向、接地、近远物体遮挡和光线关系优先。切换点绑定明确相机。看不见的背侧采用可编辑的构造形状，并记录假设。
- 先看各镜头首中末与切前后的实际合成，修复错用相机、穿地、夹在镜头后的主体和丢帧。使用源音轨。使用 FFmpeg/ffprobe 的环境里，`python scripts/compare_video.py source.mp4 shot_prompts.json frames deliver` 将 `v8_0001.png` 起的 Blender 图像序列与原片同帧拼接。多个机位分别显式指定并验证差异。
- 保存逐镜提示词及全片提示词、可编辑工程、对比视频和核验记录。报告真实镜头数、输出帧数、音轨和画面限制。
