# 十条技术路径与 V7 组合

先写清每项的输入、实际入口、输出范围和是否共享相机。短镜头用于路径对照。全片任务使用完整时间轴与连续性检查。项目需要的模型和服务以实际仓库说明及本机环境为准。

| 路线 | 可执行的实验单元 | 视觉检查 |
|---|---|---|
| AI Film Set Reconstruction | 长镜头布景、稳定地标、演员走位、镜头内道具与灯位 | 球门、通道、相机穿越和前后遮挡。 [上游](https://github.com/Henglu1129/ai-film-set-reconstruction) |
| AgentSTAR | 原片实例遮罩、相机和时序输入，构造可分件模型并反复对齐渲染 | 车身与车轮保持同一身份，屏幕轮廓和关节随时间连续。 [上游](https://github.com/makezur/agenticSTAR) |
| Video2ThreeJS | 程序化几何、源片颜色采样、舞台坐标、WebGL 渲染与相机复现 | 在浏览器内确认是同一几何场景的不同视角。 [上游](https://github.com/cpppppp7/video2threejs) |
| Blender Production | 根据制作规范做实体、照明、命名、渲染与交付前检查 | Blender 工程可复开，几何层次、材质和两机位可独立检查。 [上游](https://github.com/per-simmons/blender-production) |
| Unrender | 从代表帧构造摄影机、静态布局、几何、灯光和材质 | 同机位检查布局，右移暴露缺失背侧与不可靠深度。 [上游](https://github.com/chingswy/unrender) |
| OVOW | 场景语义拆分、实例遮罩、可变形对象输入、物体几何与姿态、组装 | 逐实例看几何、动作和接触，再看整场。分开记录采样、生成和组装阶段。 [上游](https://github.com/SparcAI-Inc/OVOW) |
| GenIA | 独立物体先验与源片深度、轮廓的推理期对齐 | 对齐前后在同一批留出帧的投影和遮挡。 [上游](https://github.com/facebookresearch/GenIA) |
| Orbis Engine | 相机空间、人物遮罩、背景修复、背景重建和独立人物层 | 背景空缺、人物边界和侧视遮挡。记录实际接入的本地或外部组件。 [上游](https://github.com/dtpu/OrbisEngine) |
| Video-to-3DGS | COLMAP 摄影测量、OpenMVS 几何或 Brush 高斯，并按恢复相机重渲 | 分别核对点云、网格和高斯原生输出。 [上游](https://github.com/imcmurray/video-to-3dgs) |
| Phone2Room3D | VGGT‑Omega 相机与点图、点云融合、位姿渲染，以及可用的语义提升 | 视差、平面、可见结构、点云覆盖和运动残影。 [上游](https://github.com/fanqixucs/From-Video-to-3D-Reconstruction) |

## V7 组合

1. 读原片时间轴。需要自动切镜时调用 PySceneDetect，结合原片核对镜头边界。
2. 以 VGGT‑Omega 或多视图几何求相机初值，以 Depth Pro 2 提供单帧和时序深度线索。用稳定地标校正摄影机与相对尺度。
3. 用 SAM 3.1 观测实例轮廓。用 CoTracker3 或当前可用的跨帧追踪取得稳定点，结合姿态与物理接触估计实例运动。状态包含持久标识、资产、时间范围、位置、尺度、旋转、可见支持和接触。
4. 优先检索用户有权访问的资产，分别拟合轮廓、方向、尺度与接触面。缺少资产时可用本地生成或逐物体程序化重建。通过 Blender 后台或已授权连接的 MCP 组装可编辑工程。
5. 首先验收地标与遮挡，再验收质感。用左右机位和连续运动检验同一物体在世界中的形状及位置。比较项目时冻结首版工程，再载入参考白模。

## 对比交接

保留 0 基原片起帧、连续试段的帧数与帧率。Blender 渲染从第 1 帧开始，序列命名为 `frame_0001_original.png` 和 `frame_0001_right.png`。源片试段、原始包内参考和两套渲染同时输入合成器。

```text
python scripts/compare_video.py clip.mp4 archive-reference.mp4 rendered comparison.mp4 --start 602 --title "V7"
```

此入口适用于原片试段与参考同速的素材。通过 FFmpeg 解码校验成片帧数和试段音轨负载。相同参考帧与共享相机用于可比性，独立于待评估的资产生成环节。其他帧率或非连续镜头先根据原片 PTS 建立映射。
