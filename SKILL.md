---
name: video-to-omniverse-v6
description: Turn original footage into an editable Omniverse 4D USD scene. Use for video camera and action recovery, Nucleus asset search and placement, animated USD authoring in Kit, and same-frame validation. Includes a runnable fixed-camera basketball branch.
metadata:
  version: "6.0"
---

# 原片反推 Omniverse V6

从原视频恢复机位、可见主体和运动，以 Omniverse Kit 与 OpenUSD 装配可编辑时间轴。工作分为原片观测、资产检索与配准、USD 装配、同帧验证。模型权重和资产库属于运行环境。

1. 读原片的帧率、时间戳、镜头切点和音轨，记录原片 SHA256。固定光心、摇移或变焦的标准 NBA 场地用 [篮球重建](references/broadcast.md)。移动机位或多切镜按镜头解相机，优先追踪静态结构，按视差和已知尺寸定尺度。
2. 用原片姿态、SAM 3.1 Multiplex 实例掩码、像素位置和外观关联同一人。人物和球的分割均用 SAM 3.1。落脚用可见接触和场地平面约束。深度可补充前后关系，长遮挡和镜头外的轨迹保持未观测状态。独立求球轨，区分图像候选、插值和未解帧。
3. 在用户指定的 Nucleus 资产范围内用 USD Search 做文本或图文检索，记录入选 URI 和原片依据。按地面、篮圈和其他可见基准确定比例、朝向与位置。
4. 在 Kit 输出可编辑 OpenUSD。场景资产保留 Nucleus 引用，人物用 UsdSkel 动画，球和相机保留独立关键帧。视频第 0 帧映射为 USD 第 1 帧。对晚于首帧出现的轨迹，在首帧写入显式隐藏采样。USD 会向前沿用第一个时间采样，默认隐藏值无法阻止这个现象。
5. 重开 USD，核对依赖、每条轨迹的逐帧显隐、球的覆盖范围和两路相机。按原片相机对照场线、人物数量、落脚和球的轨迹。按请求提供可换视角预览和带原声的同步对比。只在复开、播放或实际画面通过的层级上报告结果。

## 工具分工

- **Kit 或无窗口 Kit SDK** 执行场景装配与复核。用户限制桌面操作时，使用无窗口入口。
- **官方 Kit MCP 和 USD Code MCP** 查询 API、扩展和例程。**USD Search** 检索资产。已有检索结果可以复用，交付时注明来源。
- **社区 `omniverse-mcp` 加 `ovmcp.bridge`** 可对已连接的 Kit 读取场景、开工程和取视口。只在已部署并实际握手的环境把它作为验证工具。对用户指定的现有会话，先核对打开的场景。

复用旧相机、轨迹、深度或场地配准时，记录对应来源。用从本次原片重新生成的中间数据来验证独立重建。
