# 视频重建 Skill

从原片恢复相机、场地与人物动作。Blender 与 Omniverse 两代实现统一在 video-to-blender-blocking 仓库维护。默认分支提供 Omniverse V6，入口见 [SKILL.md](SKILL.md)。

公开仓库位于 [GitHub](https://github.com/TerryHank/video-to-blender-blocking) 和 [Gitee](https://gitee.com/TerryHank/video-to-blender-blocking)。

## 版本

以下 14 个版本都保留同名分支和标签。分支与标签解析到同一个版本提交。

| 版本 | 实现 |
| --- | --- |
| v1 | Blender 第一代 |
| v2 | Blender 场景重建 |
| v3 | Blender 结构、动作与重投影验收 |
| v4 | Blender 通用反推，收录原始 Skill 发布包 |
| v5 | Blender 深度辅助反推，收录原始 Skill 发布包 |
| v5.1 | 转播相机标定与篮球遮挡观测 |
| v5.2 | 场地基准与深度校正的人物落点 |
| v5.3 | 人物断轨接续与肢体动作稳定 |
| v5.4 | 原片独立输入与第一代人物跟踪 |
| v5.5 | 人物身份关联后的落点校正 |
| v5.6 | SAM 2.1 物体分割 |
| v5.7 | SAM 2.1 分割与跟踪、ViTPose 人体姿态 |
| v5.8 | SAM 跟踪后的短时人物显隐接续 |
| v6.0.0 | SAM 3.1 Multiplex、Omniverse Kit、Nucleus 与可编辑 USD 动画 |

切换到对应分支或标签，再阅读该版本根目录的 SKILL.md。v5.7 的原始提交为 4eecc6cec64be1677e901b4d88e45b0c07e10589。v6.0.0 的原始提交为 720bbae12a6325775efdda9070e4b8ccc4d593d6。

## 当前入口

V6 的篮球流程通过 SAM 3.1 从原片生成分割和跟踪候选，复用 V5.6 的相机与姿态算法，在 Kit 中装配并发布到 Nucleus。所需的 V5.6 运行脚本随仓库提供。模型路径、Nucleus 资产范围和运行环境按 [篮球重建说明](references/broadcast.md) 配置。

版本提交、原始标签和两个实现的 Git 历史保留在仓库中。依赖的模型权重与 NVIDIA 资产由运行环境提供。