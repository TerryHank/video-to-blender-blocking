# 篮球转播的 Omniverse 4D 重建

## 从原片求解

适用于单镜头、固定光心、可见标准场地的 NBA 广角转播。V6 复用 `video-to-blender-blocking` 5.6 的相机、姿态和轨迹算法。人物和篮球的实例掩码、跟踪提示框都由 SAM 3.1 Multiplex 从同一原片生成，场景由 Kit 装配。

```text
<ComfyUI 的 Python> scripts/segment_sam31.py source.mp4 --comfy-root <ComfyUI 源码目录> --checkpoint <SAM 3.1 Multiplex 权重> --output <新掩码目录>
python scripts/reconstruct_broadcast.py source.mp4 --runtime runtime.json --sam31-result <掩码目录> --work <新运行目录>
```

分割入口使用已有 ComfyUI Python 环境中的 SAM 3.1 视频跟踪节点，命令直接调用库，不打开 ComfyUI 页面，也不启动 Web 服务。人物用球员和裁判文本提示，篮球有单独提示。输出 PNG 实例裁图、原图坐标和逐帧候选。切块内的跟踪编号用于定位掩码，整段人物身份交给轨迹求解。传播掩码属于图像候选，其中部分帧靠时序传播。

上游模型资料见 [Meta SAM 3.1](https://huggingface.co/facebook/sam3.1)。

运动配置使用 `python`、`pose_checkpoint` 和可选的 `pose_pythonpath`。姿态权重需要 COCO 17 关节头。通过 `--v5-scripts` 指定远程的 V5.6 脚本目录。本发布包默认使用随附的 V5.6 运行脚本，路径为 scripts/v56。已有同一次运行的结果可用 `--resume`，入口会核对原片、掩码、脚本和模型哈希。

运行目录写出 `camera.json`、`motion-v6.json`、`court_observations.json`、原图坐标下的 SAM 掩码归档，以及 `perception-receipt.json`。篮球仅对两端都有图像支持、时长很短且运动合理的缺口尝试重力弧线。其余缺口和估算数写入回执。

## 场景与发布

用 USD Search 输出的球和适配的骨架资产组成 `asset_selection` JSON。按原片配准静态资产到标准球场坐标系，球场中心为原点、Z 向上、单位米。把 Nucleus 上已配准的静态层和检索结果传给 Kit。静态层需在 `/Scene/Assets` 提供球场和两端球框等场景资产。对同一原片可复用已经核验的静态摆位，记录复用项。

```json
{
  "run_dir": "F:/Reconstruction/run",
  "placement_stage": "omniverse://localhost/Projects/Basketball/registered-court.usda",
  "asset_selection": "F:/Reconstruction/asset-selection.json",
  "output": "F:/Reconstruction/run/Basketball_V6.usdc",
  "publish_url": "omniverse://localhost/Projects/Basketball/v6/Basketball_V6.usd"
}
```

资产选择记录以 `light`、`dark`、`ball` 为键，每项使用 `selected.url` 指向 Nucleus 中可解析的资产。当前重定向器针对 NVIDIA Worker 的骨骼命名，其他骨架要先核对关节名、尺度和静止姿态。只有一款通用角色入选时两个角色类别可引用同一资产，交付注明外观局限。

在 Kit 进程环境设置 `OMNIVERSE_V6_REQUEST` 为请求 JSON 的绝对路径，从已授权的环境或会话继承 Nucleus 认证。使用 SDK 运行 `kit --no-window --enable omni.usd --exec <技能目录>/scripts/author_kit.py`。可省略 `publish_url` 以生成本地项目层。引用的资产仍由 Nucleus 解析。输出路径和发布 URI 使用新文件名，便于保留各轮对照。

## 复核

检查 `kit-v6-receipt.json` 是否确认重开、所有轨迹和篮球显隐逐帧一致，相机变换与焦距覆盖全片。原片机位由本次的世界到 OpenCV 相机旋转转换到 USD 轴向。侧视是沿该机位横轴偏移 0.9 米的审看机位。

场线像素误差来自参与拟合的原片场地标注，记录分辨率和统计口径。有独立关键帧标注时另报误差。对有遮挡、切边或角色比例异常的帧，结合原片和视口判读。逐帧数量核对以同一身份轨迹的有效区间为准，区分场景的总轨迹数、单帧可见数和原片全部人物数。

新增的社区运行时 MCP 在单独的 Kit 会话中接入后，可用 `get_sim_state` 验证服务器和桥接版本，使用 `open_scene`、`get_scene_tree` 和 `capture_viewport` 复核发布物。没有可连的桥接时，使用无窗口 Kit 的重开与 USD 取值回执，分别报告是否做过视口验证。

可用 `python scripts/render_projection.py source.mp4 <运行目录> review.mp4` 输出带原声的全片三栏对比。中心栏把三维关节和球投回原片，右栏沿相机横轴偏移 0.9 米后重投影。它用于查帧号、数量和投影位置。视口的纹理和骨骼形变另外用 Kit 检查。
