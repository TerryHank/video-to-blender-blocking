# 视频重建 Skill

从原片恢复相机、场地、人物动作和篮球轨迹，输出可编辑的 Blender 工程或 Omniverse 4D USD 场景。

统一公开仓库位于 [GitHub](https://github.com/TerryHank/video-to-blender-blocking) 和 [Gitee](https://gitee.com/TerryHank/video-to-blender-blocking)。默认分支 main 提供 Omniverse V6，技能入口为 [SKILL.md](SKILL.md)。历史版本通过同名分支和标签获取。

## 版本选择

| 版本 | 相机与几何 | 人物、分割与球轨技术栈 | 相对前版的变化 | 使用入口 |
| --- | --- | --- | --- | --- |
| v1 | 场地像素锚点、OpenCV 光流、SciPy 固定光心拟合 | Ultralytics YOLO Pose、COCO 球检测、球衣与速度关联、单目关节升三维 | 固定机位篮球的分步基线，生成 Blender 白模和蒙皮动作 | 分步执行 camera.py、detect.py、tracks.py、ball_refine.py、build_scene.py |
| v2 | 按镜头恢复相机和结构，使用统一场景 JSON | 按原片观测选择跟踪与姿态模型，bpy 装配代理几何与动作 | 引入通用场景交换格式，适应移动机位、多镜头及非人主体 | build_blocking.py，先按该版说明从原片生成 recovered.json |
| v2.1 | 延续场景 JSON，分别约束体育转播、移动场馆和多切镜动画 | 提示词描述人物身份、姿态、显隐与道具运动 | 增加《篮球》《赛场》《动物追击》三个案例的反推提示词 | [v2.1 使用方法](#v21-v22-案例提示词与相对深度) |
| v2.2 | Depth Pro 2 先生成逐帧相对深度，再依原片地标逐镜对齐尺度 | 原片提供实例、姿态与接触证据，深度约束前后关系和回投位置 | 增加浮点深度、有效掩码、灰度图和深度预览视频 | [v2.2 使用方法](#v21-v22-案例提示词与相对深度) |
| v3 | 通用相机与结构求解、静态点跨帧重投影 | 延续 v2 的主体和道具装配 | 加入 measure_reprojection.py，输出 P50、P90 和覆盖率 | build_blocking.py、measure_reprojection.py |
| v4 | 延续 v3 的通用场景交换和重投影 | Blender 代理物体、父子层级、角色与道具动画 | 补充统一交付标准，核对全片、片尾、声音、文件及可编辑性 | 按 SKILL.md 和 delivery-standard.md 组织任务，再用 build_blocking.py 装配 |
| v5 | 延续 v4，增加视频深度、焦距与尺度对齐 | PyTorch、PyAV、Apple depth_pro_2、Safetensors | 增加 Depth Pro 2 的按镜头滑窗推理，辅助遮挡、接触和局部关节深度 | infer_depth_pro2.py 加通用 Blender 装配 |
| v5.1 | 背景光流、油漆区与篮圈联合拟合共享光心、逐帧朝向和焦距 | BODD 篮球专项 ONNX 检测、YOLO 全帧姿态、ONNX 分块姿态、Depth Pro 2 | 把多路观测、球缺测重检、深度和白模交付串成篮球入口 | run_broadcast_v51.py |
| v5.2 | 增加场线边缘、原片基准点和焦距精修 | 延续 v5.1，增加深度校正人物根节点、篮球候选复核 | 重点校正场地配准、人物落点和短缺球轨，支持可选人工原片观测 | run_broadcast_v52.py |
| v5.3 | 延续 v5.2 的相机与深度 | 按位置、速度、球衣和躯干比例接续片段，约束左右关节与肢长 | 重点减少人物断轨、肢体抖动和朝向跳变 | run_broadcast_v53.py |
| v5.4 | 从原片自动提取场地与背景光流 | YOLO Pose、COCO 球检测、第一代人物关联、颜色与手腕辅助球轨 | 恢复第一代动作装配，以原视频为素材入口；配置改用 runtime JSON | run_broadcast_v54.py |
| v5.5 | 延续 v5.4 | 增加 YOLO 人物框，或可选分割轮廓，校正已关联人物的脚端和落点 | 将人物身份关联与位置校正分开，保留检测或分割两种位置证据 | run_broadcast_v55.py |
| v5.6 | 延续 v5.4 的原片相机 | YOLO 提示框、SAM 2.1 逐帧实例分割、YOLO Pose、独立球检测 | 增加掩码归档和轮廓脚端证据，人物关联仍由轨迹算法处理 | run_broadcast_v56.py |
| v5.7 | 延续原片场地相机求解 | SAM 2.1 图像与视频传播、ViTPose++ Small、场地约束、球颜色候选 | 篮球入口改用独立姿态模型；人物和球的分割与传播由 SAM 2.1 处理 | run_broadcast_v57.py |
| v5.8 | 延续 v5.7 | 延续 SAM 2.1 与 ViTPose++，增加原片外观、掩码重叠和位置检查 | 增加重复片段合并和短时人物显隐修复，输出连续性报告 | run_broadcast_v58.py、repair_actor_continuity.py |
| v6.0.0 | 复用 v5.6 的相机与姿态求解，转换到米制、Z 向上的 USD 坐标 | SAM 3.1 Multiplex 人物和球分割、YOLO Pose、短缺球轨重力弧线、Nucleus 资产、UsdSkel 动画 | 用 Kit 装配可编辑 USD，写入原机位与侧视机位，并逐帧验证显隐和依赖 | segment_sam31.py → reconstruct_broadcast.py → author_kit.py |
| v7 | 原片静态地标、视差、Depth Pro 2 相对深度与多视角约束 | 按路线使用 SAM 3.1、姿态、轮廓与外部刚体或形变后端 | 加入十条重建路线的分工和同机位四栏对比 | [v7 使用方法](#v7-多路线重建与验收) |
| v8 | 先确认真实切镜，每镜描述构图、运镜和场地空间 | 分镜提示词记录逐角色动作、朝向和场景物体 | 先形成可核对的全片及逐镜提示词，再由 Blender Skill 搭建 | [v8 使用方法](#v8-v81-逐镜提示词与深度证据) |
| v8.1 | 在 v8 基础上按镜运行 Depth Pro 2，并量化取样区的深度比例 | 用原片提供角色语义、姿态和动作，深度约束站位与遮挡 | 增加数值深度、地面和深度顺序测量，并支持与 v8 同帧对比 | [v8.1 使用方法](#v8-v81-逐镜提示词与深度证据) |
| v8.2 | 在 v8.1 基础上用静态地标精修局部相机旋转，并用留出点复核投影 | 延续原片人物轨迹和深度定位流程 | 增加逐帧相机精修，以及 Blender 原运镜与右移机位动画 | [v8.2 使用方法](#v82-运镜精修) |

表中入口位于对应版本的 scripts/。v1–v5 的通用流程需要执行者依据原片恢复观测和场景参数。v5.1 起提供固定机位篮球转播的专用运行入口。

v4、v5 来自原始 Skill 发布压缩包。其余历史标签保留原 Git 提交和标签对象。合并后的 main 同时保留 Blender 与 Omniverse 的开发历史。

## 获取与切换版本

下载任意一个镜像即可。在本地任选一个命令执行。

~~~bash
git clone https://github.com/TerryHank/video-to-blender-blocking.git
git clone https://gitee.com/TerryHank/video-to-blender-blocking.git
~~~

进入仓库，按完整标签名切换，可明确定位版本快照。

~~~bash
cd video-to-blender-blocking
git fetch --tags
git switch --detach refs/tags/v5.7
~~~

需要在某版上继续修改时，可从版本分支建立本地工作分支。

~~~bash
git switch -c work-v57 origin/v5.7
~~~

可用版本为 v1、v2、v2.1、v2.2、v3、v4、v5、v5.1、v5.2、v5.3、v5.4、v5.5、v5.6、v5.7、v5.8、v6.0.0、v7、v8、v8.1 和 v8.2。main 是当前整合入口。

供 Codex 等代理使用时，将所选版本的仓库目录作为 Skill 安装。安装目录名应与该版本根目录 SKILL.md 的 name 字段一致。v1 至 v5.8 使用 video-to-blender-blocking，v6.0.0、v7、v8、v8.1、v8.2 依次使用 video-to-omniverse-v6、video-to-blender-v7、video-to-blender-v8、video-to-blender-v8-1、video-to-blender-v8-2。references/ 提供数据格式和分支说明，scripts/ 提供运行脚本。

### v2.1 v2.2 案例提示词与相对深度

在 v2.1 或 v2.2 中，先根据该版的 `references/case-prompts.md` 选择提示词，检查场线、静态地标、人物与道具。v2.2 需要 CUDA PyTorch、PyAV、NumPy、Pillow、safetensors、Depth Pro 2 源码及 L 权重，先执行深度提取。

~~~bash
python scripts/depth_pro2_relative.py source.mp4 DepthPro2/src weights/DepthPro2-L relative-output
~~~

两版都由执行者按原片求得相机、结构、动作和 `recovered.json`。装配命令在对应版本下运行。

~~~bash
blender -b --factory-startup --python-exit-code 1 --python scripts/build_blocking.py -- recovered.json scene.blend
~~~

### v7 多路线重建与验收

切到 v7，按 `references/paths.md` 选择实际使用的后端。随附脚本负责 Depth Pro 2 相对深度和对比视频。相机、分割、资产重建与渲染由选择的路线完成，所需模型和外部工程按该路线配置。合成时给出原片试段、参考片、两路已渲染图像序列及试段的原片起始帧号。

~~~bash
python scripts/depth_pro2_relative.py source.mp4 DepthPro2/src weights/DepthPro2-L relative-output
python scripts/compare_video.py clip.mp4 reference.mp4 rendered comparison.mp4 --start 602 --title V7
~~~

### v8 v8.1 逐镜提示词与深度证据

切到所选版本。镜头扫描用 OpenCV 和 NumPy。复核候选切点后按 `references/shot-prompt.md` 写完整的 `shot_prompts.json`，校验后由 Blender Skill 建模和渲染。v8.1 还使用 CUDA PyTorch、Depth Pro 2 L 及每镜深度观测。

~~~bash
python scripts/scan_video.py source.mp4 review
python scripts/check_prompts.py shot_prompts.json
~~~

以下两个入口位于 v8.1。MARKS_JSON 格式见该版 `references/depth-evidence.md`。

~~~bash
python scripts/infer_depth.py source.mp4 shot_prompts.json DepthPro2/src weights/DepthPro2-L depth
python scripts/measure_depth.py depth shot_prompts.json MARKS_JSON measurements.json
~~~

### v8.2 运镜精修

切到 `refs/tags/v8.2`。准备同一原片的逐帧相机解和静态地标观测，文件格式见该版本的 `references/camera-refinement.md`。使用 NumPy 环境求解局部旋转，再用 Blender 将精修相机写入可编辑工程。右移量按场景世界坐标单位计算。

~~~bash
python scripts/refine_motion.py initial.npz marks.json refined.npz refinement.json
blender -b existing.blend --python-exit-code 1 -P scripts/bake_blender_camera.py -- refined.npz result.blend --right-meters 3
~~~

## 运行环境与素材

| 工作流 | Python 与推理依赖 | 外部程序及资源 |
| --- | --- | --- |
| v1 篮球 | NumPy、SciPy、OpenCV、CUDA PyTorch、Ultralytics | YOLO Pose 和 COCO 球检测权重、Blender、FFmpeg |
| v2–v4 通用装配 | Blender 自带 bpy、mathutils；重投影工具使用 NumPy；观测求解依任务配置 | 从原片恢复的相机、几何和动画 JSON、Blender、FFmpeg |
| v5 深度辅助 | 上述通用流程加 PyTorch、PyAV、Safetensors、depth_pro_2 官方包 | Depth Pro 2 本地模型目录与独立焦距权重 |
| v5.1–v5.3 篮球 | NumPy、SciPy、OpenCV DNN、PyTorch、Ultralytics、PyAV、depth_pro_2 | BODD ONNX、姿态 PT/ONNX、Depth Pro 2、Blender、FFmpeg |
| v5.4–v5.5 篮球 | NumPy、SciPy、OpenCV、CUDA PyTorch、Ultralytics | 姿态与球检测权重，v5.5 可另配人物检测或分割权重 |
| v5.6 篮球 | v5.4–v5.5 依赖加支持 Sam2Model 的 Transformers | 本地 Transformers 格式 SAM 2.1 Hiera 模型 |
| v5.7–v5.8 篮球 | NumPy、SciPy、OpenCV、CUDA PyTorch、Transformers | 本地 SAM 2.1 与 ViTPose++ Small、Blender、FFmpeg；已有验证环境使用 Transformers 4.57.6 |
| V6 分割与求解 | ComfyUI Python 环境中的 SAM 3.1 节点、PyAV、Pillow、PyTorch；求解环境另需 NumPy、SciPy、OpenCV、Ultralytics | SAM 3.1 Multiplex 权重、COCO 17 关节姿态权重、FFmpeg |
| V6 场景装配 | Kit 自带 omni.usd、omni.client 和 pxr | Kit SDK、可访问的 Nucleus、USD Search 结果、已配准的静态场地层及骨架资产 |

使用已有 CUDA 环境配置模型。模型权重、Nucleus 服务、三维资产与原视频由运行环境提供，模型使用范围按上游许可核对。Blender Python API 需要与所选分支的脚本匹配，现有案例使用过 Blender 4.5 和 5.2。

自动篮球入口针对单镜头、固定光心、允许摇移和变焦、可见标准 NBA 场地的转播。移动机位、多切镜和其他主体，按所选版本的通用反推说明逐镜处理。视频中的像素位置、相机内参和深度必须保持相同的缩放及裁剪。新片按原片时间戳建立帧映射，变帧率素材先准备可追溯的分析代理。

## v1–v5 的使用方法

### v1 固定机位篮球

切到 v1。按 references/basketball.md 的格式，从当前原片制作 observations.json。可选的 ball-seeds.json 记录经人工复核的球中心。

~~~bash
python scripts/camera.py source.mp4 observations.json camera.json
python scripts/detect.py source.mp4 /models/yolo-pose.pt pose.npy
python scripts/detect.py source.mp4 /models/coco-detector.pt ball.npy --ball
python scripts/tracks.py camera.json pose.npy ball.npy tracks.json
python scripts/ball_refine.py source.mp4 camera.json pose.npy ball.npy tracks.json --seeds ball-seeds.json
blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P scripts/build_scene.py -- camera.json tracks.json.refined.json clay.blend //clay_frames/frame_
blender -b clay.blend --disable-autoexec -o //clay_frames/frame_ -F PNG -a
~~~

角色动作由 17 点二维姿态、地面接触和单目升三维生成，球轨综合检测、颜色、手腕邻近与时间连续性。渲染序列用 FFmpeg 按源帧率编码，匹配原片音轨。

### v2–v4 通用场景

切到相应版本，先阅读 references/scene-interchange.md。由原片求得的 recovered.json 包含时间轴、objects 和 shots，记录物体形状、父子关系、位置与旋转动画，以及 camera_to_world_cv 或可解释的代理相机。

~~~bash
blender -b --factory-startup --python-exit-code 1 --python scripts/build_blocking.py -- recovered.json scene.blend
blender -b scene.blend --python-exit-code 1 -o //frames/frame_ -F PNG -a
~~~

v3、v4 可用独立留出的静态点对核对几何与机位。observed.json 的字段见该版 references/reprojection-audit.md。

~~~bash
blender -b scene.blend --disable-autoexec --python-exit-code 1 --python scripts/measure_reprojection.py -- observed.json reprojection.json
~~~

v4 的 references/delivery-standard.md 进一步规定全片、尾帧、音轨和交付文件的复核方式。

### v5 深度辅助

切到 v5，准备镜头范围 cuts.json、本地 Depth Pro 2 模型目录和焦距权重。cuts.json 至少含完整 frames 数量与从 0 开始的镜头 starts。

~~~bash
python scripts/infer_depth_pro2.py source.mp4 cuts.json /models/DepthPro2-B /models/focal.safetensors depth --width 768 --window 8 --overlap 2
~~~

将保存的光轴深度、焦距、帧索引和 PTS 与相机求解结果对齐，再用于遮挡、接触、局部关节和表面参考。随后沿用通用 Blender 装配与同帧验收。具体格式见该版 references/depth-assisted-workflow.md。

## v5.1–v5.3 的使用方法

这三版的入口接收三个位置参数，运行 Python 应具备入口及子任务所需的依赖。

~~~bash
python scripts/run_broadcast_v51.py source.mp4 outputs/run-v51 runtime-depth.json
python scripts/run_broadcast_v52.py source.mp4 outputs/run-v52 runtime-depth.json
python scripts/run_broadcast_v53.py source.mp4 outputs/run-v53 runtime-depth.json
~~~

分别切到对应版本后执行相应命令。每次使用新的输出目录。runtime-depth.json 按实际安装位置配置。

~~~json
{
  "depth_python": "/envs/reconstruction/bin/python",
  "blender": "/apps/blender/blender",
  "ffmpeg": "/usr/bin/ffmpeg",
  "bodd_onnx": "/models/basketball-object-detector.onnx",
  "pose_checkpoint": "/models/yolo-pose.pt",
  "pose_onnx": "/models/yolo-pose.onnx",
  "sports_ball_checkpoint": "/models/coco-detector.pt",
  "depth_model": "/models/DepthPro2-B",
  "depth_focal": "/models/focal.safetensors"
}
~~~

depth_pythonpath 和 pose_pythonpath 可按已有环境补充为路径数组。sports_ball_checkpoint 由 v5.2、v5.3 的额外球缺口重检使用。

v5.2、v5.3 支持 --source-marks source-marks.json 和 --ball-review ball-review.json，分别提供经原片复核的场地观测及篮球候选确认。参数格式见对应版本的 references/broadcast-v52.md。

输出包含 work/ 中的相机、检测、深度、球证据与日志，根目录的 重建.blend、basketball_v51.mp4、basketball_v52.mp4 或 basketball_v53.mp4，以及 source.json。球证据会区分检测、模板匹配、短插值和约束推断。

## v5.4–v5.6 的使用方法

这三版使用 --runtime 和 --output。以下为各版本的对应入口。

~~~bash
python scripts/run_broadcast_v54.py source.mp4 --runtime runtime-yolo.json --output outputs/run-v54
python scripts/run_broadcast_v55.py source.mp4 --runtime runtime-yolo.json --output outputs/run-v55
python scripts/run_broadcast_v56.py source.mp4 --runtime runtime-sam21.json --output outputs/run-v56
~~~

runtime-yolo.json 的基本配置如下。Windows 可将路径写成正斜线形式。

~~~json
{
  "python": "/envs/reconstruction/bin/python",
  "blender": "/apps/blender/blender",
  "ffmpeg": "/usr/bin/ffmpeg",
  "pose_checkpoint": "/models/yolo-pose.pt",
  "sports_ball_checkpoint": "/models/coco-detector.pt"
}
~~~

v5.5 默认采用人物检测框校正已关联轨迹，可配置 person_detect_checkpoint。使用轮廓分支时，配置 person_seg_checkpoint，并在运行命令后添加 --position-model seg。

v5.6 在此基础上增加 sam21_checkpoint，指向 Transformers 格式的本地 SAM 2.1 Hiera 目录。可选 person_detect_checkpoint 提供自动提示框，sam_pythonpath 和 pose_pythonpath 提供依赖路径数组。--sam-classes 可限定分割类别，--sam-prompts 可传入原片帧号到提示框的 JSON。人物脚端校正需要保留 person 类别。

各版输出 basketball_v54.blend、basketball_v55.blend 或 basketball_v56.blend，以及相应的全片白模 MP4 和 run_report.json。v5.6 另保存实例掩码与分割报告。

## v5.7–v5.8 的使用方法

v5.7 用 SAM 2.1 图像提示发现候选，再用视频记忆传播实例，人物关节由 ViTPose++ Small 预测。v5.8 在生成观测后增加人物连续性修复。

~~~json
{
  "sam21_checkpoint": "/models/sam2.1-hiera-small",
  "vitpose_checkpoint": "/models/vitpose-plus-small",
  "blender": "/apps/blender/blender",
  "ffmpeg": "/usr/bin/ffmpeg"
}
~~~

将配置保存为 runtime-vitpose.json。在具备 CUDA、SAM 2.1 与 ViTPose 依赖的 Python 环境中运行相应入口。

~~~bash
python scripts/run_broadcast_v57.py source.mp4 --runtime runtime-vitpose.json --output outputs/run-v57
python scripts/run_broadcast_v58.py source.mp4 --runtime runtime-vitpose.json --output outputs/run-v58
~~~

输出包括 segmentation/object_masks.zip、人物与球轨观测、camera.json、basketball_v57.blend 或 basketball_v58.blend、含原声的全片白模，以及 run_report.json。v5.8 另生成 actor_continuity.json，记录合并、插值和显隐变化。

已有同一原片的 v5.7 观测时，可在 v5.8 分支单独修复，然后用修复轨迹重新装配 Blender。

~~~bash
python scripts/repair_actor_continuity.py source.mp4 camera.json object_masks.zip tracks.json tracks_continuous.json actor_continuity.json
~~~

## V6 的使用方法

切到 v6.0.0 或 main。该版先生成 SAM 3.1 观测，再从原片恢复相机与动作，最后在 Kit 引用 Nucleus 资产。详细接口见 [篮球重建说明](references/broadcast.md)。

### 1. SAM 3.1 实例分割与传播

使用已安装并能运行 SAM3_VideoTrack 的 ComfyUI Python 环境。脚本直接调用其库，在命令行处理原片。

~~~bash
python scripts/segment_sam31.py source.mp4 --comfy-root /apps/ComfyUI --checkpoint /models/sam3.1_multiplex_fp16.safetensors --output outputs/sam31
~~~

人物提示为 basketball player 和 basketball referee，篮球提示为 orange basketball。分块视频使用重叠帧处理。输出掩码在原图坐标下保存，包含 object_masks.zip、people.json、ball_boxes.json 和 segmentation_report.json。

### 2. 从原片恢复相机与动作

runtime-v6.json 配置求解 Python 和 COCO 17 关节的 YOLO Pose 权重。姿态与 SAM 3.1 可以使用不同的 Python 环境，文件路径需在对应运行环境内可访问。

~~~json
{
  "python": "/envs/reconstruction/bin/python",
  "pose_checkpoint": "/models/yolo-pose.pt"
}
~~~

~~~bash
python scripts/reconstruct_broadcast.py source.mp4 --runtime runtime-v6.json --sam31-result outputs/sam31 --work outputs/run-v6
~~~

随附的 scripts/v56/ 提供相机、姿态与轨迹算法，可用 --v5-scripts 指向另一份经过核对的兼容目录。重力弧线只补两端都有候选支持且运动约束合理的短球轨。--resume 可继续同一次运行，入口会核对输入、模型、脚本与掩码哈希。

输出包括 camera.json、camera_fidelity.npz、court_observations.json、motion-v6.json 和 perception-receipt.json。V6 默认用场地接触与像素射线求三维位置，球检测候选来自 SAM 3.1；模型列表和推理来源记录在回执中。

### 3. Nucleus 资产与场地配准

用 USD Search 在指定资产范围进行文本或图文检索，保存资产选择。将静态球场、两端球框等配准到米制、Z 向上的统一场地坐标，发布一个在 /Scene/Assets 下提供这些结构的 USD 层。

author_kit.py 读取已完成的检索与摆位结果。角色选择当前适配 NVIDIA Worker 的骨架命名，使用其他骨架时先核对关节映射、静止姿态与尺度。

创建 asset-selection.json，将下面的示例路径替换为 Nucleus 中实际存在的 URI。

~~~json
{
  "light": {"selected": {"url": "omniverse://localhost/Library/Players/Light.usda"}},
  "dark": {"selected": {"url": "omniverse://localhost/Library/Players/Dark.usda"}},
  "ball": {"selected": {"url": "omniverse://localhost/Library/Props/Basketball.usda"}}
}
~~~

### 4. 在 Kit 装配和发布

创建 kit-request.json。run_dir 指向步骤 2 的求解目录，output 与 publish_url 使用本次的新文件名。

~~~json
{
  "run_dir": "F:/Reconstruction/run-v6",
  "placement_stage": "omniverse://localhost/Projects/Basketball/registered-court.usda",
  "asset_selection": "F:/Reconstruction/asset-selection.json",
  "output": "F:/Reconstruction/run-v6/Basketball_V6.usdc",
  "publish_url": "omniverse://localhost/Projects/Basketball/v6/Basketball_V6.usd"
}
~~~

在已具备 Nucleus 认证的 Windows PowerShell 环境中设置请求路径，运行无窗口 Kit。

~~~powershell
$env:OMNIVERSE_V6_REQUEST = "F:/Reconstruction/kit-request.json"
& "F:/Kit/kit.exe" --no-window --enable omni.usd --exec "F:/Skills/video-to-blender-blocking/scripts/author_kit.py"
~~~

输出场景包含球场资产引用、UsdSkel 人物动画、独立篮球轨迹，以及 Original_Recovered 和 Right_0_9m 两路相机。侧视机位沿原相机横轴偏移 0.9 米。kit-v6-receipt.json 记录 USD 复开、依赖、逐帧人数与球显隐、相机覆盖和场线投影统计。

### 5. 查看同帧投影与实际视口

~~~bash
python scripts/render_projection.py source.mp4 outputs/run-v6 outputs/review-v6.mp4
~~~

该视频按原片时间轴展示原片、三维关节投回原片，以及侧移 0.9 米后的投影，保留原声。人物材质、骨骼蒙皮和光照效果在 Kit 实际视口中检查。

社区 omniverse-mcp 与 ovmcp.bridge 可连接到独立的无窗口 Kit。已验证的组合为 MCP/Bridge 0.5.1 与 Kit 110.4.0。安装并从命令行启用桥接后，MCP 客户端可调用 get_sim_state 核对版本，调用 open_scene 打开 Nucleus USD，使用 execute_script 切换时间与场景相机，再用 capture_viewport 抓取图像。运行环境和桥接设置见 [Omniverse MCP 项目](https://github.com/serionist/omniverse-mcp)。

~~~python
# 在 MCP 的 execute_script 工具中运行
import omni.timeline
import omni.usd
from omni.kit.viewport.utility import get_active_viewport

stage = omni.usd.get_context().get_stage()
timeline = omni.timeline.get_timeline_interface()
timeline.pause()
timeline.set_current_time(121 / stage.GetTimeCodesPerSecond())
viewport = get_active_viewport()
viewport.camera_path = "/Scene/Cameras/Original_Recovered"
result = {"stage": stage.GetRootLayer().identifier, "camera": str(viewport.camera_path), "frame": 121}
~~~

随后调用 capture_viewport，指定 camera_path、width=1280、height=720。将 camera_path 换为 /Scene/Cameras/Right_0_9m 可核对侧视。

需要 Blender 工程时，可通过 MCP 的 flatten_usd 将已打开的 Kit 场景合成一个本地 USD，再导入 Blender。材质、贴图、骨架、相机、帧率和逐帧显隐需在转换后复核。V6 的主入口交付 USD，Blender 转换按实际导入结果完成。

## 输出验收与已验证范围

| 检查内容 | 核对方式 |
| --- | --- |
| 输入一致性 | 保存原片 SHA256、帧率、PTS 与模型来源 |
| 相机与场线 | 同帧重投影、固定结构和焦距；误差注明分辨率与是否参与拟合 |
| 人物数量 | 按身份轨迹统计每帧有效人数，另统计整片轨迹片段总数 |
| 人物连续性 | 对照遮挡前后身份、落脚、手部、速度和显隐 |
| 篮球 | 分别统计图像候选支持、传播或插值、缺测帧，复核持球与腾空 |
| USD / Blender | 重开最终工程，核对依赖、帧区间、两路相机、骨骼动作和显隐 |
| 对比视频 | 检查解码帧数、首尾、帧率及原声同步 |

V6 已在 RTX 4090 上用同一份《篮球》原片完成一次全片重跑。案例为 1,397 帧、30 fps、约 46.57 秒，SAM 3.1 生成 17,855 个人物掩码和 2,603 个篮球候选掩码。最终场景包含 62 条人物轨迹，首帧 11 人，逐帧可见人数范围为 5–14。篮球轨迹覆盖 1,385 帧，12 帧保留未解状态。轨迹片段总数、候选掩码数和现实中的独立人数分别统计。

该案例的 Kit 回执确认两路相机与逐帧显隐覆盖，MCP 实际切换并抓取过两个机位。后续 Blender 转换复开核验了 62 个骨架、1,385 帧篮球显隐和两路相机，并保留原声输出全片对比。场地和角色沿用了已经检索并配准的 Nucleus 资产。现有角色模板的服装与原片人物有差异，遮挡区间与单目深度仍包含估算。

上面的记录对应已运行的篮球案例。通用分支按照每段原片的视差、镜头类型、可见结构和动作证据选择求解方法，新素材按同帧与换视角流程重新验收。
