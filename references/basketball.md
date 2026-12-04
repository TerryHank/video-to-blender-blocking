# 篮球转播的固定机位工作流

适用于单一固定光心、可摇镜和变焦的 NBA 转播片段。拆开含切镜或明显移动机位的素材再求解。脚本要在有 CUDA 版 PyTorch、Ultralytics、NumPy、SciPy 和 OpenCV 的 Python 环境中运行，场景脚本用 Blender 4.5 或相容版本。准备独立的任务目录，在其中运行命令。

## 观测与坐标

以球场中心为原点，X 沿长边，Y 向远侧边线，Z 向上，单位为米。取四个油漆区角、远侧端线交点和远侧中线交点作为拟合候选。观测文件用原视频像素与从 0 开始的帧号。为平移很快或超过数秒的区间增加锚点帧。篮圈中心和另外一些帧的标线可留作核验。

观测 JSON 有 `anchors` 和 `holdouts`，每项为 `frame`、`side` 和 `points`。`side` 取 -1 或 1。像素数组顺序为罚球线远角、近角、端线远角、近角、球场远侧端角、篮圈中心、球场中线和远侧边线交点。缺失的点写 null。篮圈中心和中线点按需填写，核验数组支持前六项。例子在 `basketball-observations.json`。这些观测来自对应试验原片，换视频时重新取点。

`ball-seeds.json` 是可选的人工球中心观测。脚本结合 COCO 球检测、颜色候选、手腕距离和时间连续性，仍需叠加抽查。换球颜色或场地光源时需要调色阈。球深度来自单目近似和附近持球人位置。长遮挡保留缺失，候选和短插值在输出中留有标记。

## 本地运行

把 `SKILL` 替换为 Skill 文件夹路径。已有 YOLO26 权重可直接传绝对路径。本次使用 `yolo26x-pose.pt` 和 `yolo26s.pt`。

```text
python SKILL/scripts/camera.py source.mp4 observations.json camera.json
python SKILL/scripts/detect.py source.mp4 yolo26x-pose.pt pose.npy
python SKILL/scripts/detect.py source.mp4 yolo26s.pt ball.npy --ball
python SKILL/scripts/tracks.py camera.json pose.npy ball.npy tracks.json
python SKILL/scripts/ball_refine.py source.mp4 camera.json pose.npy ball.npy tracks.json --seeds ball-seeds.json
blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P SKILL/scripts/build_scene.py -- camera.json tracks.json.refined.json clay.blend //clay_frames/frame_
blender -b clay.blend --disable-autoexec -o //clay_frames/frame_ -F PNG -a
```

先渲染几个帧和一小段动势，检查投影、落脚和遮挡。再按实际帧率将 PNG 序列编码，和原片拼成等高左右两栏。两路视频从同一时间零点开始，校验解码帧数并保留原音轨。若原片变帧率，先建立时间戳重映射再运行示例。

## 实跑边界

该示例使用 17 点二维姿态、球场接触深度和面向镜头的单目升三维近似。它可生成权重蒙皮和逐帧可编辑关节。跨长遮挡的身份、局部脚尖朝向、腾空高度和球三维弹道需要更多原片证据。输出以道路或场馆作为场景时，改用 Skill 的移动机位分支。
