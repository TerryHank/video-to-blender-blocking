# 运镜精修

准备相机初值和在同一世界坐标中的静态点。窗边使用明显可见的稳定地标，避免人物、烟雾、反射、灯火和有形变的物体。横梁、场线等同平面证据可以约束朝向和画面位置。估计位移与焦距时，增加远近分层且有侧向视差的地标。

~~~text
python scripts/refine_motion.py initial.npz marks.json refined.npz refinement.json
~~~

相机文件包含按零基原片帧号排列的 `c2w[N,4,4]`、`K_rgb[N,3,3]`、`source_size[2]` 和 `fps`。相机坐标采用 OpenCV 右、下、前。选填的 `frame0` 应为从 0 开始的连续序列。像素观测可在等比例代理上标注，使用 `mark_size` 指定代理尺寸。输出报告统一以原片像素计算误差。

~~~json
{
  "mark_size": [640, 360],
  "world": {"left": [-2.8, 54.9, 3.05], "right": [2.8, 54.9, 3.05]},
  "windows": [{
    "knots": [585, 600, 615, 630, 646],
    "fit": [{"frame": 600, "name": "left", "xy": [172, 130]}],
    "holdout": [{"frame": 620, "name": "right", "xy": [586, 175]}]
  }]
}
~~~

用更多符合实际能见度的观测运行。每个窗口的首末结点为零修正，中间结点之间用平滑权重插值。旋转增量在原相机坐标中计算，中心与内参继承初值。稳健损失用于减小误点影响，先验和差分项约束短时的过度补偿。训练、留出观测与最大连续角差分别写入报告。留出地标验证现有相机和几何的共同投影。

线条仍在画面内但端点被遮挡时，可以为观测填写 `"axes": "y"`，以横梁等近水平地标的有效垂直分量评分。`"axes": "x"` 使用水平分量，默认 `"xy"` 求二维距离。报告按观测类型解释像素误差。

写入已有 Blender 工程时保留原场景和旧机位。视频帧号 0 对应 Blender 第 1 帧。

~~~text
blender -b existing.blend --python-exit-code 1 -P scripts/bake_blender_camera.py -- refined.npz result.blend --right-meters 3
~~~

Blender 使用逐帧水平焦距和主点，像素纵横比取原片内参比值的中位数。精确的逐帧内参保留在 NPZ。右移以送入的世界坐标单位计，标称米制时使用米。
