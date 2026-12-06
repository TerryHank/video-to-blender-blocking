# 固定机位篮球转播

单段固定光心、广角摇移或变焦、可见 NBA 标准场地时，可使用 scripts/run_broadcast_v56.py。用户交原视频即可。导入后从当前画面自动取油漆区、篮圈和背景光流，拟合共享光心、每帧朝向和焦距。相机参数自动写给第一代装配器。

由运行环境负责模型路径和工具。设置 VIDEO_TO_BLENDER_CONFIG 指向安装用的 JSON，字段为 blender、ffmpeg、pose_checkpoint、sports_ball_checkpoint。按已有环境选择 python 或 depth_python，需要时补充 pose_pythonpath。pose_checkpoint 应为带姿态头的模型，sports_ball_checkpoint 应包含 COCO sports ball 类。

执行 python scripts/run_broadcast_v56.py original.mp4 即可在 outputs 下生成可编辑 Blender 和全片白模。可用 --output 指定工作目录。camera.json、球员观测、篮球观测、渲染日志均由入口生成。原片模型推理结束后用同帧叠加核对配准、遮挡、动作首尾和球轨。

使用 [SAM 2.1 人物与物体掩码](sam21-object-masks.md)，在身份已经关联后用轮廓校正人物落点。配置 sam21_checkpoint 到本地 Transformers 版本的模型目录。可用 person_detect_checkpoint 指定自动提示框检测器，省略时复用已有 COCO 检测权重。需要对照时可选择 --position-model detect。

球员动作使用第一代逻辑，根据场地落点、短时速度和球衣外观关联同一人，再把原片关节升到三维。小球使用检测、颜色和手部邻近，短空缺才插值。时间轴需要逐帧保持一致，观测不足的位置仍需注明。移动机位或多切镜应使用通用分支。
