# v5.1 · 固定转播机位与球轨

同一镜头内光心基本固定、摇移和变焦明显、原片呈现标准 NBA 场地时，可以用本分支。当前案例验证于 16:9、30 fps。若是运动机位或多切镜，仍按主流程分别处理。

从原片运行 `python scripts/run_broadcast_v51.py input.mp4 new_output runtime.json`。脚本使用空的工作目录。运行环境需要 OpenCV、NumPy、SciPy、PyTorch、Ultralytics、PyAV、Depth Pro 2、Blender 和 FFmpeg。runtime.json 指定 depth_python、depth_pythonpath、pose_pythonpath、pose_checkpoint、pose_onnx、bodd_onnx、depth_model、depth_focal、blender 和 ffmpeg。权重由使用方提供。

固定机位用相邻帧的双向光流和稳健单应矩阵测量背景位移，用油漆区角点和篮圈约束构图，联合拟合共享光心、转角和焦距。每帧写入 Blender 相机。分别记录原片留出点的绝对位置误差、相对原片背景位移和相邻位移变化的误差。光流项也参与拟合，需再用独立标记和最终渲染评估。

以全帧姿态、分块姿态和专项检测框融合球员、裁判观测。遮挡时依据位置、速度、局部姿态、球衣外观、角色类别接续轨迹。工程可在密集观测之间减少姿态关键帧。观测空缺时的动作与人物身份需结合原片复核。

对球轨缺测，从原始分辨率多尺度重检，比较前后模板跟踪结果与邻帧候选。导出的 ball_evidence_final.json 分别标出直接检测、模板双向一致、短插值、手腕约束和速度约束推断。缺少支持的帧保留缺失。在相机已定稿后重新反投影球与人物，用 Blender 复开检查可见帧和角色连续性。参考工程和参考视频只进入对照与评估步骤。
