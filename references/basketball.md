# 固定机位篮球转播

单段固定光心、广角摇移或变焦、可见 NBA 标准场地时，使用 scripts/run_broadcast_v57.py。唯一素材是原视频。从当前画面自动取油漆区、篮圈和背景光流，拟合共享光心、每帧朝向和焦距。

安装用 JSON 需要 sam21_checkpoint、vitpose_checkpoint、blender、ffmpeg。前两者指向本地 Transformers 格式的 SAM 2.1 Hiera 权重和 ViTPose++ Small 权重。验证环境使用 CUDA 和 Transformers 4.57.6。模型在 WSL 内运行时，Blender 与 FFmpeg 可以指向 /mnt 下的 Windows 可执行文件。

执行 python scripts/run_broadcast_v57.py original.mp4 --runtime runtime.json。可用 --output 指定新目录。入口从原片重算相机、人物和球，输出 Blender、带原声的白模、逐帧掩码和运行报告。

人物和球的轮廓、跨帧身份使用 [SAM 2.1](sam21-object-masks.md)。ViTPose++ 输出 COCO 的 17 个人体关节。相机将画面观测升到三维，脚端结合场地约束。可见区间有证据，短空缺的插值单列核对。移动机位或多切镜使用通用分支。
