# SAM 3.1 资产跟踪

输入为同一原片、逐帧相机和可选的光轴深度。资产类别用短英文文本指定。从 SAM 3.1 Multiplex 接收实例掩码和轨迹编号。同类资产使用同一个视频会话，按本地显存预算分段，接缝用重叠帧匹配编号。

运行需要 Meta 官方 sam3 代码、SAM 3.1 Multiplex checkpoint、CUDA PyTorch、OpenCV、NumPy 和 SciPy。实测环境为 RTX 4090、Torch 2.8 + CUDA 12.8。通过 PYTHONPATH 使用独立依赖目录时包含 sam3 源码目录。此包包含管线代码，权重与场景素材单独配置。

```bash
python scripts/track_assets_3d.py original.mp4 camera.json sam3.1_multiplex.pt output \
  --class-name 'basketball player' --class-name 'orange basketball' \
  --class-name 'basketball hoop' --class-name 'basketball backboard' \
  --class-name 'basketball referee' --depth shot_000000.npz
```

camera.json 包含 size、fps、params 和 center，或用 centers 提供逐帧光心。params 每项为世界到相机的旋转向量与焦距的自然对数，主点为图像中心。移动相机可填写在同一公制世界系下的视觉定位或 SLAM 结果。深度文件包含 depth 和 indices 数组，indices 与相机帧一一对应，depth 是光轴深度。固定光心的《篮球》用已标定球场上的地面采样对齐深度尺度。从掩码内部取稳健深度，再通过相机反投影与 EKF 估计位置和速度。物体尺寸为成像平面上的近似宽高。

asset_tracks.jsonl 每行一帧，给出类别、实例 ID、可见状态、掩码引用、二维框、三维位置与速度。observed 表示有当前帧掩码，predicted 表示短期状态预测。filter_update 用于区分三维滤波采用该帧观测还是保留预测。深度不可用时，能落在球场平面的人物可以用脚端，其他目标保留二维信息。asset_masks.zip 中的轮廓是按 box 裁切后的 PNG，文件路径以输出记录为准。

3D EKF 基于可用的当前源深度。缺少预测深度或发生错误身份关联时应以实际画面核验，短期预测单列。SOVTrack 是独立替代或对照，运行本入口依赖 SAM 3.1 的原生关联。
