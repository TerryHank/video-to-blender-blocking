# 核验静态重投影

执行者从当前原片留出未用于求解的同帧或跨帧静态观测。A/B 使用同一份轨迹观测，两组都成功投影的轨迹用于成对误差比较，各组单独统计覆盖率。

`scripts/measure_reprojection.py` 会从起始帧的像素发射射线到当前可见网格，再用后续帧的相机投影命中点。结果同时受相机与场景几何影响。工具读取当前 Blender 工程，并在后台调整核验用分辨率，工程文件本身无需另存。适用透视或正交相机与对齐后的源帧观测；鱼眼或全景需要使用相应的投影模型。

## 观测文件

- `width`、`height` 为源画面像素尺寸。默认画面帧号 0 对应 Blender 场景起始帧。可用 `frame_offset` 指定其他映射，即 Blender 帧号 = 0 基源帧号 + `frame_offset`。可选 `scene` 指定 Blender 场景名称。
- `pairs` 每项有 `a`、`b` 表示起止源片帧号，`p`、`q` 是对应的起止像素坐标列表。可用 `shot` 写镜头名称，按镜头汇总。
- 可选 `static_objects` 为允许命中的固定物体名。被前景挡住导致无法匹配、无命中或投影在相机后方的点记为缺失，计入总样本和覆盖率。若原片轨迹可见但预测点投出画面，仍保留其像素误差并标记出画。轨迹键由数组中的帧对与点索引生成，供跨组配对。

```text
blender -b scene.blend --disable-autoexec --python-exit-code 1 --python <skill>/scripts/measure_reprojection.py -- observed.json reprojection.json
```

报告包含全局与逐镜头 P50/P90、覆盖率、命中点和原始误差、最差帧对。结合场景结构和主体叠加检查区分误差来源。只评相机时可以直接重投影已知三维地标，并把此类指标与射线命中法分开。
