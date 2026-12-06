# SAM 2.1 多物体分割

原视频是素材入口。从当前帧定位需要的目标。YOLO Detect 的检测框可自动作为 SAM 2.1 的提示，类别来源于检测器。目标在检测器类别外时，可以直接在原片帧上取框，框的标签用于下游关联。重叠或长遮挡后按原片检查身份接续，逐帧掩码的编号只用于定位本帧的实例。

## 独立分割

使用 scripts/segment_objects_sam21.py，参数依次为视频、SAM 2.1 Transformers 模型快照路径和输出目录。用 --detector 指定现有 YOLO Detect 权重，可用 --classes 筛选类别。--prompts 接受可选的帧号到目标列表的 JSON，帧号从 0 开始。每项目标含 label 和 box，box 顺序为原图像素左、上、右、下。只需检查局部时用 --frames 指定帧号。

object_masks.zip 中的 manifest.json 记录每帧的标签、提示框、掩码文件、原图左上角 origin 和宽高 size。每张 PNG 是单个实例的二值掩码裁图。渲染或反投影时把它贴回原图坐标。在掩码质量不足处保留框证据。若需要知道远近或遮挡的深度关系，使用同帧相机、深度与原片画面补充。

## 篮球入口

scripts/run_broadcast_v56.py 默认运行 SAM 2.1。安装配置中设置 sam21_checkpoint 指向本地 sam2.1-hiera-* Transformers 模型目录。可用 sam_pythonpath 指定该环境的 Python 依赖目录。检测权重复用安装配置的 person_detect_checkpoint 或 sports_ball_checkpoint。人员轮廓的脚端只校正已经关联的第一代轨迹。缺少可用轮廓时用同帧的框或姿态位置。

可用 --sam-classes 限定自动检测类别，用 --sam-prompts 传入从原片取框的 JSON，格式与独立分割相同。需要用轮廓校正人物落点时，在自动检测类别中保留 person。

能同时生成 object_segmentation 中的掩码归档和可编辑 Blender 工程。仅需原视频，模型路径属于运行环境配置。球门、篮板和道具的掩码可供独立建模，三维形体仍需结合相机与几何证据。
