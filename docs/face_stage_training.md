# 第一阶段：单独训练人脸定位器

这里只训练 `face` 的边界框，不分类护目镜。统一入口 `python -m scripts.train` 默认训练第二阶段；加 `--stage face` 切到第一阶段。第二阶段只用现有的人脸权重裁图，不更新它。下面命令从仓库根目录、在已准备好的项目虚拟环境运行。

## 1. 生成本地候选标注

需要原有 course300 派生数据和 `weights/yolov8n-face.onnx`：

```powershell
python -m scripts.face_stage prepare
```

只复制原图 train / val，保留原来的划分。只读取 test 的哈希用于查重，不复制到训练目录。结果在 `dataset/processed/face_detect_v1/`，不会覆盖已有目录。可用 `--dataset dataset/processed/face_detect_v2` 另开一版；后续 `check` 使用同一路径。

`labels/train/`、`labels/val/` 里的框是**预标，不是真值**。逐张打开整图和对应标签：修掉误框、补漏框。戴不戴护目镜都标 `face`；背面确实没有可见脸，标签可以为空。每行是 `0 中心X 中心Y 宽 高`，坐标按原图宽、高归一化。审完一张，把 `review.csv` 对应的 `review` 从 `pending` 改成 `approved`，不要批量批准未看过的样本。

```powershell
python -m scripts.face_stage check
```

检查审核状态、原图和划分是否改变、标签范围是否有效。通过后才生成供检测训练使用的 `dataset/processed/face_detect_v1/data.yaml`。每次更改标签后，先重跑 `check` 再训练。

## 2. 手动启动单类检测训练

不再自动编号：必须用 `--name` 或在 `configs/local.yaml` 的 `face_train.name` 指定固定实验名（`name: auto` 已停用，会报错退出；历史 `face_001` 等目录仍可读取和命名）；短跑 `smoke_epochs: 2` 成功后，再从同一初始权重跑正式训练 `epochs: 20`，其余参数也可在 `configs/local.yaml` 的 `face_train:` 下覆盖；现有 `train:`、顶层 `experiment` 和推理的 `model.face` 都不影响第一阶段。训练前会重新核验审核记录；不加 `--start` 仅打印计划，不创建目录。

`yolov8n.pt` 是通用检测初始权重；也可指定兼容且可训练的同架构人脸 `.pt`。现用的 `.onnx` 只用于预标与推理，不作为常规训练起点。命令会在 CUDA 上真正开始训练，短跑和正式训练分别写入同一个实验目录下的 `smoke/` 和 `formal/`；短跑异常时不会开始正式训练。`workers=0` 适合先在本项目 Windows 环境确认流程。

```powershell
python -m scripts.train --stage face --name face_formal_v1
python -m scripts.train --stage face --name face_formal_v1 --start
python -m scripts.train --stage face --name face_formal_v2 --epochs 30 --start
```

第一阶段默认读取 `configs/local.yaml` 顶层的 `seed`，与第二阶段统一。允许非负整数或 `random`；需要第一阶段单独设置时，`face_train.seed` 可覆盖顶层，`--seed` 优先级最高。`random` 每次调用取一个值，同一次正式训练命令的 `smoke` 和 `formal` 共用。分别启动两个阶段时，若要求种子也相同，请把顶层改成固定整数。

## 3. 独立验证第一阶段

在本地 `face_val.weights` 填写要验证的 `.pt`，或用 `--weights` 覆盖。`face_val` 可配置 `data`、`source`、`device`、`imgsz`、`batch`、`workers`（未写则沿用 `face_train`），也支持单独设置 `project` 和 `name`。验证同样不再自动编号：必须用 `--name` 或设置固定的 `face_val.name`（`auto` 会报错）。

```powershell
python -m scripts.val --stage face --name face_val_v1
python -m scripts.val --stage face --name face_val_v1 --start
python -m scripts.val --stage face --name face_val_v1 --weights results/face_detection/face_formal_v1/formal/weights/best.pt --start
```

第一条只打印计划，不创建目录。正式验证只评估已审核的 `val`，不跑独立测试集、不修改权重或线上配置。`results/face_validation/<实验名>/metrics.json` 记录权重哈希、验证图数和 P、R、mAP50、mAP50–95；同目录还有检测混淆矩阵和曲线。这里的指标只评价人脸框，不代表护目镜分类效果。

## 4. 导出并验收

统一到短跑、正式两段前创建的旧实验仍使用原来的 `<实验名>/weights/` 路径。

先看验证集的漏框、误框和框的位置，而不是看护目镜分类准确率。导出固定输入、无内置 NMS 的 ONNX，用真实单人开发样本走项目现有 OpenCV 预处理和解码路径：

```powershell
yolo export model=results/face_detection/face_formal_v1/formal/weights/best.pt format=onnx imgsz=640 batch=1 dynamic=False nms=False
python -m scripts.face_stage verify-onnx --model results/face_detection/face_formal_v1/formal/weights/best.onnx --image input/photo.jpg
```

把 `input/photo.jpg` 换成真实图片路径。期望原始输出为 `[1, 5, 8400]`；维度正确仅表示通过接口检查。固定第二阶段权重和判据，在同一批开发原图上比较旧、新模型的漏框、误框和眼周裁切质量，确定版本后才跑独立保留集。验收通过才手工把本机 `configs/local.yaml` 的 `model.face` 改到新 ONNX；不会自动修改运行配置、输出权重或线上版本。

标注、图片、训练权重和 `local.yaml` 均为本机文件，不随 Git 提交。
