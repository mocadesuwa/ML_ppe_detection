# 第一阶段：单独训练人脸定位器

这里只训练 `face` 的边界框，不分类护目镜。统一入口 `python -m scripts.train` 默认训练第二阶段；加 `--stage face` 切到第一阶段。第二阶段只用现有的人脸权重裁图，不更新它。下面命令从仓库根目录、在已准备好的项目虚拟环境运行。

## 1. 现役数据与审核检查（DS-REF-01）

现役第一阶段数据是 DS-REF-01 冻结的 `dataset/faces/`，来源目录为 `dataset/originals/`：

- 255 张图 / 255 个人脸标签，`train` 210 / `val` 45；**无 test 分区**，不创建 `images/test` 或 `labels/test` 空壳，也不把 `val` 冒充 `test`。
- 标签是真实人脸框，不是护目镜整图标记：每行 `0 中心X 中心Y 宽 高`，坐标按原图宽、高归一化；`data.yaml` 为相对路径版本（`path: .`、`train: images/train`、`val: images/val`、`names: 0: face`，66 B）。
- 逐图审核证据保存在 `dataset/metadata/faces_labels_manifest.json`、`faces_mapping.jsonl`、`derived_relations.json`、`versions.json` 与 `checksums.json`：255/255 记录 `review_status: approved`，并绑定来源 `review.csv` 的路径与 SHA-256 及全部图像/标签/`data.yaml` 哈希。活动入口**不要求** `dataset/faces/review.csv` 存在，禁止在 `dataset/faces` 伪造 `review.csv`、`images/test` 或改写任何冻结文件。

```powershell
python -m scripts.face_stage check
```

默认检查 `dataset/faces`（来源 `dataset/originals`），fail-closed 核验 train 210 / val 45、255 图/255 标签、无 test、仅类别 `0: face`、真实人脸框且标签规范有效、图像与标签一一对应、无重复/跨区、`data.yaml` 相对路径仅在 `dataset/faces` 内、图像/标签/`data.yaml` 与 metadata 审核证据及 `checksums.json` 哈希绑定，并确认图像与 `dataset/originals/images/` 规范原图硬链一致。任一缺失、未批准、哈希不符、路径越界或额外 test/review 文件都会报错；检查只读，不改写冻结 `data.yaml` 或创建目录。`--stage face` 预检执行同一检查。

### 历史显式复现（非现役）

旧 `dataset/processed/course300_20261216_yolo` 预标 → `dataset/processed/face_detect_v1` 人工 `review.csv` 审核流程仅用于显式历史复现。旧树已退役，不在正式 `dataset/` 中，不得作为默认或重建；仅当显式传入旧 `--source`/`--dataset` 且旧树可用时才保留原严格逻辑：旧 `prepare` 从源 `images/{train,val,test}` 复制 train/val、用 `weights/yolov8n-face.onnx` 预标且只读 test 哈希查重；旧 `check` 仍要求 `review.csv` 全部 `approved`、源划分不变、标签范围有效，并在 `save=True` 时按旧语义写旧 `data.yaml`（不进入正式 `dataset/`）：

```powershell
python -m scripts.face_stage check --source <旧源目录> --dataset <旧目录>
```

## 2. 手动启动单类检测训练

默认 `face_train.data` 为 `dataset/faces/data.yaml`、`face_train.source` 为 `dataset/originals`（旧路径只能通过显式历史配置使用，不回退为默认）。不再自动编号：必须用 `--name` 或在 `configs/local.yaml` 的 `face_train.name` 指定固定实验名（`name: auto` 已停用，会报错退出；历史 `face_001` 等目录仍可读取和命名）；短跑 `smoke_epochs: 2` 成功后，再从同一初始权重跑正式训练 `epochs: 20`，其余参数也可在 `configs/local.yaml` 的 `face_train:` 下覆盖；现有 `train:`、顶层 `experiment` 和推理的 `model.face` 都不影响第一阶段。显式传入 `--config <stage.yaml>` 会跳过本机 `configs/local.yaml`，便于无本机覆盖的默认预检。训练前（含不加 `--start` 的预检）会按 metadata 审核/哈希证据重新只读核验冻结数据集，不改写 `data.yaml` 或其他冻结文件，不创建目录。

`yolov8n.pt` 是通用检测初始权重；也可指定兼容且可训练的同架构人脸 `.pt`。现用的 `.onnx` 只用于预标与推理，不作为常规训练起点。命令会在 CUDA 上真正开始训练，短跑和正式训练分别写入同一个实验目录下的 `smoke/` 和 `formal/`；短跑异常时不会开始正式训练。`workers=0` 适合先在本项目 Windows 环境确认流程。

```powershell
python -m scripts.train --stage face --name face_formal_v1
python -m scripts.train --stage face --name face_formal_v1 --start
python -m scripts.train --stage face --name face_formal_v2 --epochs 30 --start
```

第一阶段默认读取 `configs/local.yaml` 顶层的 `seed`，与第二阶段统一。允许非负整数或 `random`；需要第一阶段单独设置时，`face_train.seed` 可覆盖顶层，`--seed` 优先级最高。`random` 每次调用取一个值，同一次正式训练命令的 `smoke` 和 `formal` 共用。分别启动两个阶段时，若要求种子也相同，请把顶层改成固定整数。

## 3. 独立验证第一阶段

在本地 `face_val.weights` 填写要验证的 `.pt`，或用 `--weights` 覆盖。`face_val` 继承 `face_train` 的 `data`、`source`、`device`、`imgsz`、`batch`、`workers`（默认即 `dataset/faces/data.yaml`、`dataset/originals`），也支持单独设置 `project` 和 `name`。验证同样不再自动编号：必须用 `--name` 或设置固定的 `face_val.name`（`auto` 会报错）。预检只验证 `val` 45 张并按 metadata 审核/哈希证据 fail-closed 核验整个冻结数据集，不创建或消费 `test` 分区。

```powershell
python -m scripts.val --stage face --name face_val_v1
python -m scripts.val --stage face --name face_val_v1 --start
python -m scripts.val --stage face --name face_val_v1 --weights results/face_detection/face_formal_v1/formal/weights/best.pt --start
```

第一条只打印计划，不创建目录，也不改写冻结 `data.yaml`/dataset。正式验证只评估已审核的 `val`（45 张），不跑 test、不修改权重或线上配置。`results/face_validation/<实验名>/metrics.json` 记录权重哈希、数据/来源、验证图数和 P、R、mAP50、mAP50–95；同目录还有检测混淆矩阵和曲线。这里的指标只评价人脸框，不代表护目镜分类效果。

## 4. 导出并验收

统一到短跑、正式两段前创建的旧实验仍使用原来的 `<实验名>/weights/` 路径。

先看验证集的漏框、误框和框的位置，而不是看护目镜分类准确率。导出固定输入、无内置 NMS 的 ONNX，用真实单人开发样本走项目现有 OpenCV 预处理和解码路径：

```powershell
yolo export model=results/face_detection/face_formal_v1/formal/weights/best.pt format=onnx imgsz=640 batch=1 dynamic=False nms=False
python -m scripts.face_stage verify-onnx --model results/face_detection/face_formal_v1/formal/weights/best.onnx --image input/photo.jpg
```

把 `input/photo.jpg` 换成真实图片路径。期望原始输出为 `[1, 5, 8400]`；维度正确仅表示通过接口检查。固定第二阶段权重和判据，在同一批开发原图上比较旧、新模型的漏框、误框和眼周裁切质量，确定版本后才跑独立保留集。验收通过才手工把本机 `configs/local.yaml` 的 `model.face` 改到新 ONNX；不会自动修改运行配置、输出权重或线上版本。

标注、图片、训练权重和 `local.yaml` 均为本机文件，不随 Git 提交。
