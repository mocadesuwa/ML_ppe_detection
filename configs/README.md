# 双阶段 YOLO 命令与数据目录

在仓库根目录使用项目 Python 环境运行。训练参数集中在 [goggles_yolo.yaml](goggles_yolo.yaml)，其中的路径相对于仓库根目录。

训练第一阶段人脸框时，按[第一阶段训练说明](../docs/face_stage_training.md)准备标签后，用 `python -m scripts.train --stage face` 预检，追加 `--start` 才启动。本机参数只需填在 `local.yaml` 的 `face_train:` 中，未填写则使用内置默认值，但 `face_train.name` 必须显式指定固定实验名（或用 `--name`），留空或写 `auto` 会报错。本机 `model.face` 只负责选用已导出的兼容 ONNX，不会启动检测训练。

## 个人终端配置

首次使用可将 [local.example.yaml](local.example.yaml) 复制为 `configs/local.yaml`（Git 忽略），把 `predict.image` 改成自己的图片路径。已有个人文件时直接编辑。YAML 中的相对路径从仓库根目录计算，Windows 路径可用正斜杠。

```powershell
python -m scripts.train                     # 只预检，打印实际配置、实验名和输入校验值
python -m scripts.train --start             # 明确启动训练
python -m scripts.predict                   # 读取 predict.image
python -m scripts.serve                     # 启动网页、Node 服务与常驻推理进程
python -m scripts.val                       # 开发集验证
python -m scripts.predict --image photo.jpg --device cpu
python -m scripts.predict --image input/
python -m scripts.train --name trial_02 --epochs 10 --batch 4
python -m scripts.val --no-resize-oversize  # 临时按原图上传限制验证
```

- 命令行覆盖个人 YAML。训练其余参数继承正式配置。训练和验证显式传入 `--config configs/goggles_yolo.yaml` 时跳过个人文件。没有个人文件时仍可使用下方原有命令。
- 默认 `seed: random`。每次调用训练命令生成一次种子，短跑和正式训练共用该值。实际种子显示在启动配置、训练结束摘要和 `results/<名称>/run.json` 中。单独预检后再启动会重新抽取；要沿用预检或历史实验的种子，可传 `--seed 42`（替换为实际数值），也可在 YAML 中填写固定整数。
- `device` 供三个命令共用，`train.device` 可单独覆盖训练设备。训练需要 CUDA，首张显卡可写 `"0"` 或 `cuda:0`。单图预测和验证未指定设备时使用 CPU。
- 不再自动编号：默认 `train.name: null`，必须用 `--name trial_02` 或在 `configs/local.yaml` 的 `train.name` 指定固定实验名；留空或写 `auto` 会在预检时报错。预检只打印计划和实验名，不创建 `results/` 或 `dataset/interim/eye_crops/` 目录，也不会扫描已有目录递增编号。正式启动时实际名称写入 `run.json`；已有同名结果或裁片目录会报错保护，不会被覆盖。第一阶段训练和验证同理：分别用 `--stage face --name` 或 `face_train.name`、`face_val.name` 指定固定名称，留空或 `auto` 都会报错。
- 实验名只影响训练输出目录。验证、预测和网页服务仍按配置选择模型。要固定同一次实验，设置顶层 `experiment: trial_02`，它优先于 `train.name`，但仍可被命令行 `--name` 覆盖。训练完成后推理会读取 `results/trial_02/formal/weights/best.pt`，缺失时直接报错；再次训练前请移除该行或改用新的固定实验名，避免与已有实验目录冲突。
- 主分类权重按 `--weights`、`experiment`、`model.classifier`、发布权重的顺序选择。训练起点由 `train.initial_weights` 控制。反向排除权重即使改路径也必须匹配发布校验值。
- `val.resize_oversize: true` 仅在开发验证时缩小超大 JPEG，原图保持不变。网页和单图预测仍按原上传限制处理。

### 文件夹批量预测

将 `predict.image` 设为 `input/`，在仓库根目录创建该文件夹，放入图片后运行 `python -m scripts.predict`。也可以直接指定其他文件夹，例如 `python -m scripts.predict --image "D:\待识别照片"`。根目录下的 `input/` 已加入 Git 忽略列表。

程序按文件名排序，只处理当前目录中的 JPG、JPEG、PNG、BMP 和 WebP，复用同一条推理管线。每张图沿用单图上传限制，超限或损坏时报告失败并继续。无法判断与处理失败分开计数。无对应分类分数时显示 `--`。逐图耗时为模型报告的推理时间，平均耗时按全部尝试计算，包含读图等开销。汇总展示结果分布，不计算准确率。

全部处理成功时退出码为 0，有图片失败时为 1，空目录或参数错误时为 2。指定单个文件仍输出 JSON。

### 拖图识别

启动时终端会显示配置来源、设备、端口、浏览器设置和三份权重路径。推理进程就绪后，模型按需加载。每次请求进入推理进程时会显示图片大小，完成后显示判定、原因、设备和推理耗时。输入被推理进程拒绝时会显示原因。日志不含图片内容。

在已激活项目虚拟环境的终端运行 `python -m scripts.serve`。默认打开 `http://127.0.0.1:8765`，拖入一张单人照片后点击「开始识别」。首次识别会加载模型，后续请求复用同一个进程。按 Ctrl+C 停止服务。

```yaml
server:
  port: 8765
  device: cpu
  open_browser: true
```

网页使用上传的原图，不读取 `predict.image`。模型与命令行预测共享 `experiment` 和 `model` 设置。修改后重启服务，启动日志会显示实际主分类权重路径。省略 `server.device` 时继承顶层 `device`。可用 `python -m scripts.serve --port 8766 --device cpu --no-open-browser` 临时覆盖。直接运行原来的 Node 命令仍默认使用发布权重。

## 原有命令与数据要求

**源码 ZIP 不包含下列本机资产。** 先按要做的任务准备对应文件：

| 操作 | 所需文件 |
| --- | --- |
| 训练预检（不带 `--start`） | `dataset/processed/course300_20261216_yolo/`：`data.yaml`、`manifest.json`、`quality_review.json` 以及各划分的图片、标签；`dataset/processed/course300_20261216_holdout/manifest.json`；人脸定位权重 `weights/yolov8n-face.onnx`；初始分类权重 `results/ppe-yolo-two-stage-20261208/yolo11n-cls.pt`。 |
| 正式训练（带 `--start`） | 同上，另需完整保留集和可用的 CUDA PyTorch。 |
| 开发验证 | 经审核的 course300 派生数据（同上）和三份[推理权重](../README.md#快速开始)；指定 `--weights` 时只替换主分类权重。 |
| 单图或批量预测 | 三份[推理权重](../README.md#快速开始)和待识别原图，不需要训练数据。 |

`course300_20261216_yolo` 由冻结的整图分类数据集 `dataset/processed/course300_20261216` 转换而来，源目录保持不变：

```powershell
python -m scripts.convert_course300
```

转换保留 source 的 train 210 / val 45 / test 45 划分与分组；能按 SHA-256 匹配到 v5 审阅头框的图片沿用头框，其余新图没有人工头框，在 manifest 中记为 `box_xyxy: null`，仅用整图类别生成标签标记。验证时这类样本不统计“人脸定位”，判定和端到端按流程是否返回人脸框计算。`val/test` 保留为独立划分，`test` 清单同时作为训练泄漏检查的 holdout。

第一条命令只检查前置条件，不训练、不生成裁片。验证示例使用刚训练出的主分类权重；要验证发布版，省略 `--weights`。

```powershell
python -m scripts.train --name goggles_run
python -m scripts.train --name goggles_run --start
python -m scripts.val --weights results/goggles_run/formal/weights/best.pt --device cpu
python -m scripts.predict photo.jpg --device cpu
```

- **训练**先核对派生数据指纹与审核记录。加 `--start` 才会生成裁片，并在 CUDA 上按配置依次短跑和训练。使用新实验名称，裁片写入 `dataset/interim/eye_crops/<名称>/`，权重、指标和运行记录写入 `results/<名称>/`。旧 v5 数据仍可把 `data.train` 和 `data.holdout` 指回原路径用于历史对照。
- **验证**在 course300 开发验证分区上使用与网页相同的推理链路（包括反向排除），分别输出定位、定位成功后判定、端到端的计数。有头框的行沿用原实验的头框包含规则；整图派生数据中新图没有人工头框，不统计定位分母，定位后判定与端到端按流程是否返回人脸框计算。 原图超出上传限制会单列为拒收。可另加 --resize-oversize，仅在内存等比缩小超大 JPEG，结果与原图验收分开看。也可省略 `--weights` 查看当前发布版权重在同一分区上的表现。
- 验证结束时，中文摘要写入标准错误流，原有 JSON 保留在标准输出。运行 `python -m scripts.val > val.json` 可将 JSON 单独保存，终端仍显示摘要。端到端准确率的分母包括输入被拒收的图片。
- **预测**接受一张原图或一个图片文件夹，默认调用与网页相同的三份权重和推理代码。实验权重可通过 `--weights` 显式指定。

本机统一原图库位于 `dataset/raw/unified_originals/`，通过 `manifest.json` 和 `index.csv` 核对来源、原图和已有标注；`dataset/raw/originals/` 是按 `<sha256><ext>` 平铺的 901 张冻结清单原图稳定池（700 张 course1000 独有原图 + 201 张 challenge 原图），旧路径由本机 `dataset/path_map.v1.json` 与 `src/common.py` 的只读 resolver 映射。冻结的 v5 及历史保留集位于 `dataset/processed/`（`head_detection_v5` 150 图为独立副本，并非硬链接到 raw；`dataset/goggles/` 下保留 3 个 NTFS Junction 兼容入口），YOLO 数据格式、样本划分和指纹继续有效。请按只读数据使用这些路径；仓库仅发布代码和汇总报告。[实验版本与结果](../docs/reports/goggles_two_stage_benchmarks.md)

正式训练辅助代码在 `scripts/goggles_training.py`。不含发布版反向排除的历史实验应在独立工作树使用历史提交 `4a8e5c2` 的代码复现，不要改用发布入口重算旧结果。

旧头像裁剪工具、运行命令和示例清单可在归档前的 Git 快照中查阅。[历史头像裁剪说明](https://github.com/mocadesuwa/ML_ppe_detection/blob/eab5ffec7698e0787bd73c6659fd2d439771e8b3/docs/head_crops.md)
