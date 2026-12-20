<p align="center">
  <img src="assets/goggles.png" width="80" height="80" alt="护目镜项目图标">
</p>

# 实验室护目镜佩戴识别

给一张单人静态照片，程序会返回 **已佩戴护目镜**、**未佩戴护目镜** 或 **无法判断**。可以在网页拖入一张照片，也可以在终端一次处理整个文件夹。两种方式共用同一套推理代码。

[快速开始](#快速开始) · [启动识别](#启动识别) · [个人配置](#个人配置) · [训练与验证](#训练与验证) · [常见问题](#常见问题) · [代码分区](#代码分区)

## 当前模型表现

演示版使用 **Course1000 E06 seed123 + R13 判定规则**。在清洗补齐的 V2 验证集上，150 张照片中判对 141 张、判错 8 张、无法判断 1 张。拒判计入准确率分母。

| 指标 | 结果 | 计算依据 |
|---|---:|---|
| 端到端准确率 | **94.00%** | 141 / 150 |
| 佩戴精确率 | 93.33% | 判为佩戴的 60 张中有 56 张正确 |
| 佩戴召回率 | 91.80% | 实际佩戴的 61 张中识别出 56 张 |
| 佩戴 F1 | 92.56% | 精确率与召回率的调和平均 |
| 未佩戴误报率 | 4.49% | 4 / 89，超过 4% 目标 |
| 判定覆盖率 | 99.33% | 149 / 150 |
| 无法判断率 | 0.67% | 1 / 150 |

E06 沿用原训练权重，未在 V2 上重训。以上为开发验证结果，不能据此推断独立测试集准确率。详见 [R13 推理评估](docs/reports/round13-image-inference-delivery.md) 和 [R14 模型选择](docs/reports/round14-clean-binary-eval.md)。

- **人脸定位**单独使用 45 张有审核框的验证图，IoU ≥ 0.5 时命中 43 张，召回率 **95.56%**。这些图片与原验证集重合，详见[定位评估](docs/reports/round11-face-localization.md)。
- **PPT 案例**按目视标签核对同一批 20 张照片，原图准确率 **65%**（13/20），幻灯片裁剪版 **70%**（14/20）。详见[逐页结果与误判分析](docs/reports/ppt-image-results.md)。
- **本机 CPU 性能**在 100 张图片同时提交时，100 个请求均成功，全部完成耗时 7.564 秒，端到端 P95 为 7.075 秒。详见[压测环境与结果](docs/reports/round16-backend-performance.md)。

[本机验收指南](docs/round16-acceptance-guide.md)

**已配好环境？** 在项目根目录打开 PowerShell，确认已使用项目虚拟环境，然后按需求选一条命令。首次使用请先准备[依赖和三份权重](#快速开始)。

| 想做什么 | 命令 | 结果 |
| --- | --- | --- |
| 网页拖图识别 | `python -m scripts.serve` | 启动网页、Node 服务和常驻 Python 推理进程 |
| 识别一张图片 | `python -m scripts.predict --image "D:\照片\test.jpg"` | 输出单张图片的 JSON 结果 |
| 批量识别 | `python -m scripts.predict --image input/` | 逐张显示结果，最后汇总数量和耗时 |
| 使用个人配置中的图片或目录 | `python -m scripts.predict` | 读取 `predict.image` |
| 检查训练条件 | `python -m scripts.train` | 显示配置和实验名，不创建目录、不开始训练 |
| 正式训练 | `python -m scripts.train --start` | 在 CUDA 上训练并保存新实验 |
| 验证模型 | `python -m scripts.val` | 在有标注的开发集上输出 JSON 和中文摘要 |

## 快速开始

### 1. 准备项目和权重

[下载项目 ZIP](https://github.com/mocadesuwa/ML_ppe_detection/archive/refs/heads/main.zip) 并解压，或克隆仓库。打开能同时看到 `README.md`、`scripts/`、`src/` 和 `configs/` 的文件夹。在资源管理器地址栏输入 `powershell` 并回车，后面的命令都在这里执行。

**源码不包含模型权重和训练数据。** 只做识别时，将下列三个标准名文件放入项目根目录的 `weights/`，并保留 `weights/manifest.json` 与 `weights/README.md`。演示/服务只使用这一套固定模型与单套常驻管线（无模型选择/切换 UI、无多模型或 S2 加载）。旧版 MobileNet 分类权重无法用于当前推理流程。

| 文件名 | 用途 | SHA-256 |
| --- | --- | --- |
| [`weights/face.onnx`](weights/README.md) | 人脸定位（下载后按此名称保存） | `fd27189bfe5750a017648445700473459a6d02e7c3b0a3bfd8a54af77dd3b046` |
| [`weights/goggles.pt`](weights/README.md) | 护目镜佩戴分类（演示选择 course1000 E06 seed123） | `d863fb2574ab3ebdc289196de4d6259e243afe058b1c02d7ac53b653ef593bff` |
| [`weights/reverse.pt`](weights/README.md) | 普通眼镜反向排除 | `18df0912d5d5037dec57cbb7f0d3f299c2b4741dc6f268f36928be3064e52626` |

`weights/face.onnx` 可从 [deepghs/yolo-face 的 model.onnx](https://huggingface.co/deepghs/yolo-face/resolve/f021c3c2ca45fff1a575b5925c3a9d3ef1eb4a43/yolov8n-face/model.onnx) 下载后按标准名保存。两份本项目分类权重尚未公开发布，请联系维护者获取可分发的版本，不要使用旧 Release 的权重替代。

当前**单一演示模型**为 `course1000-e06-seed123-demo`（训练集 `course1000_v1_20261219`，默认 CPU）：按用户要求将演示默认佩戴分类器切换为 course1000 训练的最佳单模型 E06 seed123，属于**演示选择、非生产门槛达标**；正式生产记录仍为 [production-2026-12-16.md](docs/releases/production-2026-12-16.md)（`course300-20261216`）。历史切换记录与旧口径见 [演示切换记录](docs/releases/demo-2026-12-19-course1000-e06-seed123.md)；其后 Round 13 仅做 3 项最小规则/阈值改动并完成清洗工作集回补，Round 14 的 E09/E10 未达目标且无净收益未切换，现役仍为 E06+R13：V2 val150 **141/150=94.0%**、佩戴 P93.33%、R56/61=91.80%、未戴 FP 4/89=4.49%、拒判 1（未戴 FP 仍高于 ≤4% 目标，如实披露；PPT 13/20、14/20 仅诊断非盲测），权重/数据/生产与回滚资产未改；详见 [weights/README.md](weights/README.md)、[weights/manifest.json](weights/manifest.json)、[Round13 报告](docs/reports/round13-image-inference-delivery.md)、[Round14 报告](docs/reports/round14-clean-binary-eval.md)、[Round16 验收指南](docs/round16-acceptance-guide.md)。

**演示 `weights/` 目录只保留上述三个标准权重、`manifest.json` 和 `README.md`（可含 `.gitkeep`）。** 旧 face/reverse 别名副本（`yolov8n-face.onnx`、`goggles-reverse-type.pt`）、上一默认/正式生产 course300 分类权重（原 `goggles-yolo11n-cls-course300.pt`，SHA `23f84b58…`）、2026-12-09 回滚分类权重（`goggles-yolo11n-cls-reverse-v1.pt`）及未用基础权重（`yolo11n.pt`、`yolo26n.pt`）已离线归档到 `.archive/weights/offline/`（含 `CHECKSUMS.json` 与恢复/回滚方法），默认入口不加载。**默认入口对 E06 固定 SHA 校验，缺失或漂移立即失败，不静默回退 course300；旧 classifier 别名 `weights/goggles-yolo11n-cls-course300.pt` 不再映射到新 E06**，历史 E00 等配置复现时需按归档说明显式恢复旧文件；face/reverse 旧名仍映射标准名。未选候选/历史实验（如 E07、S2 集成）只保留在 `results/` 离线证据中，不进入 `weights/`、不自动升级。演示与并发/容量边界、风险与运行指南见 [docs/round7-demo-guide.md](docs/round7-demo-guide.md) 和 [Round 8 交付报告](docs/reports/round8-demo-switch-delivery.md)。

```powershell
Get-FileHash .\weights\face.onnx, .\weights\goggles.pt, .\weights\reverse.pt -Algorithm SHA256
```

### 2. 创建 Python 环境

下面以 64 位 Windows 和 [Python 3.12](https://www.python.org/downloads/release/python-31210/) 为例。已有可用的 `.venv` 时只需激活，无需重新创建。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -c "import sys; print(sys.executable)"
```

最后一行应指向项目中的 `.venv\Scripts\python.exe`。如果新终端没有自动激活，重新执行第二行即可。也可以把后续命令中的 `python` 换成 `.\.venv\Scripts\python.exe`。

### 3. 按用途安装依赖

**只做 CPU 识别或开发集验证**，在已激活的虚拟环境中运行：

```powershell
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt ultralytics==8.4.174
```

**需要训练**，请使用与本机显卡及驱动兼容的 CUDA 版 PyTorch 和 torchvision，再安装 [requirements.txt](requirements.txt) 中的依赖。[requirements-lock.txt](requirements-lock.txt) 记录了项目验证过的一组 Windows/CUDA 版本。训练前用下列命令确认当前解释器能使用 GPU：

```powershell
python -c "import torch; print(torch.cuda.is_available())"
```

**使用网页**还需要 [Node.js](https://nodejs.org/) 20 或更高版本，可用 `node --version` 检查。仓库已附带编译好的网页和服务，直接启动无需运行 `npm install`。仅使用 Python 预测、训练和验证时无需安装 Node.js。

## 启动识别

### 在网页拖入照片

```powershell
python -m scripts.serve
```

服务默认打开 [本机网页](http://127.0.0.1:8765)。看到“本机服务已连接”后，拖入一张照片或点击“选择图片”，确认预览，再点击“开始识别”。结果可以下载为 JSON。

终端会显示实际使用的模型路径、设备和端口。首次识别时按需加载模型，后续请求复用同一进程。照片在服务所在机器的内存中处理。使用期间保持终端打开，按 **Ctrl+C** 停止服务。临时改端口或关闭自动打开浏览器可用：

```powershell
python -m scripts.serve --port 8766 --no-open-browser
```

### 在终端识别单图或整个文件夹

```powershell
python -m scripts.predict --image "D:\照片\test.jpg"
python -m scripts.predict --image "D:\照片"
```

单图输出包含判定、原因、图片尺寸、模型校验值和耗时。有分类分数时还会显示各类别分数。文件夹模式按文件名顺序处理当前层的图片，跳过其他文件和子目录。遇到损坏或超限图片会记录失败并继续，其余图片仍可得到结果。

批量汇总把“无法判断”和“处理失败”分开计数。文件夹里的图片无需标注，因此这里只统计识别结果的分布。要计算准确率，请使用[双阶段验证](#双阶段验证)。

### 识别范围

- 支持静态 JPG、JPEG、PNG、BMP 和 WebP。单张最多 8 MiB，宽高各至少 16 像素，总像素最多 1600 万。
- 护目镜应正确覆盖双眼。普通眼镜、太阳镜和推到额头上的护目镜均按未佩戴处理。
- 多人、背脸、没有可靠人脸或佩戴证据不足时，可能返回“无法判断”。建议换用眼部清晰、正面可见的单人照。
- 活动应用仅支持本机静态单人图片与前后端。视频模块已按 Round 10 决定彻底下线，素材/代码/标注/许可归档至 `.archive/video/round10/`，不再作为活动入口。
- 分类分数只反映模型对当前裁片的判断。项目用于课程演示和实验，实验室安全检查仍需人工确认。

## 个人配置

需要固定设备、输入目录或训练参数时，复制一次[配置模板](configs/local.example.yaml)。已有个人配置会保留。

```powershell
if (-not (Test-Path .\configs\local.yaml)) {
    Copy-Item .\configs\local.example.yaml .\configs\local.yaml
}
```

编辑 `configs/local.yaml`。下例让网页和命令行推理使用 CPU，训练使用第一块 CUDA 显卡。相对路径从项目根目录计算。

```yaml
device: cpu
seed: random

server:
  port: 8765
  device: cpu
  open_browser: true

predict:
  image: input/

train:
  name: trial_01  # 必填固定实验名，不能留空或写 auto
  device: "0"
  smoke_epochs: 2
  epochs: 20
  batch: 8

val:
  resize_oversize: false
```

如果使用上面的 `input/`，请在项目根目录创建该文件夹并放入照片。以后运行 `python -m scripts.predict` 即可。网页始终使用你上传的图片。`configs/local.yaml` 和 `input/` 均已加入 Git 忽略列表。

命令行显式参数优先于个人配置。训练不再自动编号：必须在 `configs/local.yaml` 的 `train.name` 填写固定实验名，或在命令中传入 `--name <实验名>`；留空或写 `auto` 会在预检时报错。训练未填写的其他参数沿用 [goggles_yolo.yaml](configs/goggles_yolo.yaml)。训练和验证显式传入 `--config <YAML>` 时完全跳过 `configs/local.yaml`，不叠加本机覆盖；个人配置若仍写 `dataset/processed/`、`dataset/interim/` 等已退役路径会被训练预检拒绝，需删除该覆盖或改用 `dataset/...` 新入口。更多路径、设备和权重选项见[配置说明](configs/README.md)。

## 训练与验证

### 单独训练第一阶段（人脸定位）

第一阶段和第二阶段是独立任务。要训练人脸框，请走[第一阶段训练流程](docs/face_stage_training.md)；现役人脸数据入口为 `dataset/faces/`（`data.yaml`、`images/{train,val}`、`labels/{train,val}`，共 255 张真实人脸框图、210/45 划分，无 test 空壳），审核与数据约定以该文档为准。默认短跑 2 轮，成功后从初始权重另跑正式训练 20 轮。本机参数在 `local.yaml` 的 `face_train:` 中覆盖。第一阶段同样不再自动编号：用 `--stage face --name <实验名>` 或在 `local.yaml` 的 `face_train.name` 指定固定实验名，留空或写 `auto` 会报错。用 `python -m scripts.train --stage face --name <实验名>` 预检，追加 `--start` 才启动。省略 `--stage`（或指定 `--stage goggles`）仍只训练眼周分类器。

### 启动训练

训练默认读取 DS-REF-01 新布局的整图分类数据 `dataset/goggles`（1,000 张硬链接原图，train/val/test 700/150/150，附 `manifest.csv` 与 `groups.json`）、保留集 `dataset/goggles/test`，以及 [goggles_yolo.yaml](configs/goggles_yolo.yaml) 中的人脸定位权重和初始分类权重。训练用的眼部裁片在 `--start` 后由原图重建到 `.cache/dataset_work/temporary/course1000_eye_crops/<实验名>/`，不会写回 `dataset/`。`dataset/` 是只读 DS-REF-01 资产：`dataset/originals/` 保存原图与来源/许可，`dataset/goggles/` 是整图分类标签视图，`dataset/faces/` 保存真实人脸框图，`dataset/challenge/` 保存挑战资产，`dataset/metadata/` 记录版本、统计、校验、排除、派生关系与冻结快照；活动 dataset 根仅含 `README.md` 与 `originals/`、`goggles/`、`faces/`、`challenge/`、`metadata/`。视频模块已按 Round 10 决定彻底下线，`dataset/videos/` 已退役移出活动目录，视频素材/代码/标注/许可归档至 `.archive/video/round10/`，不再作为活动入口；冻结快照中的历史视频引用只读保留。布局见 [DS-REF-01 计划](docs/plans/dataset_physical_restructure.md)，来源与许可见[数据来源](docs/data_sources/README.md)。旧数据树、旧裁片缓存和旧转换命令已退役，历史复现按历史提交与归档记录处理，不作为现役入口。已有三份推理权重仍不足以复现训练。

```powershell
python -m scripts.train
```

预检会核对新布局数据版本指纹、清单、权重和输出目录，打印训练计划；不训练、不创建结果或裁片目录。确认后再运行：

```powershell
python -m scripts.train --start
```

默认先短跑 2 轮，再从同一份初始权重开始正式训练 20 轮。训练对象为眼周裁片分类器，人脸定位器保持固定。训练结束时终端会显示随机种子、耗时、裁片数量、末轮和最高验证准确率、损失以及最佳权重路径。

- 不再自动编号：必须在 `configs/local.yaml` 的 `train.name` 填写固定实验名，或用 `--name` 指定，例如 `course1000_e01_cls_20261220`；留空或写 `auto` 会在预检时报错。预检不训练，只打印计划，不创建结果或裁片目录，也不会扫描已有目录递增编号。
- 两个阶段默认共用 `local.yaml` 顶层的 `seed`。`seed: random` 每次调用训练命令独立生成一个种子，同一次调用的 `smoke` 和 `formal` 使用同一个值。先预览、再用 `--start` 是两次调用。要锁定或复现实验，可用 `--seed 42` 覆盖配置，并保持数据和其他参数一致。
- 要为当次训练指定名称，可加 `--name trial_01`，它优先于顶层 `experiment` 和 `train.name`。已有同名目录受保护，不会被覆盖。

以 `trial_01` 为例，训练后的关键文件如下：

```text
results/trial_01/
├── run.json                 实际配置、随机种子、输入校验值和运行状态
├── smoke/                   短跑结果
└── formal/
    ├── results.csv          每轮训练与验证指标
    ├── verified.json        训练完成后的权重检查记录
    └── weights/best.pt      可用于整图验证的分类权重
```

### 第一阶段人脸检测验证

在 `configs/local.yaml` 的 `face_val.weights` 指定正式训练的 `best.pt`，或者在命令上加 `--weights`。验证同样不再自动编号：需要用 `--name` 或在 `configs/local.yaml` 的 `face_val.name` 指定固定验证名，留空或写 `auto` 会报错。

```powershell
python -m scripts.val --stage face
python -m scripts.val --stage face --start
```

不加 `--start` 只检查路径和审核记录，不创建结果目录；加了才对已审核的 `val` 原图跑人脸检测。输出的 P、R、mAP50、mAP50–95 和图表保存在 `results/face_validation/<实验名>/`。不会训练、跑独立测试集或替换推理权重。配置优先级：命令行 > `face_val` > 对应的 `face_train` 字段 > 默认值。详见[第一阶段工作流](docs/face_stage_training.md)。

### 双阶段验证

```powershell
python -m scripts.val
```

验证使用 DS-REF-01 新布局 `dataset/goggles` 的 `val` 分区（默认 course1000，150 张），复用网页的推理权重与判定链路。终端同时显示 JSON 和中文摘要。想把 JSON 单独保存并在终端保留摘要，可以运行 `python -m scripts.val > val.json`。

| 指标 | 如何理解 |
| --- | --- |
| 人脸定位 | 有头框标注的目标样本中，预测人脸框与标注匹配的比例 |
| 定位后判定 | 在定位正确的样本中，经过佩戴分类和反向排除后判对的比例 |
| 端到端准确率 | 全部验证图片中整条流程判断正确的比例，分母包含被拒收的输入 |

现役 `dataset/goggles` 清单没有人工头框标注，终端会显示“人脸定位：无人工头框标注，不统计”；定位后判定按流程返回人脸框的样本统计，端到端以整图类别真值计算。

训练总结的 Top-1 只衡量裁片分类。整图验证还涉及输入限制、定位、拒判和普通眼镜反向排除。开发集结果与独立测试结果应分开报告。

用 `--resize-oversize` 可在内存中缩小超大 JPEG，原文件保持不变。用 `--no-resize-oversize` 可按网页上传限制验证。比较两个模型时，请保持输入方式一致。

### 用刚训练的模型识别图片

训练完成后，网页和预测不会自动切换权重。将下例中的 `trial_01` 换成终端摘要里的实际名称：

```powershell
python -m scripts.val --weights results/trial_01/formal/weights/best.pt
python -m scripts.predict --weights results/trial_01/formal/weights/best.pt --image input/
```

要让网页也使用这份模型，在个人 YAML 顶层加入 `experiment: trial_01`，再重启 `python -m scripts.serve`。这会同时指定预测、验证和训练的默认实验名（`--name` 仍可覆盖本次训练名称）。再次训练前请移除该行或改用新的固定实验名，避免与已有实验目录冲突。选定的实验缺少权重时会报错。

## 常见问题

**为什么在项目根目录运行 `python -m scripts.val`？**

PowerShell 先找到当前环境的 `python`。`-m` 告诉 Python 按模块名查找并执行代码。`scripts.val` 对应 [scripts/val.py](scripts/val.py)，其中的 `main()` 负责读取配置、执行验证和打印结果。用这种方式启动时，项目根目录在模块搜索路径中，代码可以导入 `scripts.local_config` 和 `src.common`。直接运行 `python scripts/val.py` 时，搜索起点变成 `scripts/`，可能出现 `No module named 'scripts'`。

**命令找不到依赖怎么办？**

运行 `python -c "import sys; print(sys.executable)"` 检查解释器，再用 `python -m pip --version` 确认安装位置。虚拟环境只需在每个新终端激活一次。

**为什么网页能启动，但第一张图片需要等待？**

启动时先检查权重文件，首次处理图片时才加载需要的模型。若网页没有打开，请查看终端打印的本机地址。若提示缺少权重或校验失败，核对[快速开始](#快速开始)中的三份文件。

## 代码分区

网页、预测和验证都使用 [create_inference_pipeline()](src/inference/goggles_yolo.py)。YOLOv8n-face 定位人脸，YOLO11n-cls 判断眼周裁片。普通眼镜反向排除只会将有充分证据的结果改判为未佩戴，不会将结果提升为佩戴。

| 位置 | 职责 |
| --- | --- |
| [scripts/](scripts/) | 终端入口、配置合并和训练辅助代码 |
| [src/inference/](src/inference/) | 图片解码、人脸定位、补检、分类和反向排除 |
| [src/data/](src/data/) | 数据检查、标签抽样和审核记录 |
| [web/](web/README.md) | 浏览器上传、结果展示和实验图表 |
| [server/](server/README.md) 与 [src/backend/](src/backend/) | Node HTTP 服务与常驻 Python 推理进程 |
| `dataset/`、`weights/`、`results/` | 本机数据、权重和实验产物，不随源码分发 |

[部署与接口](deploy/README.md) · [生产发布记录](docs/releases/production-2026-12-16.md) · [双阶段实验报告](docs/reports/goggles_two_stage_benchmarks.md) · [版本记录](CHANGELOG.md)

## 许可证与数据使用

项目原创代码和配套文档采用 [MIT 许可证](LICENSE)。分发时须保留版权声明和许可文本。第三方依赖、预训练权重、模型权重、训练图片和标注遵循各自的许可。处理照片前请确认已获授权。详见[数据来源与许可说明](docs/data_sources/README.md)和[贡献指南](CONTRIBUTING.md)。
