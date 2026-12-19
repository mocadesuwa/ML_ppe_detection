# 双阶段 YOLO 命令与数据目录

在仓库根目录使用项目 Python 环境运行。训练参数集中在 [goggles_yolo.yaml](goggles_yolo.yaml)，其中的路径相对于仓库根目录。

## 单一演示配置（演示选择：course1000-e06-seed123-demo）

网页、单图/批量预测与开发集验证共用 `src/inference/goggles_yolo.py` 的 `create_inference_pipeline()` 和同一套常驻单管线（单 worker 只加载一套固定模型，不提供模型选择/切换 UI，不启用多模型或 S2/ensemble）。当前活动应用仅支持本机静态单人图片与前后端；视频模块已按 Round 10 决定彻底下线并归档至 `.archive/video/round10/`，不再作为活动入口，下列命令与流程均为图片口径。当前演示默认佩戴分类器为 course1000 训练的最佳单模型 E06 seed123（`course1000-e06-seed123-demo`，训练集 `course1000_v1_20261219`，**仅演示选择、非生产门槛达标**；正式生产记录仍为 `docs/releases/production-2026-12-16.md` 的 `course300-20261216`）。活跃配置只使用 `weights/` 下三条标准权重：

| 角色 | 标准路径 | 文档别名（旧名，仅历史兼容） | SHA-256 | 字节 |
| --- | --- | --- | --- | ---: |
| 人脸定位 | `weights/face.onnx` | `weights/yolov8n-face.onnx` | `fd27189bfe5750a017648445700473459a6d02e7c3b0a3bfd8a54af77dd3b046` | 12139175 |
| 演示佩戴分类（E06 seed123） | `weights/goggles.pt` | 无（旧 course300 别名不再映射） | `d863fb2574ab3ebdc289196de4d6259e243afe058b1c02d7ac53b653ef593bff` | 3189378 |
| 反向排除 | `weights/reverse.pt` | `weights/goggles-reverse-type.pt` | `18df0912d5d5037dec57cbb7f0d3f299c2b4741dc6f268f36928be3064e52626` | 3202337 |

- `weights/manifest.json` 为单一演示 schema v1 清单：`release`（`course1000-e06-seed123-demo`，状态 `demo_selection_not_production`）+ 三条 `weights`（`role: "demo"`）+ `offline_evidence`（2026-12-09 回滚、上一默认/正式生产 course300 离线回滚、face/reverse 同字节别名、历史候选与 E06 来源/指标/历史 test 披露）+ `compatibility`；不含顶层 `candidates`、`initialization`、`rollback` 活跃字段。
- `weights/` 仅保留三条标准权重、`manifest.json`、`README.md`（可留 `.gitkeep`）。上一默认/正式生产 course300 分类权重（`goggles-yolo11n-cls-course300.pt`，SHA-256 `23f84b58eb3cd3c6a9891d3d1984ccce5386f0c2bef9301c09a919a4581bdac3`，3,189,378 字节）、2026-12-09 回滚分类权重（`goggles-yolo11n-cls-reverse-v1.pt`，`2488feb3…645`，3,199,713 字节）、face/reverse 旧名别名副本与无引用基础权重已离线归档到 `.archive/weights/offline/`（`CHECKSUMS.json`）。默认入口不自动加载回滚或候选权重；旧 classifier 别名不再映射到新 E06，避免静默替换/回退；历史候选与 S2 证据仅保留在 `results/`。
- 旧 face/reverse 别名（`weights/yolov8n-face.onnx`、`weights/goggles-reverse-type.pt`）仍由 `create_inference_pipeline()` / `classify_weight_path()` 解析到标准名并校验 SHA；旧 `weights/goggles-yolo11n-cls-course300.pt` 不再作为别名映射，复现历史 E00 等配置需显式从 `.archive/weights/offline/` 恢复该文件或传显式路径。冻结 `configs/experiments/**` 保持原样。
- 默认入口固定校验 E06 SHA，缺失/漂移 fail-closed，不静默回退 course300。校验命令 `.venv\Scripts\python.exe -B -X utf8 -m scripts.verify_r5_assets --root .`；回滚/恢复步骤见 `weights/README.md` 与 `docs/releases/demo-2026-12-19-course1000-e06-seed123.md`，需停止服务/worker、显式操作并核对 SHA；正式生产记录不改写。
- 推理加载线程默认 OpenCV `8`（环境变量 `GOGGLES_CV_THREADS` 覆盖）、PyTorch `2`（`GOGGLES_TORCH_THREADS` 覆盖），覆盖值为整数并按 `1..64` clamp；当前图片推理阈值与门控说明见 [weights/README.md](../weights/README.md) 及 [Round 13 交付报告](../docs/reports/round13-image-inference-delivery.md)（wearing 0.60 / not_wearing 0.50、反向强佩戴保护 0.75、眼遮挡门控仅明确佩戴放行），输出字段与默认 CPU 不变。完整权重/归档说明见 [weights/README.md](../weights/README.md)。

预检、训练和验证均需固定实验名：第二阶段用 `--name <实验名>` 或 `train.name`，第一阶段用 `--stage face --name <实验名>` 或 `face_train.name`/`face_val.name`；留空或写 `auto` 会在预检时报错（自动编号已禁用）。

训练第一阶段人脸框时，默认使用 DS-REF-01 现役 `dataset/faces/data.yaml`（255 图/255 标签，真实人脸框 `0: face`，train 210 / val 45，无 test）与来源目录 `dataset/originals`；用 `python -m scripts.train --stage face` 预检，追加 `--start` 才启动。预检/训练前按 `dataset/metadata/` 复核图像、标签、相对路径 `data.yaml`、逐图审核 approved 证据和文件哈希（fail-closed），只读不改写冻结数据，也不要求 `dataset/faces/review.csv` 或 `images/test`。详见[第一阶段训练说明](../docs/face_stage_training.md)。本机参数只需填在 `local.yaml` 的 `face_train:` 中，未填写则使用内置默认值，但 `face_train.name` 必须显式指定固定实验名（或用 `--name`），留空或写 `auto` 会报错。本机 `model.face` 只负责选用已导出的兼容 ONNX，不会启动检测训练。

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
- 不再自动编号：默认 `train.name: null`，必须用 `--name trial_02` 或在 `configs/local.yaml` 的 `train.name` 指定固定实验名；留空或写 `auto` 会在预检时报错。预检只打印计划和实验名，不创建 `results/` 或 `.cache/dataset_work/temporary/course1000_eye_crops/` 目录，也不会扫描已有目录递增编号。正式启动时实际名称写入 `run.json`；已有同名结果或裁片目录会报错保护，不会被覆盖。第一阶段训练和验证同理：分别用 `--stage face --name` 或 `face_train.name`、`face_val.name` 指定固定名称，留空或 `auto` 都会报错。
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
| 训练预检（不带 `--start`） | `dataset/goggles/`：`manifest.csv`、`groups.json` 与各划分分类图；`dataset/originals/`（`images/`、`sources.csv`、`licenses.json`）；`dataset/faces/data.yaml` 与 `dataset/metadata/versions.json`、`checksums.json` 等现役清单；人脸定位权重 `weights/face.onnx`；初始分类权重 `results/ppe-yolo-two-stage-20261208/yolo11n-cls.pt`。第一阶段另核对 `dataset/faces` 与 metadata 审核/哈希绑定。 |
| 正式训练（带 `--start`） | 同上，另需可用的 CUDA PyTorch；第一阶段 `--start` 前同样只读校验冻结数据。 |
| 开发验证 | DS-REF-01 `dataset/goggles`（`val` 分区）、`dataset/faces`（`val` 45 张）和三份[推理权重](../README.md#快速开始)；指定 `--weights` 时只替换主分类权重。 |
| 单图或批量预测 | 三份[推理权重](../README.md#快速开始)和待识别原图，不需要训练数据。 |

当前活动数据为 DS-REF-01 正式目录：分类数据 `dataset/goggles/`、统一原图库 `dataset/originals/`（`sources.csv`、`licenses.json`）、真实人脸框数据 `dataset/faces/`（255 图/255 标签，train 210 / val 45，无 test 空壳，`data.yaml` 为相对路径 `path: .`）以及 `dataset/metadata/`（版本、校验和、审核与冻结快照）。旧 `dataset/processed/`、`dataset/interim/`、`dataset/raw/` 与 `dataset/path_map.v1.json` 已退役，不作为活动入口，也不得重建。

`python -m scripts.convert_course300` 现仅用于显式历史复现：默认不读取也不创建 `dataset/processed/`，无参数会拒绝运行；必须显式给出旧 `--source` 路径，输出仅写入 `.cache/dataset_work/temporary/` 等允许缓存，脚本拒绝写入正式 `dataset/`。历史转换保留旧 `course300_20261216_yolo` 的 train 210 / val 45 / test 45 划分与分组；能按 SHA-256 匹配到 v5 审阅头框的图片沿用头框，其余旧图没有人工头框，在 manifest 中记为 `box_xyxy: null`，仅用整图类别生成标签标记。旧验证中这类样本不统计“人脸定位”，判定和端到端按流程是否返回人脸框计算。`val/test` 保留为独立划分，`test` 清单同时作为训练泄漏检查的 holdout；现役训练/验证不再依赖该历史转换或旧树。

第一条命令只检查前置条件，不训练、不生成裁片。验证示例使用刚训练出的主分类权重；要验证发布版，省略 `--weights`。

```powershell
python -m scripts.train --name goggles_run
python -m scripts.train --name goggles_run --start
python -m scripts.val --weights results/goggles_run/formal/weights/best.pt --device cpu
python -m scripts.predict photo.jpg --device cpu
```

- **训练**先在 `dataset/metadata/versions.json`、`checksums.json` 等核对现役数据身份与哈希。加 `--start` 才会生成眼部裁片，并在 CUDA 上按配置依次短跑和训练。使用新实验名称，裁片写入 `.cache/dataset_work/temporary/course1000_eye_crops/<名称>/`，权重、指标和运行记录写入 `results/<名称>/`。旧 `dataset/processed` 树及旧 `course300_20261216_yolo`/`holdout` 仅可用于显式历史复现配置，不再作为默认，也不得重建旧树。
- **验证**在 DS-REF-01 活动数据 `dataset/goggles` 的 `val` 分区上使用与网页相同的推理链路（包括反向排除），输出定位、定位后判定、端到端计数及 `localization_denominator`。新布局没有经人工核验的参考头框，也不把预标/预测框当参考框：定位统计只计入有手工头框的有效行，缺头框与未知标签行在 JSON 中单列为未计入（`uncounted_missing_manual_head`、`uncounted_unknown_label`），当前新布局有效定位分母为 0；定位后判定与端到端按流程是否返回人脸框计算。原图超出上传限制会单列为拒收。可另加 --resize-oversize，仅在内存等比缩小超大 JPEG，结果与原图验收分开看。也可省略 `--weights` 查看当前发布版权重在同一分区上的表现；旧 course300 验证仅在显式历史配置下复现，不把 `val` 当作封存 `test`。
- 验证结束时，中文摘要写入标准错误流，原有 JSON 保留在标准输出。运行 `python -m scripts.val > val.json` 可将 JSON 单独保存，终端仍显示摘要。端到端准确率的分母包括输入被拒收的图片。
- **预测**接受一张原图或一个图片文件夹，默认调用与网页相同的三份权重和推理代码。实验权重可通过 `--weights` 显式指定。

当前 DS-REF-01 正式目录为：`dataset/originals/`（1,201 个原图/固定替代项规范文件及 `sources.csv`、`licenses.json`）、`dataset/goggles/`（1,000 张分类数据及 `manifest.csv`、`groups.json`）、`dataset/faces/`（255 图/255 标签的真实人脸框数据，`data.yaml` 相对路径 `path: .`，无 test 空壳）、`dataset/challenge/` 与 `dataset/metadata/`（版本、校验和、来源与冻结快照）；活动 dataset 根仅含 `README.md` 与 `originals/`、`goggles/`、`faces/`、`challenge/`、`metadata/`。`dataset/videos/` 已随 Round 10 视频模块退役移出活动目录，视频素材/代码/标注/许可归档至 `.archive/video/round10/`，不再作为活动入口；冻结快照中的历史视频引用只读保留。活动加载只读上述路径和 metadata 证据，不使用 `dataset/raw`、`dataset/processed`、`dataset/interim` 或 `dataset/path_map.v1.json`；旧路径、映射、归档与回滚副本仅用于显式历史复现，不得在正式 `dataset/` 重建。请按只读冻结数据使用这些路径；仓库仅发布代码和汇总报告。[实验版本与结果](../docs/reports/goggles_two_stage_benchmarks.md)

正式训练辅助代码在 `scripts/goggles_training.py`。不含发布版反向排除的历史实验应在独立工作树使用历史提交 `4a8e5c2` 的代码复现，不要改用发布入口重算旧结果。
