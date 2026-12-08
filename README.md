<p align="center">
  <img src="assets/goggles.png" width="80" height="80" alt="护目镜项目图标">
</p>

# 实验室护目镜佩戴识别

双阶段 YOLO 网页支持单人原图，先定位人脸，再判断护目镜佩戴，可查看分数并下载 JSON。头像基线 `goggles_v2_control` 也可用。下文提供 Windows 头像基线的安装步骤，双阶段启动和反向代理配置见网页部署说明。图片在运行服务的机器内存中处理。[网页部署说明](docs/local_demo.md)

**[快速开始](#快速开始)** · [启动识别](#启动识别) · [模型是怎样训练的](#模型是怎样训练的) · [常见问题](#常见问题) · [模型发布页](https://github.com/mocadesuwa/ML_ppe_detection/releases/tag/goggles-v2-control-model)

## 快速开始

以下步骤适用于 **64 位 Windows**。首次安装需要联网下载程序、依赖和模型。完成一次后，下次可直接跳到“启动识别”。

### 1. 下载并解压项目

[点击下载项目 ZIP](https://github.com/mocadesuwa/ML_ppe_detection/archive/refs/heads/main.zip)。下载完成后，在“下载”文件夹里右键点击 ZIP，选择 **全部提取 → 提取**。打开解压出来的文件夹，再往里打开一层，直到能同时看到 `README.md`（或 `README`）、`src` 和 `web`。

在**这个文件夹**里，点击文件资源管理器顶部显示文件夹路径的地址栏，输入 `powershell`，按回车。接下来的命令都粘贴到弹出的窗口中执行。

### 2. 检查 Node.js 和 Python

在 PowerShell 中分别检查两个运行环境。Node.js 需要 20 或更高版本；若找不到 node 命令，请安装 Node.js 后重新打开 PowerShell。

```powershell
node --version
py -3.12 --version
```

看到 `Python 3.12.x` 就直接进入第 3 步，末尾的数字可以不同。如果提示找不到 `py` 或没有对应版本，在下面的官方下载页找到 **Files → Windows installer (64-bit)**，下载并运行，保留 Python Launcher 安装选项，点 **Install Now**。安装完成后关闭 PowerShell，按第 1 步在项目文件夹重新打开，再检查一次版本。[Python 3.12 Windows 安装程序下载页](https://www.python.org/downloads/release/python-31210/)

### 3. 安装识别工具，下载模型

先逐行运行下面三条命令。每行都等窗口重新出现 `PS ...>` 提示符，再执行下一行。下载依赖可能需要几分钟。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install Pillow
```

接着在**同一个窗口**逐行运行以下命令。这会把训练好的模型放到程序能找到的位置。最后一行显示 `True` 就可以启动了。

```powershell
$modelZip = Join-Path $env:TEMP 'goggles_v2_control-model.zip'
Invoke-WebRequest -UseBasicParsing 'https://github.com/mocadesuwa/ML_ppe_detection/releases/download/goggles-v2-control-model/goggles_v2_control-model.zip' -OutFile $modelZip
Expand-Archive -LiteralPath $modelZip -DestinationPath results/classification
(Test-Path results/classification/goggles_v2_control/best.pt) -and (Test-Path results/classification/goggles_v2_control/experiment.json)
```

## 启动识别

在项目文件夹的 PowerShell 中执行下面的命令。服务运行期间请保持窗口打开。

```powershell
node server/dist/src/main.js --device cpu --port 8765 --open-browser
```

浏览器打开后，右上方会显示 **本机服务已连接**。

1. 点 **选择图片**，选一张只包含一个人头部的清晰照片。合照或全身照请先裁出头部，保留完整眼部。
2. 看一眼预览，确认选对了人，再点 **开始识别**。第一次需要加载模型，请等结果出现。
3. 页面会显示 **已佩戴护目镜** 或 **未佩戴护目镜**。要保存，点 **下载本次判断 JSON**；只想看结果，读到这里就完成了。

用完后切回 PowerShell，按 **Ctrl+C** 停止服务。下次使用时，在同一文件夹重新运行这一条启动命令即可。

项目已附带编译好的网页和 Node 服务，直接运行无需安装 npm 依赖。TypeScript 负责网页交互和浏览器接口，Python 负责数据处理、训练、评估和推理。[前端开发说明](web/README.md) · [服务开发说明](server/README.md)

## 识别范围

防护镜正确覆盖双眼属于“佩戴”。普通眼镜、太阳镜或推到额头上的护目镜均属于“未佩戴”。双阶段 YOLO 在未定位到唯一人脸或分类分数低于 0.70 时返回无法判断。[双阶段实验对照](docs/goggles_two_stage_benchmarks.md)

头像基线在 24 张保留头像中判对 19 张，6 张佩戴头像中判对 3 张。分类分数表示模型对两类的相对倾向。课程演示之外，实验室安全检查仍需人工确认。[头像基线实验结果](docs/goggles_improvement_report.md)

可在本机用独立命令查看护目镜框与双眼的相对位置及拒判原因。[离线位置对照](docs/goggles_position_demo.md)

单人整图的 YOLO11n 离线实验同时输出头部位置和佩戴状态。[第一轮基线](docs/goggles_head_detection.md) · [第二轮复盘、运行命令与对照](docs/goggles_head_detection_v2.md)

## 模型是怎样训练的

双阶段 YOLO 复用 YOLOv8n-face 定位，第二阶段训练 YOLO11n-cls 判定佩戴。网页资料列出真实训练曲线和整图实验结果。[双阶段训练入口](scripts/ppe_two_stage_yolo.py) · [版本对照](docs/goggles_two_stage_benchmarks.md)

头像基线 `goggles_v2_control` 由 `train_classification.py` 中的 `start()` 函数训练，负责加载预训练模型、更新参数、逐轮验证和保存权重。[查看训练代码](src/training/train_classification.py) · [查看头像基线配置](configs/goggles_classification_v2_control.yaml)

1. **准备头像。** 将已复核的单人头像按来源分组划分，201 张用于训练，47 张用于验证，另留 24 张用于最后测试。读取头像时，预处理代码保留宽高比，将图片填充到 224 × 224 像素，再做归一化。[数据集导出代码](src/data/classification_data.py) · [图像预处理代码](src/model/preprocessing.py)
2. **学习佩戴状态。** 训练程序加载预训练的 MobileNetV3 Small，固定负责提取图像特征的部分，只更新区分“佩戴”和“未佩戴”的分类头。训练时按类别频次给损失加权，让数量较少的佩戴样本获得更高权重。[训练预检](src/training/preflight_classification.py) · [训练实现](src/training/train_classification.py)
3. **选出头像基线权重。** 每轮训练后，在验证集上分别计算两类的 F1 并取平均值（macro-F1）。本次第 3 轮取得最佳值 0.8494，对应权重保存为 `results/classification/goggles_v2_control/best.pt`。训练结束后，程序重新加载该文件核对预测结果，并将最佳轮次、指标和权重哈希写入同目录的 `experiment.json`。[实验对照与选模结果](docs/goggles_improvement_report.md)

## 常见问题

| 看到的情况 | 可以怎么做 |
| --- | --- |
| 启动时提示找不到路径或模块 | 确认所在文件夹能看到 `src` 和 `README.md`。若第 3 步的安装命令报错，从报错的那一行重新执行。 |
| 提示缺少模型或 `experiment.json` | 回到第 3 步，检查最后一行是否为 `True`。手动解压时，`best.pt` 和 `experiment.json` 应直接位于 `results/classification/goggles_v2_control/`。 |
| 浏览器没有自动打开 | 保持启动服务的 PowerShell 窗口运行，在浏览器地址栏输入 `http://127.0.0.1:8765`。若刚关闭过窗口，请先重新启动服务。 |
| 图片选了却无法识别 | 试用一张静态 JPG 或 PNG。也支持 BMP 和 WebP；单张最多 8 MiB，宽高各至少 16 像素，总像素最多 1600 万。 |

## 代码分区

| 目录 | 职责 |
| --- | --- |
| `web/` | 浏览器端的上传、结果展示和实验图表。`src/` 为 TypeScript 源码，`npm run build` 生成 `dist/` 中的脚本；HTML、CSS 直接编辑。 |
| `server/` | Node.js + TypeScript 网页服务、Python stdio worker 客户端和测试；构建产物可直接运行。 |
| `src/backend/` | 常驻 Python 推理进程接收 Node 转发的图片，调用所选模型并返回结果。 |
| `src/inference/` | 单图解码与预测、设备选择、已登记头像匹配，以及命令行批量预测。 |
| `src/model/` | 分类器初始化、检查点加载、图像预处理，以及网页和离线入口共用的单张头像推理。 |
| `src/training/` | 训练预检、训练计划、参数更新、验证与离线评估。 |
| `src/data/` | 原始数据导入、头像裁剪、复核、划分及冻结数据集导出。 |

页面通过 `POST /api/predict` 调用后端，后端把图片字节交给 `src/inference/image_classifier.py`。调整模型输入尺寸或归一化时，共用实现位于 `src/model/preprocessing.py`。离线训练从 `python -m src.training.train_classification` 进入，实际训练仍需显式传入 `--start`。

旧脚本中的顶层 Python 命令和导入需加上对应的子包名。例如，头像裁剪用 `src.data.prepare_head_crops`，分类预测用 `src.inference.predict_classification`，评估用 `src.training.evaluate_classification`，模型加载用 `src.model.classification_model`。命令参数沿用原格式。

## 项目文档

- [Ubuntu 服务器私有预览](docs/local_demo.md#ubuntu-server-2404-云端试部署) — 在自己的电脑通过 SSH 隧道使用云端 CPU 识别。
- [网页服务部署与接口](docs/local_demo.md) — 构建产物、启动停止、回环访问、反向代理的 Host/Origin 与外部入口提示。
- [Node 服务实现](server/README.md) — Node 服务、Python worker 协议、构建与测试。
- [训练配置](configs/README.md) · [数据来源与划分](docs/data_sources/README.md) — 训练参数、数据发布方和样本数量。
- [版本记录](CHANGELOG.md) — 各版本的主要变化。

## 许可证与数据使用

本项目的原创代码和配套文档采用 MIT 许可证，允许使用、修改和再发布。分发时须保留版权声明和许可文本。软件按现状提供，担保和责任限制见[许可证全文](LICENSE)。

训练图片、标注及逐图清单由使用者按数据发布方的许可自行获取和使用。请在上传或处理照片前确认已取得所需授权。第三方依赖、预训练权重和 Release 中的模型权重均不在本项目的 MIT 授权范围内。[数据来源与许可说明](docs/data_sources/README.md) · [贡献指南](CONTRIBUTING.md)
