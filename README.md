<p align="center">
  <img src="assets/goggles.png" width="80" height="80" alt="护目镜项目图标">
</p>

# 实验室护目镜佩戴识别

单人静态图片的护目镜佩戴识别演示。YOLOv8n-face 先定位人脸，YOLO11n-cls 再判断眼周裁片；普通眼镜反向排除并入第二阶段的最终判定。网页可查看结果并下载 JSON，图片在运行服务的机器内存中处理。[部署说明](deploy/README.md)

**[快速开始](#快速开始)** · [启动识别](#启动识别) · [识别范围](#识别范围) · [模型是怎样训练的](#模型是怎样训练的) · [代码分区](#代码分区) · [常见问题](#常见问题)

## 快速开始

**安装前先向项目维护者取得三份当前推理权重。** 源码 ZIP 不含模型，[GitHub Releases](https://github.com/mocadesuwa/ML_ppe_detection/releases) 的旧 `v2_control` 不能替代当前双阶段权重。缺少匹配权重时识别服务不会启动。文件名和 SHA-256 见第 3 步。

以下步骤适用于 **64 位 Windows**。首次安装需要联网下载程序和依赖，并准备三份推理权重。完成一次后，下次可直接跳到“启动识别”。只做网页识别不需要安装 [历史实验额外依赖](requirements-experiments.txt)。

### 1. 下载并解压项目

[点击下载项目 ZIP](https://github.com/mocadesuwa/ML_ppe_detection/archive/refs/heads/main.zip)。下载完成后，在“下载”文件夹里右键点击 ZIP，选择 **全部提取 → 提取**。打开解压出来的文件夹，再往里打开一层，直到能同时看到 `README.md`（或 `README`）、`src` 和 `web`。

在**这个文件夹**里，点击文件资源管理器顶部显示文件夹路径的地址栏，输入 `powershell`，按回车。接下来的命令都粘贴到弹出的窗口中执行。

### 2. 检查 Node.js 和 Python

在 PowerShell 中分别检查两个运行环境。新安装推荐从 [Node.js 官方发布页](https://nodejs.org/en/about/previous-releases) 选用 24 LTS；服务代码的兼容下限仍是 20。找不到 `node` 时，安装后重新打开 PowerShell。

```powershell
node --version
py -3.12 --version
```

看到 `Python 3.12.x` 就直接进入第 3 步，末尾的数字可以不同。如果提示找不到 `py` 或没有对应版本，在下面的官方下载页找到 **Files → Windows installer (64-bit)**，下载并运行，保留 Python Launcher 安装选项，点 **Install Now**。安装完成后关闭 PowerShell，按第 1 步在项目文件夹重新打开，再检查一次版本。[Python 3.12 Windows 安装程序下载页](https://www.python.org/downloads/release/python-31210/)

### 3. 安装依赖，准备推理权重

先逐行运行下面三条命令。每行都等窗口重新出现 `PS ...>` 提示符，再执行下一行。下载依赖可能需要几分钟。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install ultralytics==8.4.174
```

把取得的三份权重放进项目的 `weights/`。若主分类权重来自生产包，请将本机文件名改为 `goggles-yolo11n-cls-reverse-v1.pt`，不要覆盖旧对照。

| 本机文件名 | 用途 | SHA-256 |
| --- | --- | --- |
| yolov8n-face.onnx | 定位人脸 | fd27189bfe5750a017648445700473459a6d02e7c3b0a3bfd8a54af77dd3b046 |
| goggles-yolo11n-cls-reverse-v1.pt | 判断护目镜佩戴 | 2488feb304b0188dd86dff4216cb8c91b796bd2aff7353e8328df4fcb9843645 |
| goggles-reverse-type.pt | 普通眼镜反向排除 | 18df0912d5d5037dec57cbb7f0d3f299c2b4741dc6f268f36928be3064e52626 |

## 启动识别

在项目文件夹的 PowerShell 中执行下面的命令。服务运行期间请保持窗口打开。

```powershell
node server/dist/src/main.js --device cpu --port 8765 --open-browser
```

浏览器打开后，右上方会显示 **本机服务已连接**。

1. 点 **选择图片**，选一张眼部清晰的单人原图。服务会自动定位人脸并裁剪。
2. 看一眼预览，确认选对了人，再点 **开始识别**。第一次需要加载模型，请等结果出现。
3. 页面会显示 **已佩戴护目镜**、**未佩戴护目镜** 或 **无法判断**。要保存，点 **下载本次判断 JSON**；只想看结果，读到这里就完成了。

用完后切回 PowerShell，按 **Ctrl+C** 停止服务。下次使用时，在同一文件夹重新运行这一条启动命令即可。

项目已附带编译好的网页和 Node 服务，直接运行无需安装 npm 依赖。TypeScript 负责网页交互和浏览器接口，Python 负责数据处理、训练、评估和推理。[前端开发说明](web/README.md) · [服务开发说明](server/README.md)

## 识别范围

防护镜正确覆盖双眼属于“佩戴”。普通眼镜、太阳镜或推到额头上的护目镜均属于“未佩戴”。未定位到唯一人脸时返回无法判断。找到可靠人脸后，分类低分时通常拒判；两种裁剪都给出足够强的普通眼镜证据时，可将“佩戴”或低分拒判改为“未佩戴”，不会反推为“佩戴”。[双阶段实验对照](docs/reports/goggles_two_stage_benchmarks.md)

分类分数表示模型对两类的相对倾向。早期双阶段版本的 10 张整图盲测判对 6/10（60%），佩戴样本判对 0/3（0%）；这不是当前发布版的准确率。课程演示之外，实验室安全检查仍需人工确认。[历史评估记录](docs/reports/goggles_two_stage_benchmarks.md)

## 模型是怎样训练的

下面是主分类器的训练流程，不包含辅助的普通眼镜反向排除权重。网页资料列出训练曲线和整图实验结果。[训练、验证和预测](configs/README.md) · [版本对照](docs/reports/goggles_two_stage_benchmarks.md)

1. 从训练和验证原图中，选出能与人工头框匹配的单张人脸，向额头扩展裁剪并填充到 224 × 224 像素。
2. 从预训练的 YOLO11n-cls 开始，先短跑 2 轮检查参数更新和权重重载，再正式训练 20 轮。YOLOv8n-face 定位器使用固定权重。
3. 重载正式训练的最佳分类权重，与同一定位器组合，在整图上检查分类结果和拒判情况。网页使用的三份权重及校验值见[快速开始](#快速开始)。

## 常见问题

| 看到的情况 | 可以怎么做 |
| --- | --- |
| 启动时提示找不到路径或模块 | 确认所在文件夹能看到 `src` 和 `README.md`。若第 3 步的安装命令报错，从报错的那一行重新执行。 |
| 启动时提示缺少 YOLO 权重 | 按第 3 步核对三份文件的路径和 SHA-256。 |
| 浏览器没有自动打开 | 保持启动服务的 PowerShell 窗口运行，在浏览器地址栏输入 `http://127.0.0.1:8765`。若刚关闭过窗口，请先重新启动服务。 |
| 图片选了却无法识别 | 试用一张静态 JPG 或 PNG。也支持 BMP 和 WebP；单张最多 8 MiB，宽高各至少 16 像素，总像素最多 1600 万。 |

## 代码分区

| 目录 | 职责 |
| --- | --- |
| `web/` | 浏览器端的上传、结果展示和实验图表。`src/` 为 TypeScript 源码，`npm run build` 生成 `dist/` 中的脚本；HTML、CSS 直接编辑。 |
| `server/` | Node.js + TypeScript 网页服务、Python stdio worker 客户端和测试；构建产物可直接运行。 |
| `src/backend/` | 常驻 Python 推理进程接收 Node 转发的图片，调用双阶段 YOLO 并返回结果。 |
| `src/inference/` | 图片解码、双阶段推理、旋转补检与普通眼镜反向排除。 |
| `dataset/raw/` | 按文件内容去重的原图。 |
| `dataset/interim/eye_crops/` | 可重新生成的眼周裁片。 |
| `dataset/processed/` | 审核后的标签、冻结划分及引用原图的训练目录。 |
| `configs/`、`scripts/` | 训练、验证和预测入口分别为 `scripts.train`、`scripts.val`、`scripts.predict`。 |
| `weights/`、`results/` | 正式推理权重与各次实验产物。 |
| `docs/reports/`、`deploy/` | 实验报告与服务部署说明。 |
| `src/data/` | 原始数据导入、头像裁剪、复核、划分及冻结数据集导出。 |

网页、单图预测和整图验证共用 `src/inference/goggles_yolo.py` 的 `create_inference_pipeline()`，三份权重齐备才能运行。反向排除只会否决“佩戴”或在证据充分时将低分拒判改为“未佩戴”，不会将任何结果升级为“佩戴”。服务不需要训练数据或历史实验脚本。

`scripts/ppe_two_stage_yolo.py` 只用于复现旧对照，不含反向排除。`docs/history/` 保留历史资料；数据、权重、运行产物和逐图评审文件 `docs/goggles_eval_review.json` 都留在本地，不纳入 Git。

## 项目文档

- [Ubuntu 服务器私有预览](deploy/README.md#ubuntu-server-2404-云端试部署) — 在自己的电脑通过 SSH 隧道使用云端 CPU 识别。
- [生产版本与权重清单](docs/releases/production-2026-12-09.md) — 本机默认推理和线上发布包的区别。
- [网页服务部署与接口](deploy/README.md) — 构建产物、启动停止、回环访问、反向代理的 Host/Origin 与外部入口提示。
- [Node 服务实现](server/README.md) — Node 服务、Python worker 协议、构建与测试。
- [双阶段训练入口与数据格式](configs/README.md) · [数据来源与划分](docs/data_sources/README.md) — 训练入口、数据发布方和样本数量。
- [版本记录](CHANGELOG.md) — 各版本的主要变化；[历史实验](docs/history/README.md)仅供回顾。

## 许可证与数据使用

本项目的原创代码和配套文档采用 MIT 许可证，允许使用、修改和再发布。分发时须保留版权声明和许可文本。软件按现状提供，担保和责任限制见[许可证全文](LICENSE)。

训练图片、标注及逐图清单由使用者按数据发布方的许可自行获取和使用。请在上传或处理照片前确认已取得所需授权。第三方依赖、预训练权重和 Release 中的模型权重均不在本项目的 MIT 授权范围内。[数据来源与许可说明](docs/data_sources/README.md) · [贡献指南](CONTRIBUTING.md)
