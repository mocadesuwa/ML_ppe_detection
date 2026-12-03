# 实验室护目镜佩戴识别

上传一张**单人头部照片**，查看模型对“佩戴护目镜”或“未佩戴护目镜”的判断，并可下载结果。网页在自己的电脑上运行，图片在内存中处理。使用发布好的模型即可体验，无需训练或下载数据集。

## 第一次使用（Windows）

**1. 准备项目和环境。** 安装 64 位 Python 3.12，下载并解压本仓库的源码，在含有本 README 的目录打开 PowerShell。以下命令创建独立环境，安装 CPU 推理依赖，适用于没有独显的电脑。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install Pillow
```

**2. 下载模型。** 在同一个 PowerShell 窗口运行以下命令。解压后，`results/classification/goggles_v2_control/` 应同时包含 `best.pt` 和 `experiment.json`。已有这两个文件的用户可以直接启动。[模型发布页及附件](https://github.com/mocadesuwa/ML_ppe_detection/releases/tag/goggles-v2-control-model)

```powershell
$modelZip = Join-Path $env:TEMP 'goggles_v2_control-model.zip'
Invoke-WebRequest -UseBasicParsing 'https://github.com/mocadesuwa/ML_ppe_detection/releases/download/goggles-v2-control-model/goggles_v2_control-model.zip' -OutFile $modelZip
Expand-Archive -LiteralPath $modelZip -DestinationPath results/classification
```

**3. 打开识别页面。** 每次使用时，在项目目录运行下面这条命令。保持窗口打开，结束时按 Ctrl+C。如果浏览器没有自动弹出，可以访问 `http://127.0.0.1:8765`。

```powershell
.\.venv\Scripts\python.exe -m src.serve_demo --weights results/classification/goggles_v2_control/best.pt --device cpu --open-browser
```

已配置兼容 NVIDIA 环境的用户可将 `--device cpu` 改为 `--device 0`。已在本机配置好图形启动器的用户也可双击“护目镜识别”快捷方式。[图形启动器与接口说明](docs/local_demo.md)

## 识别一张照片

1. **准备头像。** 从照片中裁出一个人的完整头部，让双眼及镜框清晰可见。支持静态 JPG、PNG、BMP、WebP，每张最多 8 MiB，宽高各至少 16 像素，总像素最多 1600 万。
2. **上传并识别。** 将图片拖入上传区，或点击选择图片。确认预览正确后，使用默认模型，点击“开始识别”。首次识别需要加载模型。
3. **查看和保存。** 核对结果对应的文件名，再查看佩戴状态和两类分数。需要留存时下载 JSON；要判断另一个人，换一张头像即可。训练曲线和实验对照可以在页面下方按需展开。

## 怎样理解结果

防护镜正确覆盖双眼属于“佩戴”；普通眼镜、太阳镜、把护目镜推到额头或头顶均属于“未佩戴”。如果眼部模糊、遮挡或画面中有多人，请先换图或重新裁剪。模型只有两个输出类别，即使照片看不清，也可能给出较高的分数。

分数表示模型对两类的相对倾向。当前默认模型在 24 张保留头像中判断正确 19 张，6 张实际佩戴的头像中识别出 3 张。此课程模型适合演示，实际实验室的安全检查仍需人工确认。[实验结果与样本限制](docs/goggles_improvement_report.md)

## 常见问题

- **提示找不到模型或训练记录。** 检查解压目录是否多套了一层，并确认权重和同包的 JSON 相邻。
- **提示 CUDA 不可用。** 使用上面的 CPU 启动命令。Windows 快捷方式与 CMD 启动器默认请求 GPU。
- **网页提示连接失败。** 确认启动窗口仍在运行，使用窗口打印的本机地址，然后重新连接。

需要复现实验时，可从[训练流程](docs/classification_training_workflow.md)和[数据来源](docs/data_sources/README.md)开始。版本调整见[更新记录](CHANGELOG.md)。
