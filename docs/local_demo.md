# 本机启动器、接口与资源占用

安装、下载模型、上传头像和查看判断请看 [README](../README.md)。

## Windows 快捷方式

已按 README 放好基线模型并配置 NVIDIA GPU 环境后，在项目根目录执行一次以下命令。移动项目后重新执行。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/create_frontend_shortcut.ps1
```

双击生成的“护目镜识别”即可打开本机页面。启动器可停止或重启服务，日志位于 `.cache/frontend-launcher.log`。如需自定义图标，在快捷方式属性中选择“更改图标”，选用[护目镜 ICO](../assets/goggles.ico)。CPU 用户使用 README 中的命令。

## 本机接口

服务默认监听 `127.0.0.1:8765`，接受本机同源请求。以下示例需先启动服务。

```powershell
curl.exe http://127.0.0.1:8765/api/models
curl.exe -H "X-Model-Id: baseline" --data-binary "@head.jpg" http://127.0.0.1:8765/api/predict
```

将 `head.jpg` 换成头像路径。返回 JSON 包含 `label`、两类分数、图片尺寸、设备和耗时。可用模型由第一个接口列出。持有实验检查点时，可在启动命令追加 `--candidate <实验模型目录>/best.pt`。

## 2 核 2 GB 是否够用

在 i7-12700H 的 Windows 机器上把服务限制为两个逻辑处理器，串行提交合成 JPEG。首次 224×224 请求含模型加载耗时 21.5 秒，随后 20 次 HTTP 往返中位数 19.75 毫秒，服务主进程工作集约 607 MiB、私有提交约 1146 MiB。再处理一张 4000×4000 图片，累计工作集峰值约 790 MiB、私有提交峰值约 1329 MiB。

以上结果支持在精简系统上试跑单用户、小头像推理。测试未硬限整机内存，未覆盖云主机或并发上传。

### Ubuntu Server 24.04 云端试部署

以 x86-64、2 vCPU、2 GB 内存、无 GPU 为目标，建议先用 CPU 单进程运行默认模型，保留系统内存给图片解码和 HTTPS 入口。Python 3.12 有与项目版本匹配的 Linux CPU 安装包。[PyTorch 2.11.0](https://download.pytorch.org/whl/cpu/torch/) · [torchvision 0.26.0](https://download.pytorch.org/whl/cpu/torchvision/)

公开演示需要适配两处。服务只监听回环地址，且校验 Host 和 Origin，因此应通过 HTTPS 反向代理接入，并按实际域名校验同源请求。现有推理锁位于图片解码之后，多张大图同时到达时仍能同时占用内存；2 GB 实例建议在解码前一次只接纳一个识别请求。网页也应说明照片会发到服务器处理。

上线前在目标机完成一次冷启动、连续小图识别、单张上限图和两个同时上传的请求，确认返回结果或明确的繁忙提示，检查整机可用内存、是否触发 OOM 及服务能否继续响应。上述容量数字来自 Windows；目标云实例尚未实测。
