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

### 阶段 2：Node 服务（并行验证）

阶段 2 的 Node.js + TypeScript 服务复用同一页面、模型核心和接口约定，模型推理仍由常驻 Python 子进程完成。旧的 `src.backend.serve_demo`、图形启动器和 `start_demo.cmd` 保持不变，**默认入口尚未切换**。

```powershell
cd server
npm ci
npm run build
npm start -- --device cpu --open-browser
```

默认使用 `results/classification/goggles_v2_control/best.pt`，存在 `goggles_v4_tail4` 时自动加载为候选；普通模式默认 GPU 0，`--server-preview` 默认 CPU 且一次只处理一张上传。端口同样默认 `8765`，请先停止旧服务再启动，或使用 `--port` 指定其他端口。`--port 0` 会自动分配并在就绪行显示实际端口。

Node 会在 Python worker 握手成功且 HTTP 监听完成后才输出 `Local goggles demo: ...`。进程关闭时会拒绝待处理请求并按进程树结束自己启动的 Python；worker 意外退出时 Node 服务停止并释放端口，需要重新启动。不会自动重启或改写模型。构建、帧协议、测试和限制见 [server/README.md](../server/README.md)。

## 2 核 2 GB 是否够用

在 i7-12700H 的 Windows 机器上把服务限制为两个逻辑处理器，串行提交合成 JPEG。首次 224×224 请求含模型加载耗时 21.5 秒，随后 20 次 HTTP 往返中位数 19.75 毫秒，服务主进程工作集约 607 MiB、私有提交约 1146 MiB。再处理一张 4000×4000 图片，累计工作集峰值约 790 MiB、私有提交峰值约 1329 MiB。

以上结果支持在精简系统上试跑单用户、小头像推理。测试未硬限整机内存，未覆盖云主机或并发上传。

### Ubuntu Server 24.04 云端试部署

以 x86-64、2 vCPU、2 GB 内存、无 GPU 为目标，建议先用 CPU 单进程运行默认模型，保留系统内存给图片解码和 HTTPS 入口。Python 3.12 有与项目版本匹配的 Linux CPU 安装包。[PyTorch 2.11.0](https://download.pytorch.org/whl/cpu/torch/) · [torchvision 0.26.0](https://download.pytorch.org/whl/cpu/torchvision/)

在 Ubuntu 上通过 SSH 登录，按下面步骤在自己的账户下启动预览。每次只处理一个上传请求，其他识别请求会收到繁忙提示。模型仅监听服务器的回环地址。

```bash
sudo apt update
sudo apt install -y git python3-venv curl unzip
git clone https://github.com/mocadesuwa/ML_ppe_detection.git
cd ML_ppe_detection
python3 -m venv .venv
.venv/bin/python -m pip install --no-cache-dir torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install --no-cache-dir Pillow
curl -fL --retry 2 -o goggles-model.zip https://github.com/mocadesuwa/ML_ppe_detection/releases/download/goggles-v2-control-model/goggles_v2_control-model.zip
echo '6dc8b0376e0bed242c1ed9a2d208f53b66c5c0b4cb46b98a5dedfc4c6caa3265  goggles-model.zip' | sha256sum -c - && unzip -n goggles-model.zip -d results/classification
.venv/bin/python -m src.serve_demo --server-preview --weights results/classification/goggles_v2_control/best.pt
```

首次启动完成后保持这个终端打开。在自己电脑另开一个终端，替换下面的用户名和服务器公网 IP，建立隧道。

```text
ssh -N -L 127.0.0.1:8765:127.0.0.1:8765 用户名@服务器公网IP
```

在自己电脑打开 `http://127.0.0.1:8765`，确认页面显示“服务器已连接”，再选择头像。图片在点击识别后传到服务器内存。安全组只需允许自己的 SSH 连接。结束演示时分别在隧道窗口和运行服务的终端按 Ctrl+C。

**阿里云实机验证（2026-12-04）**。Ubuntu 24.04.5、2 vCPU、系统可见内存 1740 MiB、无 swap，单进程运行发布模型。通过 SSH 隧道测量 HTTP 往返时间，首张 224×224 合成图耗时 5.28 秒，随后 10 次中位数约 76 毫秒，一张 4000×4000 合成图耗时 610 毫秒。另一次上传占用处理名额时，新请求收到 HTTP 503；首个上传结束后重试成功。

systemd 记录的服务内存峰值约 674 MiB，核查时整机可用内存约 651 MiB，服务重启次数和 OOM 次数均为 0。真实 Chrome 通过隧道提交测试图并下载了对应的 CPU 判断 JSON。这些结果覆盖单用户私有演示；使用合成图和项目图标只验证运行与资源占用。
