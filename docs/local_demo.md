# 网页服务部署、接口与资源占用

识别页面没有桌面客户端：Node.js 服务提供 HTTP、静态文件与进程管理，常驻 Python 子进程负责模型推理。Python 环境、依赖和模型安装仍按 [README](../README.md) 完成，本页说明构建产物、启动停止、本机接口、回环访问、反向代理与资源占用。

## 前置条件

- Node.js 20 或更高版本（本机以 v24.16.0、npm 11.13.0 验证）。
- 项目 `.venv` 中的 Python 及 `torch`、`torchvision`、`Pillow`。
- `results/classification/goggles_v2_control/best.pt` 与同目录 `experiment.json`；存在 `results/classification/goggles_v4_tail4/best.pt` 时会自动加载为候选模型。
- `web/dist` 与 `server/dist/src` 是随源码提交的构建产物，直接运行不需要 npm 安装。只有修改 `web/src` 或 `server/src` 时才需要构建，命令见 [web/README](../web/README.md) 与 [server/README](../server/README.md)。

## 启动与停止

在项目根目录运行。Windows PowerShell：

```powershell
node server\dist\src\main.js --device cpu --port 8765
```

Linux：

```bash
node server/dist/src/main.js --device cpu --port 8765
```

原先调用 `python -m src.serve_demo` 或 `python -m src.backend.serve_demo` 的脚本，请改用上述 Node 入口。原有的 `--weights`、`--port` 和 `--server-preview` 参数可继续传入。

服务先启动 Python 推理进程并等待握手，成功后才监听端口，随后输出：

```text
推理进程就绪：baseline, candidate（device cpu）
Local goggles demo: http://127.0.0.1:8765
```

浏览器打开该地址即可上传头像。停止时在运行窗口按 Ctrl+C（Windows 与 Linux 均可），Linux 下也可向 Node 进程发送 SIGTERM；服务会拒绝待处理请求、停止监听、结束自己启动的 Python 进程并释放端口。

常用参数：

- `--device cpu` 使用 CPU（无 GPU 的服务器）；本机 GPU 可省略并使用默认 GPU 0。
- `--server-preview` 使用 CPU，且同一时间只处理一张上传，其余请求得到 503 繁忙提示。
- `--port 0` 自动分配端口，实际地址见就绪行；`--open-browser` 就绪后打开浏览器。
- `--python <path>` 指定项目外解释器；`--weights`、`--candidate`、`--no-candidate` 覆盖模型。
- `--yolo` 将双阶段 YOLO 设为网页默认模型。启动前将已验证的 YOLOv8n-face 和 YOLO11n-cls 权重分别放到 `weights/yolov8n-face.onnx` 和 `weights/goggles-yolo11n-cls.pt`，并在同一 Python 环境安装 OpenCV 和 Ultralytics。头像基线仍可在模型菜单中切换。
- 完整列表：`node server/dist/src/main.js --help`。

首次请求需要加载模型，可能等待数秒到十几秒；之后同一进程复用模型。服务不写入上传图片，也不保存识别结果。

双阶段 YOLO 使用单人整图。YOLOv8n-face 使用 CPU 查找人脸，找到唯一人脸才裁剪额头和眼周，交给 YOLO11n-cls。第二阶段沿用 `--device`，最高类别分数低于 0.70 时返回无法判断。选项中的分数未经概率校准。该模式适用于实验演示，历史 7 张开发集佩戴图中判对 4 张。

## 本机接口

服务默认监听 `127.0.0.1:8765`，只接受回环地址上的同源请求。以下示例需先启动服务。

```powershell
curl.exe http://127.0.0.1:8765/api/models
curl.exe -H "X-Model-Id: baseline" --data-binary "@head.jpg" http://127.0.0.1:8765/api/predict
```

将 `head.jpg` 换成头像路径。需要双阶段识别时，使用 `X-Model-Id: yolo_two_stage` 并传入单人原图。省略请求头会调用兼容的头像基线。可用模型由第一个接口列出。

页面使用六个静态路径：`/`、`/favicon.svg`、`/app.js`、`/style.css`、`/training.js`、`/training-summary.json`。页面图标是 `web/dist/favicon.svg`，不另设 `favicon.ico`；浏览器请求图标时使用 HTML 中登记的这个路径。

## 反向代理与外部入口

服务只监听 `127.0.0.1`，并逐请求校验 Host 与 Origin：Host 必须是 `127.0.0.1:<端口>` 或 `localhost:<端口>`，Origin 必须缺省或正好是 `http://<Host>`。这样其他网页不能借用户的浏览器访问本机服务。需要局域网或公网入口时，由反向代理把这两个头改写成服务期望的值；不要为方便访问而放宽服务端校验。

nginx 示例（把域名和 Origin 白名单同时替换为实际站点；先校验外部请求，再转发到回环端口）：

```nginx
server {
    listen 443 ssl;
    server_name demo.example.com;
    ssl_certificate     /etc/letsencrypt/live/demo.example.com/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/demo.example.com/privkey.pem;

    if ($host != demo.example.com) { return 403; }
    if ($http_origin !~ "^$|^https://demo\.example\.com$") { return 403; }
    client_max_body_size 8m;

    location / {
        proxy_pass http://127.0.0.1:8765;
        proxy_set_header Host 127.0.0.1:8765;
        proxy_set_header Origin http://127.0.0.1:8765;
        proxy_http_version 1.1;
        proxy_set_header Connection "";
        proxy_request_buffering off;
    }
}
```

- `Host` 必须改写成服务实际监听的地址；照搬外部域名会被服务以 403 拒绝。
- `Origin` 改成 `http://` 加改写后的 Host；不发送正文的 GET 请求没有这个头，也不受影响。
- `client_max_body_size` 与服务 8 MiB 上限一致，过大不会放宽接口限制。
- 保持 `proxy_request_buffering on`（默认）。关闭后 nginx 以分块传输转发，服务返回 400。
- 对外入口应加认证或来源限制，不要把识别接口直接公开。上传图片只在服务内存中处理，不落盘。
- 以上 nginx 配置是部署写法，本轮未在真实 nginx 或云主机运行；本机用等价转发验证了同一套 Host/Origin 约定，结果见 [语言分层方案](language_architecture_plan.md#阶段-3-验收记录)。

### 外部页面提示

页面依据 `location.hostname` 区分入口。经 `127.0.0.1` 或 `localhost` 打开时显示“本机服务已连接”和“图片仅在本机处理”；经其他主机名或 IP 打开时显示“服务器已连接”，处理提示改为“通过外部页面访问，图片会上传到这台服务器，在内存中处理”。加 `--server-preview` 时无论入口都显示服务器文案。

SSH 隧道在浏览器侧仍使用 `127.0.0.1`，所以隧道访问时页面显示本机文案，即使服务运行在远端；加 `--server-preview` 时会显示服务器文案。远程部署的入口说明以本页和页面实际文案为准。

### 回环访问与 SSH 隧道

不开放公网时，可只监听服务器回环地址，在自己电脑建立隧道。首次启动服务后保持该终端打开，在本地另开终端，替换用户名和服务器公网 IP：

```text
ssh -N -L 127.0.0.1:8765:127.0.0.1:8765 用户名@服务器公网IP
```

在本机打开 `http://127.0.0.1:8765`。隧道方式不需要改 Host/Origin，也不占用安全组的额外端口。结束演示时分别在隧道窗口和运行服务的终端按 Ctrl+C。

## 资源占用：2 核 2 GB 是否够用

在 i7-12700H 的 Windows 机器上把原 Python 服务限制为两个逻辑处理器，串行提交合成 JPEG。首次 224×224 请求含模型加载耗时 21.5 秒，随后 20 次 HTTP 往返中位数 19.75 毫秒，服务主进程工作集约 607 MiB、私有提交约 1146 MiB。再处理一张 4000×4000 图片，累计工作集峰值约 790 MiB、私有提交峰值约 1329 MiB。

上述数字来自旧的 Python HTTP 服务。阶段 2 对照显示 Node 服务的整棵进程树比它多一个 Node 进程和 Windows `conhost`：CPU 峰值 RSS 多约 82 MiB、私有提交多约 31 MiB；GPU 峰值 RSS 多约 98 MiB、私有提交多约 57 MiB。部署到 2 GB 主机时应按 Node 服务预留内存，并优先使用 `--server-preview` 的单请求模式。

以上结果支持单用户、小头像推理；未硬限整机内存，未覆盖多用户并发上传。

### Ubuntu Server 24.04 云端试部署

以 x86-64、2 vCPU、2 GB 内存、无 GPU 为目标，用 CPU 单进程运行默认模型。Python 3.12 有与项目版本匹配的 Linux CPU 安装包。[PyTorch 2.11.0](https://download.pytorch.org/whl/cpu/torch/) · [torchvision 0.26.0](https://download.pytorch.org/whl/cpu/torchvision/)

Ubuntu 24.04 自带 Node.js 18，低于服务要求的 20。先安装 Node.js 20（NodeSource 脚本），再按下面步骤在自己的账户下启动预览。

```bash
sudo apt update
sudo apt install -y git python3-venv curl unzip
curl -fsSL https://deb.nodesource.com/setup_20.x | sudo -E bash -
sudo apt install -y nodejs
git clone https://github.com/mocadesuwa/ML_ppe_detection.git
cd ML_ppe_detection
python3 -m venv .venv
.venv/bin/python -m pip install --no-cache-dir torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install --no-cache-dir Pillow
curl -fL --retry 2 -o goggles-model.zip https://github.com/mocadesuwa/ML_ppe_detection/releases/download/goggles-v2-control-model/goggles_v2_control-model.zip
echo '6dc8b0376e0bed242c1ed9a2d208f53b66c5c0b4cb46b98a5dedfc4c6caa3265  goggles-model.zip' | sha256sum -c - && unzip -n goggles-model.zip -d results/classification
node server/dist/src/main.js --server-preview --device cpu --port 8765
```

其余步骤与本页前面的隧道或反向代理说明相同：默认只监听回环地址，不直接暴露公网。

如需常驻运行，可用 systemd 管理。下面是写法示例（本轮未在云主机执行）；示例假定项目位于 `/opt/goggles`，按实际部署目录修改 `WorkingDirectory`。

```ini
[Unit]
Description=Goggles recognition demo
After=network.target

[Service]
User=<运行账户>
WorkingDirectory=/opt/goggles
ExecStart=/usr/bin/node server/dist/src/main.js --server-preview --device cpu --port 8765
Restart=on-failure
Environment=PYTHONIOENCODING=utf-8

[Install]
WantedBy=multi-user.target
```

**阿里云实机验证（2026-12-04）**。Ubuntu 24.04.5、2 vCPU、系统可见内存 1740 MiB、无 swap，单进程运行发布模型。通过 SSH 隧道测量 HTTP 往返时间，首张 224×224 合成图耗时 5.28 秒，随后 10 次中位数约 76 毫秒，一张 4000×4000 合成图耗时 610 毫秒。另一次上传占用处理名额时，新请求收到 HTTP 503；首个上传结束后重试成功。这组数据来自当时的 Python HTTP 入口。

systemd 记录的服务内存峰值约 674 MiB（同一 Python 入口），核查时整机可用内存约 651 MiB，服务重启次数和 OOM 次数均为 0。真实 Chrome 通过隧道提交测试图并下载了对应的 CPU 判断 JSON。这些结果覆盖单用户私有演示；使用合成图和项目图标只验证运行与资源占用。

**ECS 常驻服务切换（2026-12-07）**。先在独立回环端口核对新版六个网页资源、模型清单、CPU 推理、坏图、繁忙与恢复，再将原 `goggles-preview.service` 切换到 Node 24.16.0 和常驻 Python 推理进程。在原端口 `127.0.0.1:8765` 重复上述检查，同一图片的两类分数与切换前一致。继续使用单模型 CPU 私有预览和原 SSH 隧道入口。

实际部署复用旧目录中的 CPU 虚拟环境、权重和实验记录。新发布目录的 `.cache` 指向 systemd 的可写 `RuntimeDirectory`。服务启动命令由 `/etc/systemd/system/goggles-preview.service.d/60-node.conf` 覆盖。需要回退时，将该文件移出 drop-in 目录，执行 `sudo systemctl daemon-reload` 和 `sudo systemctl restart goggles-preview.service`，然后在原端口上传一张图片复核。原安装目录和原 unit 均保留。

## 限制

- 服务一次只加载一套模型组合，不自动重启；Python worker 意外退出时 Node 服务停止并释放端口，需要重新启动。
- 预览模式的单请求占用、普通模式的并发关联与进程清理由 Node 测试和阶段 2 实测覆盖；本轮未重新测量并发吞吐或准确率。
- 反向代理的 Host/Origin 约定在本机验证过，云端常驻服务通过回环入口验证。公网 nginx 入口尚未实测。
- 不提供应用打包、Windows 桌面启动器或安装程序；浏览器直接访问服务地址即可。
