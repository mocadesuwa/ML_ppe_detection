# 网页服务部署、接口与资源占用

识别页面没有桌面客户端：Node.js 服务提供 HTTP、静态文件与进程管理，常驻 Python 子进程负责模型推理。Python 环境、依赖和模型安装仍按 [README](../README.md) 完成，本页说明构建产物、启动停止、本机接口、回环访问、反向代理与资源占用。本机演示固定单一模型 `course1000-e06-seed123-demo`（course1000 训练 E06 seed123，训练集 `course1000_v1_20261219`，仅演示选择、非生产门槛达标；CPU、单 worker、单常驻管线；正式生产记录仍为 course300-20261216）。Round 10 起视频模块已按用户决定彻底下线并归档至 `.archive/video/round10/`，活动服务仅支持本机静态单人图片与前后端，不再提供视频上传/分析入口；`/api/video`、`/api/video/*` 路由不可用（返回 404），`/video-logic.js` 不再提供，`/api/models` 不再暴露视频能力字段。启动检查、三情景与故障处理见 [演示操作指南](../docs/round7-demo-guide.md)，演示切换记录见 [demo-2026-12-19-course1000-e06-seed123.md](../docs/releases/demo-2026-12-19-course1000-e06-seed123.md)。

## 服务目录与请求路径

| 目录 | 运行职责 |
| --- | --- |
| `web/src/`、`web/dist/` | 浏览器上传、结果展示和静态资源 |
| `server/src/` | HTTP、上传限制、并发控制和 Python 子进程管理 |
| `src/backend/` | 接收请求帧、校验模型 ID、调用推理并回传结果 |
| `src/inference/` | `image_io.py` 解码，`goggles_yolo.py` 定位及分类，`yolo_labels.py` 解析类别 |
| `weights/` | 三份现役标准权重 `face.onnx`、`goggles.pt`、`reverse.pt` 与 `manifest.json`、`README.md`，说明见 [weights/README.md](../weights/README.md) |

一次请求经过浏览器、Node HTTP 服务和常驻 Python worker。解码、YOLO 定位和分类都在同一 worker 内完成。目录组织参考了 [InvokeAI 的应用、前端与后端分工](https://github.com/invoke-ai/InvokeAI/tree/main/invokeai) 和 [Ultralytics 的预测、训练及验证入口](https://github.com/ultralytics/ultralytics/tree/main/ultralytics/models/yolo/classify)。

## 前置条件

- 新装推荐 Node.js 24 LTS（本机以 v24.16.0、npm 11.13.0 验证）；代码兼容下限仍是 20。
- 项目 Python 环境含 PyTorch、Ultralytics、OpenCV 和 Pillow。
- 将三份已核对的标准名权重 `weights/face.onnx`、`weights/goggles.pt`、`weights/reverse.pt` 放入项目 `weights/`，SHA-256 与版本以 [weights/manifest.json](../weights/manifest.json) 和 [weights/README.md](../weights/README.md) 为准。演示目录只保留这三份标准名权重与清单/说明；旧文件名别名、回滚分类权重与未用基础权重已离线归档保留（仅供历史复现），不参与运行加载，服务端只按标准名加载。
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

服务先启动 Python 推理进程并等待握手，成功后才监听端口，随后输出：

```text
推理进程就绪：yolo_two_stage（device cpu）
Local goggles demo: http://127.0.0.1:8765
```

浏览器打开该地址即可上传单人原图。停止时在运行窗口按 Ctrl+C（Windows 与 Linux 均可），Linux 下也可向 Node 进程发送 SIGTERM；服务会拒绝待处理请求、停止监听、结束自己启动的 Python 进程并释放端口。

常用参数：

- `--device cpu` 使用 CPU；Round 7 固定演示中直接运行 Node 时省略 `--device` 也默认 CPU（建议仍显式写出 `--device cpu` 与冻结配置一致；显式 `--device 0` 仅作兼容覆盖，不属本轮演示配置）。
- `--server-preview` 默认使用 CPU。每进程单 worker 串行推理：最多同时准入 100 个图片请求（含上传中、排队中与推理中），已准入请求声明的图片字节合计不超过 128 MiB；队列满（「识别队列已满，请稍后重新识别。」）、字节背压满（「当前排队图片过多，请稍后重新识别。」）在上传前即返回 HTTP 503；上传完成后排队等待超过 60 秒返回「排队已超过 60 秒，请稍后重新识别。」。网页显示前方任务数并提供繁忙/排队超时提示，取消排队后保留图片。
- `--port 0` 自动分配端口，实际地址见就绪行；`--open-browser` 就绪后打开浏览器。
- `--python <path>` 指定 Python 解释器。已有部署命令可继续传入 `--yolo --no-candidate`。
- 完整列表：`node server/dist/src/main.js --help`。

反向代理需转发 `GET /api/queue` 和 `X-Queue-Id` 请求头，并在用户断开时关闭上游请求。读取超时需覆盖上传 15 秒、排队最长 60 秒和推理。若代理对 `POST /api/predict` 按 IP 限流，共用同一出口的用户可能在入队前收到 HTTP 429。

首次请求需要加载模型，可能等待数秒到十几秒；之后同一进程复用单一常驻管线。服务不写入上传图片，也不保存识别结果；上传图片只在服务内存中处理，不创建视频临时目录。视频模块已按 Round 10 决定退役归档，服务不接收视频请求。

双阶段 YOLO 使用单人整图。YOLOv8n-face 在 CPU 上定位；常规定位没找到脸时可做旋转等补检。确认唯一可靠的人脸后，裁剪眼周交给使用 `--device` 的 YOLO11n-cls。最高分低于 0.70 时，主分类器初判为无法判断。对初判佩戴或低分拒判，普通眼镜反向排除可在两个裁剪均给出足够证据时改判未佩戴；不会将结果升为佩戴。辅助排除运行在 CPU，分类分数未经概率校准。历史结果仅供实验对照，不代表发布版准确率。

## 本机接口

服务默认监听 `127.0.0.1:8765`，只接受回环地址上的同源请求。以下示例需先启动服务。

```powershell
curl.exe http://127.0.0.1:8765/api/models
curl.exe --data-binary "@photo.jpg" http://127.0.0.1:8765/api/predict
```

将 `photo.jpg` 换成单人原图。接口默认使用 `yolo_two_stage`，也接受显式指定该 ID。请求其他模型返回 HTTP 422。

`GET /api/models` 的 `models` 在固定演示配置下只有 `id` 为 `yolo_two_stage` 的一项（即 `models[0]`）。该项除既有 `id`、`name`、`run_name`、`note` 外，还返回来自 `weights/manifest.json` 与实际加载状态的 `version`、`training_dataset`、`device`、`status`（字符串，不含本机路径）：当前演示默认版本为 `course1000-e06-seed123-demo`、训练集为 `course1000_v1_20261219`（仅演示选择、非生产门槛达标；正式生产记录仍为 course300-20261216/course300_20261216），未登记自定义权重为 `unregistered`；运行设备为 `cpu` 或 `cuda:N`；状态为 `standby`（待加载）、`loaded`（已加载）或 `error`（加载失败）。服务通过 worker 的 `metadata` op 取最新元数据并刷新缓存；模型说明页 `/model.html` 展示模型版本、训练集、运行设备、状态四项（`/model.js` 加载后请求 `/api/models` 一次，失败可经重试按钮重试），缺失字段不导致页面崩溃也不展示本机路径。页面不提供模型选择界面。

`GET /api/models` 顶层仅返回 `models`、`max_upload_bytes`（8 MiB）与 `server_preview`，不包含视频能力字段。`/api/video` 与 `/api/video/*` 路由不可用（返回 404），不接收上传、不创建临时目录、不占用图片队列。活动网页为纯图片双页：首页 `/` 用于选择或拖入静态照片（JPG/PNG/BMP/WebP）→本地预览→点击“开始识别”→展示结果或可恢复错误（非图片文件在选择/拖入时即被拒绝，不上传也不发起推理），首页不含模型说明或历史归档；模型说明页 `/model.html` 展示运行信息、模型与数据口径及折叠历史归档，两页互相导航并高亮当前页。

页面使用十一个静态路径：`/`（`index.html`）、`/model.html`、`/favicon.svg`、`/theme.js`、`/model-status.js`、`/wenkai-ui.woff2`、`/app.js`、`/model.js`、`/style.css`、`/training.js`、`/training-summary.json`，均由 `web/dist` 提供；已随视频模块退役的 `/video-logic.js` 不在静态资源表中，访问返回 404。页面图标是 `web/dist/favicon.svg`，不另设 `favicon.ico`；浏览器请求图标时使用 HTML 中登记的这个路径。

## 反向代理与外部入口

服务只监听 `127.0.0.1`，并逐请求校验 Host 与 Origin：Host 必须是 `127.0.0.1:<端口>` 或 `localhost:<端口>`，Origin 必须缺省或正好是 `http://<Host>`。这样其他网页不能借用户的浏览器访问本机服务。需要局域网或公网入口时，由反向代理把这两个头改写成服务期望的值；不要为方便访问而放宽服务端校验。本轮 Round 7 仅做本机回环演示，不执行远程部署；下方反向代理、SSH 隧道与云端记录为既有运维参考，不构成本轮部署授权。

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
        proxy_request_buffering on;
    }
}
```

- `Host` 必须改写成服务实际监听的地址；照搬外部域名会被服务以 403 拒绝。
- `Origin` 改成 `http://` 加改写后的 Host；不发送正文的 GET 请求没有这个头，也不受影响。
- `client_max_body_size` 与服务 8 MiB 上限一致，过大不会放宽接口限制。
- 保持 `proxy_request_buffering on`（默认）。上游识别接口要求已知的 `Content-Length`；如果收到带 `Transfer-Encoding` 的请求，会返回 400。
- 对外入口应加认证或来源限制，不要把识别接口直接公开。上传图片只在服务内存中处理，不落盘。
- 以上 nginx 配置是部署写法，本轮未在真实 nginx 或云主机运行；本机用等价转发验证了同一套 Host/Origin 约定。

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

上述数字来自旧的 Python HTTP 服务。阶段 2 对照显示 Node 服务的整棵进程树比它多一个 Node 进程和 Windows `conhost`：CPU 峰值 RSS 多约 82 MiB、私有提交多约 31 MiB；GPU 峰值 RSS 多约 98 MiB、私有提交多约 57 MiB。部署到 2 GB 主机时应按 Node 服务预留内存，并计入排队图片的内存开销，完整图片正文最多占 88 MiB，另有接收缓冲和推理开销。

以上结果支持单用户、小头像推理；未硬限整机内存，未覆盖多用户并发上传（上述旧数值仅保留为历史参考）。Round 7 单机 100 会话/100 并发提交实测与稳妥演示方式见 [Round 7 演示操作指南](../docs/round7-demo-guide.md)。

### Ubuntu Server 24.04 云端试部署

以 x86-64、2 vCPU、2 GB 内存、无 GPU 为目标，用 CPU 单进程运行默认模型。Python 3.12 有与项目版本匹配的 Linux CPU 安装包。[PyTorch 2.11.0](https://download.pytorch.org/whl/cpu/torch/) · [torchvision 0.26.0](https://download.pytorch.org/whl/cpu/torchvision/)

在 [Node.js 官方发布页](https://nodejs.org/en/about/previous-releases) 选择 **v24 LTS 的 Linux x64 版本**并安装，确认运行账户执行 `node --version` 会显示 `v24.x.x`。若使用下方 systemd 示例，按系统服务实际可用的 Node 路径调整 `ExecStart`。

```bash
sudo apt update
sudo apt install -y git python3-venv curl unzip
node --version
git clone https://github.com/mocadesuwa/ML_ppe_detection.git
cd ML_ppe_detection
python3 -m venv .venv
.venv/bin/python -m pip install --no-cache-dir torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install --no-cache-dir ultralytics==8.4.174
# 按 README 将三份标准名权重复制到 weights/ 并核对摘要（期望值见 weights/manifest.json 与 weights/README.md；演示目录仅保留标准名权重与清单说明，旧别名/回滚权重离线归档不参与加载）
sha256sum weights/face.onnx weights/goggles.pt weights/reverse.pt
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

- 服务固定加载单一模型与单套常驻管线（三份标准权重），不自动重启；Python worker 意外退出时 Node 服务停止并释放端口，需要重新启动。
- 预览模式的单请求占用、普通模式的并发关联与进程清理由 Node 测试和阶段 2 实测覆盖；Round 7 的 100 会话/100 并发提交实测、单管线容量与稳妥演示方式见 [Round 7 演示操作指南](../docs/round7-demo-guide.md)，本页旧资源数值仅保留为历史参考。
- 反向代理的 Host/Origin 约定在本机验证过，云端常驻服务通过回环入口验证。公网 nginx 入口尚未实测。
- 不提供应用打包、Windows 桌面启动器或安装程序；浏览器直接访问服务地址即可。
