# 本机识别服务（Node.js + TypeScript）

Node 提供 HTTP、静态文件和进程管理，常驻 Python 子进程复用双阶段 YOLO 管线、Pillow、OpenCV 和 Ultralytics 完成模型推理。网页不再提供 Windows 桌面启动器或应用启动 CMD；部署方式、反向代理与资源占用见 [网页服务部署](../deploy/README.md)。

## 环境与构建

需要 Node.js 20 以上（本机以 Node v24.16.0、npm 11.13.0 验证）和项目原有的 `.venv` 模型环境。Node 开发依赖只有锁定版本的 TypeScript 与 `@types/node`，装在 `server/node_modules`（不入 Git）。

```bash
cd server
npm ci          # 按 package-lock.json 安装
npm run check   # 只做类型检查
npm run build   # 生成 dist/src 与 dist/test
npm test        # 编译后运行 Node 测试
```

`dist/src/*.js` 是可直接运行的产物，随源码提交；`dist/test/` 由测试临时生成并忽略。修改服务逻辑时编辑 `src/`，不要直接改产物。

## 启动

在 `server/` 下运行：

```bash
npm start -- --device cpu --open-browser
```

默认参数：

- 使用项目 `weights/` 下的 `yolov8n-face.onnx`、`goggles-yolo11n-cls-reverse-v1.pt` 和 `goggles-reverse-type.pt`。
- 普通模式默认 GPU 0，加 `--server-preview` 时默认 CPU。
- 默认端口 `8765`；`--port 0` 自动分配。服务只监听 `127.0.0.1`。
- `--device`、`--python` 可覆盖默认值。
- 就绪后只在成功握手并监听后输出：
  `Local goggles demo: http://127.0.0.1:<端口>`
- Windows 使用 `.venv/Scripts/python.exe`，Linux 使用 `.venv/bin/python`；`--open-browser` 分别调用 `cmd` 与 `xdg-open`。

示例：

```bash
npm start -- --device 0
npm start -- --server-preview --port 0
npm start -- --python .venv/Scripts/python.exe
```

Python 环境缺失或模型路径不存在时，服务在启动阶段报错退出，不会自行下载或改写模型。

## 行为约定

- 静态资源仍只映射原有六个路径：`/`、`/favicon.svg`、`/app.js`、`/style.css`、`/training.js`、`/training-summary.json`；文件来自 `web/dist`。
- `GET /api/models` 返回模型清单、8 MiB 上限和 `server_preview`。
- `POST /api/predict` 接受原始图片字节，`X-Model-Id` 缺省为 `yolo_two_stage`，其他模型 ID 返回 422；上传只在内存中传输，不写入训练数据或临时图片。
- Host 必须是 `127.0.0.1:<端口>` 或 `localhost:<端口>`；跨源 Origin、未知路径、超限/空正文、分块传输、损坏图片和未知模型沿用原状态码与中文错误。
- 每个服务进程同时接收最多 11 个请求（含上传中），按图片接收完成顺序逐张推理，最多 10 张等待。队列已满或等待超过 30 秒返回 HTTP 503。等待期间断开连接即移出队列。
- 网页为每次上传生成随机的 `X-Queue-Id` 请求头。用同一请求头访问 `GET /api/queue` 获取 `ahead`，正数为前方任务数，0 表示推理中，未入队或已结束时为 null。重复的在队编号返回 409。原 POST 可省略编号，结果只通过原连接返回。
- 上传在 Node 服务收到请求后限时 15 秒。上传中断会释放名额，已经交给 Python 的推理则保留名额直到处理结束。

## Worker 协议与生命周期

Node 以固定参数启动 `python -X utf8 -u -m src.backend.inference_worker`，使用 stdin/stdout 二进制帧：

1. 4 字节大端 header 长度；
2. UTF-8 JSON header `{op, id, model, meta_len, image_len}`；
3. `meta_len` 字节元数据和 `image_len` 字节原始图片。

响应同样是长度前缀帧：`ready` 携带模型元数据，`result` 携带请求 ID 与预测正文，`error` 携带请求 ID、状态码和消息。worker 只向 stderr 写日志，Node 转发到服务日志。启动握手成功且 HTTP 监听完成后才打印就绪行。

关闭时先拒绝待处理请求并停止接收连接，再关闭管道、按进程树终止自己启动的 Python（Windows 使用 `taskkill /T`，因为项目 `.venv` 的 `python.exe` 会再启动实际解释器），最后释放端口。worker 意外退出会使待处理请求失败并停止 Node 服务，需要用户重新启动；本阶段不自动重启。

## 测试与本地证据

```bash
cd server && npm test
cd .. && .venv/Scripts/python.exe -m unittest tests.test_inference_worker -v
.venv/Scripts/python.exe tests/run_regression.py
```

Node 测试覆盖六个静态路径与响应头、Host/Origin、上传限制与错误、模型选择、排队顺序、结果归属、满队拒绝和取消、上传和推理期间的连接中断、服务关闭、worker 请求关联和错误。Python 测试覆盖帧边界、损坏帧、截断正文、错误状态与连续请求。

旧 Python HTTP 服务的迁移对照结果见[阶段 2 验收记录](../docs/language_architecture_plan.md)，常驻服务的实机验证与回退步骤见[部署说明](../deploy/README.md)。

## 未包含

- 不提供 Windows 桌面启动器、快捷方式或应用启动 CMD（已按用户决定移除）。
- 不打包 EXE、便携 Python/CUDA 环境，不部署、不推送。
- 不训练、不重评准确率、不修改模型或封存测试集。
