# 本机识别服务（Node.js + TypeScript）

Node 提供 HTTP、静态文件和进程管理，常驻 Python 子进程复用双阶段 YOLO 管线、Pillow、OpenCV 和 Ultralytics 完成模型推理。网页不再提供 Windows 桌面启动器或应用启动 CMD；部署方式、反向代理与资源占用见 [网页服务部署](../deploy/README.md)。本机演示固定单一模型 `course1000-e06-seed123-demo`（course1000 训练 E06 seed123，训练集 `course1000_v1_20261219`，仅演示选择、非生产门槛达标；CPU、单 worker、单常驻管线，无模型选择；正式生产记录仍为 course300-20261216）。Round 10 起视频模块已按用户决定彻底下线并归档至 `.archive/video/round10/`，活动服务与网页仅支持本机静态单人图片与前后端。操作步骤见 [演示操作指南](../docs/round7-demo-guide.md)，演示切换记录见 [demo-2026-12-19-course1000-e06-seed123.md](../docs/releases/demo-2026-12-19-course1000-e06-seed123.md)。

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

- 按 `weights/manifest.json` 校验并加载项目 `weights/` 下的现役三份标准权重：`weights/face.onnx`、`weights/goggles.pt` 和 `weights/reverse.pt`（SHA-256 与版本见 [weights/README.md](../weights/README.md)）。演示目录只保留这三份标准名权重与清单/说明；旧文件名别名、回滚分类权重与未用基础权重已离线归档保留（仅供历史复现），不参与运行加载。服务端只按标准名加载。
- Round 7 固定演示配置默认设备为 `cpu`（普通模式与 `--server-preview` 均默认 CPU；`python -m scripts.serve` 按本机配置/回退 CPU）。显式 `--device 0` 仅作通用兼容覆盖，不属本轮冻结的 CPU 演示配置。
- 默认端口 `8765`；`--port 0` 自动分配。服务只监听 `127.0.0.1`。
- `--device`、`--python` 可覆盖默认值。
- 就绪后只在成功握手并监听后输出：
  `Local goggles demo: http://127.0.0.1:<端口>`
- Windows 使用 `.venv/Scripts/python.exe`，Linux 使用 `.venv/bin/python`；`--open-browser` 分别调用 `cmd` 与 `xdg-open`。

示例：

```bash
npm start -- --device cpu
npm start -- --server-preview --port 0
npm start -- --python .venv/Scripts/python.exe
```

Python 环境缺失、权重缺失或与 `weights/manifest.json` 校验不一致时，服务会报错，不会自行下载或改写模型。

## 行为约定

- 静态资源映射 `web/dist` 下九个路径：`/`（`index.html`）、`/favicon.svg`、`/theme.js`、`/model-status.js`、`/wenkai-ui.woff2`、`/app.js`、`/style.css`、`/training.js`、`/training-summary.json`；未登记路径返回 404（已退役的 `/video-logic.js` 不在表内，返回 404）。
- `GET /api/models` 返回模型清单 `models`、`max_upload_bytes`（8 MiB）与 `server_preview`，不再暴露视频能力字段。每次请求优先通过 worker 的 `metadata` op 取最新运行时元数据并刷新缓存，无此能力时回退握手元数据。`models[0]` 在既有 `id`、`name`、`run_name`、`note` 外新增字符串字段 `version`、`training_dataset`、`device` 和 `status`（来自 `weights/manifest.json` 与实际加载状态，不包含本机路径）：当前演示默认版本为 `course1000-e06-seed123-demo`、训练集为 `course1000_v1_20261219`（仅演示选择、非生产门槛达标；正式生产记录仍为 `course300-20261216`、`course300_20261216`），未登记自定义权重为 `unregistered`；`device` 为分类器实际运行设备（`cpu` 或 `cuda:N`，人脸定位与反向排除仍为 CPU）；`status` 为 `standby`（权重已校验、模型待懒加载）、`loaded`（加载成功）或 `error`（加载失败）。固定演示配置只返回 `yolo_two_stage`，不提供模型选择界面；默认入口对演示分类权重固定校验 SHA `d863fb25…`，缺失/漂移 fail-closed，不静默回退 course300，旧 classifier 别名不映射新 E06。
- `POST /api/predict` 接受原始图片字节，`X-Model-Id` 缺省为 `yolo_two_stage`，其他模型 ID 返回 422；上传只在内存中传输，不写入训练数据或临时图片。
- Host 必须是 `127.0.0.1:<端口>` 或 `localhost:<端口>`；跨源 Origin、未知路径、超限/空正文、分块传输、损坏图片和未知模型沿用原状态码与中文错误。
- 每个服务进程最多同时准入 100 个图片请求（含上传中、排队中与推理中），按图片接收完成顺序逐张推理；已准入请求声明的图片字节合计不超过 128 MiB，超出时在读取正文前直接返回 HTTP 503。队列满返回「识别队列已满，请稍后重新识别。」，字节背压满返回「当前排队图片过多，请稍后重新识别。」；上传完成后排队等待超过 60 秒返回「排队已超过 60 秒，请稍后重新识别。」。等待期间断开连接即移出队列并释放名额与字节额度。
- 网页为每次上传生成随机的 `X-Queue-Id` 请求头。用同一请求头访问 `GET /api/queue` 获取 `ahead`，正数为前方任务数，0 表示推理中，未入队或已结束时为 null。重复的在队编号返回 409。原 POST 可省略编号，结果只通过原连接返回。
- 上传在 Node 服务收到请求后限时 15 秒。上传中断会释放名额与字节额度，已经交给 Python 的推理则保留名额直到处理结束。被拒绝的连接在排空剩余请求体后关闭（排空限时 15 秒、上限 101 MiB）。
- Round 10 起视频模块彻底下线，`/api/video` 与 `/api/video/*` 路由不再注册（GET/POST/DELETE 等均按未知路径返回 404），不接收上传、不创建临时目录、不占用队列；测试与文档仅将其作为“不可用/已移除”回归。活动网页为纯图片单窗口：静态照片选择/拖入→本地预览→推理→结果或可恢复错误（JPG/PNG/BMP/WebP，非图片文件拒绝且不上传）。

## Worker 协议与生命周期

Node 以固定参数启动 `python -X utf8 -u -m src.backend.inference_worker`，使用 stdin/stdout 二进制帧：

1. 4 字节大端 header 长度；
2. UTF-8 JSON header `{op, id, model, meta_len, image_len}`（图片预测请求）；
3. `meta_len` 字节元数据和 `image_len` 字节原始图片。

worker 仅支持 `predict`（图片预测）与 `metadata`（可选元数据）两种操作。`predict` 使用上面的 `{op, id, model, meta_len, image_len}` 帧头和正文；元数据操作仅发送一个 JSON 帧头 `{op:"metadata", id}`（无后续正文），成功响应为 `{"type":"metadata_result","id":...,"status":200,"metadata": application.metadata()}`；失败沿用 `error` 帧（含 `id`、`status` 和中文错误）。原视频操作（`video`、`video_probe`、`video_cancel`）已随 Round 10 退役移除，收到时按既有协议错误路径以 `unsupported operation` fail-closed 拒绝（worker 以退出码 2 退出），不执行视频任务、不创建视频线程或临时文件。

响应同样是长度前缀帧：`ready` 携带模型元数据，`result` 携带请求 ID 与预测正文，`metadata_result` 携带请求 ID、状态码与最新元数据，`error` 携带请求 ID、状态码和消息；不再有视频流程响应消息。worker 只向 stderr 写日志，Node 转发到服务日志。启动握手成功且 HTTP 监听完成后才打印就绪行。

关闭时先拒绝待处理请求并停止接收连接，再关闭管道、按进程树终止自己启动的 Python（Windows 使用 `taskkill /T`，因为项目 `.venv` 的 `python.exe` 会再启动实际解释器），最后释放端口。worker 意外退出会使待处理请求失败并停止 Node 服务，需要用户重新启动；本阶段不自动重启。

## 测试与本地证据

```bash
cd server && npm test
cd .. && .venv/Scripts/python.exe -m unittest tests.test_inference_worker -v
.venv/Scripts/python.exe tests/run_regression.py
```

Node 测试覆盖九个静态路径（含 `/model-status.js`）与响应头、Host/Origin、上传限制与错误、模型元数据字段与刷新、排队顺序、结果归属、100 个准入名额与字节背压、排队超时、满队拒绝和取消、上传和推理期间的连接中断、服务关闭、worker 请求关联、`metadata` op 和错误，以及 `/api/video*` 路由与 `/video-logic.js` 不可用（404、不写盘不排队）回归。Python 测试覆盖帧边界、损坏帧、截断正文、错误状态、`metadata` op、连续请求，以及 worker 对视频 op 的不支持/拒绝回归。

常驻服务的实机验证与回退步骤见[部署说明](../deploy/README.md)；演示操作、100 人情景与故障处理见 [Round 7 演示操作指南](../docs/round7-demo-guide.md)。

## 未包含

- 不提供 Windows 桌面启动器、快捷方式或应用启动 CMD（已按用户决定移除）。
- 不打包 EXE、便携 Python/CUDA 环境，不部署、不推送。
- 不训练、不重评准确率、不修改模型或封存测试集。
