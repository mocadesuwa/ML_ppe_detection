# 本机识别服务（Node.js + TypeScript）

Node 提供 HTTP、静态文件和进程管理，常驻 Python 子进程复用双阶段 YOLO 管线、Pillow、OpenCV 和 Ultralytics 完成模型推理。网页不再提供 Windows 桌面启动器或应用启动 CMD；部署方式、反向代理与资源占用见 [网页服务部署](../deploy/README.md)。本机演示固定单一模型 `course1000-e06-seed123-demo`（course1000 训练 E06 seed123，训练集 `course1000_v1_20261219`，仅演示选择、非生产门槛达标；CPU、单 worker、单常驻管线，无模型选择；正式生产记录仍为 course300-20261216）。Round 10 起视频模块已按用户决定彻底下线并归档至 `.archive/video/round10/`，活动服务与网页仅支持本机静态单人图片与前后端。最新明早验收步骤、页面功能与性能/故障恢复数字见 [Round16 验收指南](../docs/round16-acceptance-guide.md)；演示操作历史见 [演示操作指南](../docs/round7-demo-guide.md)，演示切换记录见 [demo-2026-12-19-course1000-e06-seed123.md](../docs/releases/demo-2026-12-19-course1000-e06-seed123.md)。Round 15 已更新纯图片前端（统一选图/拖拽/粘贴/相册/独立拍照、真实人脸框/眼周区域/实际裁片、可折叠五步、带框下载、错误恢复）；Round 16 增加单次推理超时、有界 worker 自动恢复与默认 CV 线程优化（识别结果/权重/阈值未变）；本轮将网页拆为图片识别首页（`/`）与独立模型说明页（`/model.html`），两页互相导航并高亮当前页，首页仅保留图片识别操作、不含模型说明或历史归档。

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
- `--predict-timeout-ms <ms>` 设置单次推理等待上限（正整数毫秒，默认 `30000`；非法值报错并退出码 2）；超时返回 HTTP 504 JSON 并触发受控 worker 重启与有界恢复（见下文 Worker 生命周期）。
- 有效 OpenCV 线程：`GOGGLES_CV_THREADS` 未设置或空串时，服务向 worker 传 `min(20, availableParallelism())`（本机 20；低核机自动 clamp；显式非空值原样透传，例如 `GOGGLES_CV_THREADS=8` 复现旧默认）；`GOGGLES_TORCH_THREADS` 不强制覆盖（Python 默认 2）。启动 stderr 打印 `OpenCV 推理线程：…` 声明；Round 16 实测仅降低耗时，100 张真实 val 图输出 label/reason/框/裁片长度完全一致、概率差 0.0。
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

- 静态资源映射 `web/dist` 下十一个路径：`/`（`index.html`）、`/model.html`、`/favicon.svg`、`/theme.js`、`/model-status.js`、`/wenkai-ui.woff2`、`/app.js`、`/model.js`、`/style.css`、`/training.js`、`/training-summary.json`（仍含 `training` 历史归档静态文件）；未登记路径返回 404（已退役的 `/video-logic.js` 不在表内，返回 404）。
- `GET /api/models` 返回模型清单 `models`、`max_upload_bytes`（8 MiB）与 `server_preview`，不再暴露视频能力字段。每次请求优先通过 worker 的 `metadata` op 取最新运行时元数据并刷新缓存，无此能力时回退握手元数据。`models[0]` 在既有 `id`、`name`、`run_name`、`note` 外新增字符串字段 `version`、`training_dataset`、`device` 和 `status`（来自 `weights/manifest.json` 与实际加载状态，不包含本机路径）：当前演示默认版本为 `course1000-e06-seed123-demo`、训练集为 `course1000_v1_20261219`（仅演示选择、非生产门槛达标；正式生产记录仍为 `course300-20261216`、`course300_20261216`），未登记自定义权重为 `unregistered`；`device` 为分类器实际运行设备（`cpu` 或 `cuda:N`，人脸定位与反向排除仍为 CPU）；`status` 为 `standby`（权重已校验、模型待懒加载）、`loaded`（加载成功）或 `error`（加载失败）。固定演示配置只返回 `yolo_two_stage`，不提供模型选择界面；默认入口对演示分类权重固定校验 SHA `d863fb25…`，缺失/漂移 fail-closed，不静默回退 course300，旧 classifier 别名不映射新 E06。
- `POST /api/predict` 接受原始图片字节，`X-Model-Id` 缺省为 `yolo_two_stage`，其他模型 ID 返回 422；上传只在内存中传输，不写入训练数据或临时图片。Round 15 起响应除既有字段外默认返回真实 explain 元数据：`face_box`/`eye_region_box`（原图方向像素 4 整数或 `null`，缩放/竖图/旋转坐标正确映射）、`eye_patch`（实际送分类器的 224×224 裁片 PNG base64 `{mime,width,height,base64}` 或 `null`，无 capture 时三字段均 `null`，绝不伪造）、`thresholds`（真实当前阈值常量 `0.60/0.50/0.75`）；`protocol.ts` 对可选字段严格校验（框界/整数/倒置、`null` 一致性、PNG 签名/base64 字符集与规范补位、base64 ≤512 KiB 字符/解码 ≤384 KiB、thresholds 0..1），有/无概率路径均 fail-closed，旧 payload 缺省字段仍兼容。默认/旧 `include_face_box` 调用语义与识别决策不变。
- Host 必须是 `127.0.0.1:<端口>` 或 `localhost:<端口>`；跨源 Origin、未知路径、超限/空正文、分块传输、损坏图片和未知模型沿用原状态码与中文错误。
- 每个服务进程最多同时准入 100 个图片请求（含上传中、排队中与推理中），按图片接收完成顺序逐张推理；已准入请求声明的图片字节合计不超过 128 MiB，超出时在读取正文前直接返回 HTTP 503。队列满返回「识别队列已满，请稍后重新识别。」，字节背压满返回「当前排队图片过多，请稍后重新识别。」；上传完成后排队等待超过 60 秒返回「排队已超过 60 秒，请稍后重新识别。」。等待期间断开连接即移出队列并释放名额与字节额度。
- 网页为每次上传生成随机的 `X-Queue-Id` 请求头。用同一请求头访问 `GET /api/queue` 获取 `ahead`，正数为前方任务数，0 表示推理中，未入队或已结束时为 null。重复的在队编号返回 409。原 POST 可省略编号，结果只通过原连接返回。
- 上传在 Node 服务收到请求后限时 15 秒。上传中断会释放名额与字节额度，已经交给 Python 的推理则保留名额直到处理结束。被拒绝的连接在排空剩余请求体后关闭（排空限时 15 秒、上限 101 MiB）。
- Round 10 起视频模块彻底下线，`/api/video` 与 `/api/video/*` 路由不再注册（GET/POST/DELETE 等均按未知路径返回 404），不接收上传、不创建临时目录、不占用队列；测试与文档仅将其作为“不可用/已移除”回归。活动网页为纯图片中文双页（Round 15 重写、本轮拆分）：首页 `/` 只做图片识别——选图按钮、拖拽、Ctrl+V 粘贴、手机相册 `accept="image/*"` 与独立静态拍照 `capture="environment"` 入口统一校验/状态机，多文件拒绝并保留原图，非图/损坏/超限本地即时中文提示且不上传；选图不自动上传、显式提交，提交中可取消/双击防护，旧响应与迟到错误不串新图；替换/清空/`pagehide` 严格重置并撤销全部 ObjectURL；503/429/超时/网络/非法 JSON 给可操作中文错误与无需重选图的“重新识别”恢复；结果卡三态文字+颜色+语义 aria，仅展示真实概率与真实阈值（无概率显示“本次未返回概率/—”，不编造）；SVG 叠加仅绘制真实 `face_box`/`eye_region_box`（`null` 时禁用开关并说明，不画假框）并可切换；点击“下载带框结果图”才以 canvas 原图分辨率合成当前开启真实框并下载安全文件名 PNG（不含路径）；`<details>` 默认折叠五步真实数据（原始图片→定位→真实 `eye_patch` 经 `blob:` URL 显示、非 `data:` 且遵守 CSP→分类→最终结果，`null` 不造假）。首页不含模型说明或历史归档，也不加载 `training.js`；独立模型说明页 `/model.html`（`/model.js`）展示四项运行信息、模型与数据集、指标分母口径、两阶段/裁剪/反向/阈值/三态说明、误判局限、拍摄建议与折叠历史归档，两页互相导航并高亮当前页。两页均无旧培训图表主视觉/无视频入口/无外部资源；保留明暗主题与模型版本/状态。上传仍保持原始二进制 body + `X-Model-Id`/`X-Queue-Id` 协议。

## Worker 协议与生命周期

Node 以固定参数启动 `python -X utf8 -u -m src.backend.inference_worker`，使用 stdin/stdout 二进制帧：

1. 4 字节大端 header 长度；
2. UTF-8 JSON header `{op, id, model, meta_len, image_len}`（图片预测请求）；
3. `meta_len` 字节元数据和 `image_len` 字节原始图片。

worker 仅支持 `predict`（图片预测）与 `metadata`（可选元数据）两种操作。`predict` 使用上面的 `{op, id, model, meta_len, image_len}` 帧头和正文；元数据操作仅发送一个 JSON 帧头 `{op:"metadata", id}`（无后续正文），成功响应为 `{"type":"metadata_result","id":...,"status":200,"metadata": application.metadata()}`；失败沿用 `error` 帧（含 `id`、`status` 和中文错误）。原视频操作（`video`、`video_probe`、`video_cancel`）已随 Round 10 退役移除，收到时按既有协议错误路径以 `unsupported operation` fail-closed 拒绝（worker 以退出码 2 退出），不执行视频任务、不创建视频线程或临时文件。

响应同样是长度前缀帧：`ready` 携带模型元数据，`result` 携带请求 ID 与预测正文，`metadata_result` 携带请求 ID、状态码与最新元数据，`error` 携带请求 ID、状态码和消息；不再有视频流程响应消息。worker 只向 stderr 写日志，Node 转发到服务日志。启动握手成功且 HTTP 监听完成后才打印就绪行。

关闭时先拒绝待处理请求并停止接收连接，再关闭管道、按进程树终止自己启动的 Python（Windows 使用 `taskkill /T`，因为项目 `.venv` 的 `python.exe` 会再启动实际解释器），最后释放端口。初始启动在首次 ready 前失败（spawn 失败/握手超时/无效帧）仍使 `ready()` 拒绝并让 Node 以退出码 1 结束；**首个 ready 之后的运行期故障自动恢复**（Round 16）：
- **单次推理超时**：默认 `predictTimeoutMs=30000ms`（`--predict-timeout-ms` 可配）；超时请求立即返回 HTTP 504 JSON `{"error":"识别超时（超过 30 秒），请稍后重新识别。"}`（按毫秒/秒格式化），移除 pending/清理 timer 与 abort listener、不重放/不重发；同会话其它在途请求 503「识别进程无响应，正在重启恢复，请稍后重试。」；worker 视为不健康，受控终止旧进程树（Windows `taskkill /pid <pid> /T /F`），等待旧子进程退出后单飞重启。
- **意外退出**：在途 predict/metadata 立即 503「识别进程意外退出，正在恢复，请稍后重试。」，不自动重试或重放失败请求；Node 服务保持运行并日志 `推理进程意外退出（…），正在自动恢复；本机服务保持运行。`；恢复窗口内新 predict 返回 503「识别服务正在恢复，请稍后重试。」，`/api/models` 按既有契约返回 500 同中文错误消息。每会话独立 generation/decoder/pending/timer，旧 worker 的迟到帧/错误/exit 事件全部丢弃，不会误结算新请求或触发额外重启。
- **有界重启与 fail-closed**：默认 `maxRestarts=3`、`restartBackoffMs=500`（指数退避 500/1000/2000ms，cap 5000ms）、`stableResetMs=30000`（重启 ready 后稳定运行 30s 清零重启计数）；重启失败/握手超时/立即再退出均计数并退避。达上限后不再 spawn，保持 fail-closed：`/api/predict` 503「识别服务恢复失败，请重启本机服务。」，`/api/models` 500 同消息，需重启本机服务。`close()`/`terminate()` 清除 restart/握手/稳定/pending 全部 timer、阻止后续 spawn、幂等关闭。请求超时/失败只向 worker 发送一次（集成测试计数验证不重复提交）。队列/背压/隔离语义（100 准入、128MiB、60s、admission finally release、`X-Queue-Id`）保持不变。

## 测试与本地证据

```bash
cd server && npm test
cd .. && .venv/Scripts/python.exe -m unittest tests.test_inference_worker -v
.venv/Scripts/python.exe tests/run_regression.py
```

当前 Node 测试 **52/52 pass**（`cd server && npm test`，约 15s）：覆盖十一个静态路径（含 `/model.html`、`/model.js`）与响应头、Host/Origin、上传限制与错误、模型元数据字段与刷新、排队顺序、结果归属、100 个准入名额与字节背压、排队超时、满队拒绝和取消、上传/推理期间连接中断、服务关闭、worker 请求关联、`metadata` op 与错误、`/api/video*` 路由与 `/video-logic.js` 不可用（404、不写盘不排队）回归，以及 Round 15 explain 字段协议正/反例校验/透传/旧 payload 兼容与 Round 16 假 worker 超时 504 精确消息/旧 worker 终止/重启恢复/不重放、pending/timer/abort 清理、迟到旧请求帧忽略、意外退出在途 predict+metadata 503、单飞重启、重启风暴 `spawn=1+maxRestarts` 与指数退避、握手中断/上限 fail-closed、稳定计数重置、`close()` 取消、`--predict-timeout-ms` CLI/help 测试与 HTTP 队列释放/恢复/连续超时隔离测试。Python 回归 **298 tests OK**（`tests/run_regression.py`），覆盖帧边界、损坏帧、截断正文、错误状态、`metadata` op、连续请求、视频 op 拒绝回归、真实 explain 元数据（框/裁片/阈值/坐标缩放/旋转/ordinary_eyewear_veto/eye_occluded/决策一致）及既有 R7/R13 契约。

Round 16 实机验收：i7-12700H/16GB/Windows 11/CPU 默认配置，真实 1→100 HTTP 并发短批 100/100 成功、0 错配、总排空 7.564s（目标 ≤12s）、Node+worker RSS 峰值 948.5MB（目标 ≤1.2GB）；最终串行 100 张 8.958s（相对 R15 默认 CV=8 基线 11.108s −19.4%，输出 0 翻转概率差 0.0）；真实在途 kill 与 `--predict-timeout-ms 500` 超时恢复定向验证通过（细节与限制见 [Round16 性能报告](../docs/reports/round16-backend-performance.md) 与 [Round16 验收指南](../docs/round16-acceptance-guide.md)）。常驻服务的历史实机验证与回退步骤见[部署说明](../deploy/README.md)；演示历史与 100 人情景见 [Round 7 演示操作指南](../docs/round7-demo-guide.md)（其中旧前端/旧“worker 退出即停服”描述已由 Round 15/16 取代，以本轮验收指南为准）。

## 未包含

- 不提供 Windows 桌面启动器、快捷方式或应用启动 CMD（已按用户决定移除）。
- 不打包 EXE、便携 Python/CUDA 环境，不部署、不推送。
- 不训练、不重评准确率、不修改模型或封存测试集。
