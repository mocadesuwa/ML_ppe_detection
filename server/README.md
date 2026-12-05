# 本机识别服务（Node.js + TypeScript）

Node 提供 HTTP、静态文件和进程管理，常驻 Python 子进程复用现有 `ImageClassifier`、Pillow、torchvision 与 PyTorch 完成模型推理。网页不再提供 Windows 桌面启动器或应用启动 CMD；部署方式、反向代理与资源占用见 [网页服务部署](../docs/local_demo.md)。旧的 `src.backend.serve_demo` 保留为兼容的 Python 单进程入口。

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

在项目根目录或 `server/` 下运行：

```bash
npm start -- --device cpu --open-browser
```

默认参数：

- 基线模型 `results/classification/goggles_v2_control/best.pt`；存在 `results/classification/goggles_v4_tail4/best.pt` 时自动作为 `candidate`。
- 普通模式默认 GPU 0；加 `--server-preview` 时默认 CPU，并且同一时间只处理一张上传。
- 默认端口 `8765`；`--port 0` 自动分配。服务只监听 `127.0.0.1`。
- `--weights`、`--candidate`、`--no-candidate`、`--device`、`--python` 可覆盖默认值。
- 就绪后只在成功握手并监听后输出：
  `Local goggles demo: http://127.0.0.1:<端口>`
- Windows 使用 `.venv/Scripts/python.exe`，Linux 使用 `.venv/bin/python`；`--open-browser` 分别调用 `cmd` 与 `xdg-open`。

示例：

```bash
npm start -- --device 0
npm start -- --server-preview --port 0
npm start -- --weights results/classification/goggles_v2_control/best.pt --python .venv/Scripts/python.exe
```

Python 环境缺失或模型路径不存在时，服务在启动阶段报错退出，不会自行下载或改写模型。

## 行为约定

- 静态资源仍只映射原有六个路径：`/`、`/favicon.svg`、`/app.js`、`/style.css`、`/training.js`、`/training-summary.json`；文件来自 `web/dist`。
- `GET /api/models` 返回模型清单、8 MiB 上限和 `server_preview`。
- `POST /api/predict` 接受原始图片字节，`X-Model-Id` 缺省为 `baseline`；上传只在内存中传输，不写入训练数据或临时图片。
- Host 必须是 `127.0.0.1:<端口>` 或 `localhost:<端口>`；跨源 Origin、未知路径、超限/空正文、分块传输、损坏图片和未知模型沿用原状态码与中文错误。
- 预览模式在读取正文前占用单请求名额，第二个请求立即得到 503；首个请求结束或中断后释放。
- 普通模式允许多个 HTTP 请求并发；每个请求带 UUID，worker 顺序推理并按 ID 关联结果，不会把上一张图的结果交给下一张。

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

Node 测试覆盖六个静态路径与响应头、Host/Origin、上传限制与错误、模型选择、预览繁忙、并发关联、上传中断、服务关闭时的待处理请求、worker 损坏帧、子进程崩溃和握手失败。Python 测试覆盖帧边界、损坏帧、截断正文、错误状态与连续请求。

真实新旧服务对照脚本：

```bash
.venv/Scripts/python.exe server/scripts/compare_services.py --device cpu
.venv/Scripts/python.exe server/scripts/compare_services.py --device 0
```

脚本用已登记的验证头像分别启动旧 Python 服务和新的 Node 服务，比较模型清单、预测字段、错误分支，记录 HTTP 时延与整棵进程树内存，输出到 `.cache/language-phase2/`（本机忽略目录）。验收摘要见 [语言分层方案](../docs/language_architecture_plan.md) 的阶段 2 记录。

## 未包含

- 不提供 Windows 桌面启动器、快捷方式或应用启动 CMD（已按用户决定移除）。
- 不打包 EXE、便携 Python/CUDA 环境，不部署、不推送。
- 不训练、不重评准确率、不修改模型或封存测试集。
