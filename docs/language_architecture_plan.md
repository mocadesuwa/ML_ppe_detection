# 护目镜项目语言边界与迁移方案

> 历史记录。文中的目录与命令对应[旧版本源码](https://github.com/mocadesuwa/ML_ppe_detection/tree/f4df72b)。当前双阶段 YOLO 的运行方式见[项目首页](../README.md)。

设计基线为本地提交 `2785a93`。阶段 0–3 已交付；原阶段 4–5 的跨语言迁移已取消。

## 评估结论

TypeScript 负责网页交互和面向浏览器的 HTTP 服务。Python 负责数据处理、预检、训练、评估及模型推理。

### 当前调用链

- 网页由 Node.js + TypeScript 服务提供 HTTP、静态文件、请求限制与进程管理，模型推理由常驻 Python 子进程完成。`src.backend.serve_demo` 保留为兼容的 Python 单进程入口。Windows 桌面启动器（Tk）、WinForms 启动器、快捷方式生成与应用启动 CMD 已按用户决定移除，部署说明见 [网页服务部署](../deploy/README.md)。
- `src/backend/serve_demo.py` 同时提供白名单静态文件、模型清单和预测 HTTP 接口。`src/serve_demo.py` 是兼容入口。
- `web/dist/app.js` 管理上传、预览、异步状态与下载；`training.js` 绘制已保存的训练记录。网页已使用 JavaScript、HTML、CSS、SVG，新增 TypeScript 的收益主要是接口类型与构建检查。
- `src/inference/image_classifier.py` 处理图片、匹配已登记头像并执行预测。`src/model/preprocessing.py` 保留完整头像，等比缩放并填充至 224 × 224 后归一化。`src/model/classification_model.py` 还含训练辅助函数；划界时按调用职责处理。
- `src/training/`、`src/data/`、顶层兼容 CLI 及 `scripts/` 中有独立的训练、评估、预检和数据工作流。网页识别不依赖执行这些 CLI。

## 目标结构

| 部分 | 技术与责任 | 交付边界 |
| --- | --- | --- |
| 网页 | TypeScript 编译普通浏览器 JS；HTML/CSS/SVG 继续维护 | 保留现有静态路径和交互，部署编译产物即可 |
| 本机服务 | Node.js + TypeScript 提供 HTTP、静态资源、请求限制、进程管理 | 浏览器沿用现有 API；图片在内存中传输 |
| 模型推理 | 常驻 Python worker 复用 Pillow、torchvision 和 PyTorch | 按模型缓存网络；解码、预处理、设备选择、检查点校验、字节和像素摘要、类别与分数在此计算 |
| 网页部署 | Node 服务监听回环地址，构建产物随源码提交；必要时经反向代理访问 | 不提供桌面客户端、安装程序或应用打包；浏览器直接访问服务地址 |
| 数据与评估工具 | Python 管理清单、划分、预检、指标和报告 | 网页读取已生成的结果 |
| 训练及其测试 | Python 运行训练、导出检查点并验证模型 | 继续使用现有训练入口 |

建议将 TS 源码、锁文件、构建配置与可直接运行的产物一同纳入版本管理。浏览器和 Node 使用独立的编译配置。开发端实测已有 Node v24.16.0、npm 11.13.0；采用项目本地编译器，离线运行页面无需 CDN 或现场下载编译工具。新服务同时依赖 Node 和现有 Python 模型环境，这项安装成本应体现在启动说明中。

### Node 与推理核心之间的通信

推荐 Node 以固定参数启动一个常驻子进程，使用标准输入输出。回环 HTTP 复用旧服务适合短期对照，但长期运行需要额外端口和两个 HTTP 生命周期；逐请求启动 Python 则丢失模型缓存。直接对照新旧服务即可验收，无需先交付一套代理再退役。

建议请求包含操作名、请求 ID、模型 ID、元数据长度与图片长度，以明确的长度边界传输 UTF-8 元数据和原始图片字节；响应同样关联请求 ID，日志走 stderr。启动握手读取基线与可选候选的可用状态。Node 只在 worker 就绪并成功监听后打印当前启动器识别的就绪行。服务退出时关闭管道并回收自己启动的进程；中途崩溃要结束待处理请求，避免悬挂或把旧结果交给下一张图。首次交付允许用户用现有重启操作恢复。普通模式对并发请求正确关联结果；预览模式保留读正文前的单请求占用与繁忙反馈。测试需覆盖请求中断、损坏帧以及停止时仍有请求的情形。

## 迁移里程碑

| 阶段 | 实施范围 | 放行证据 | 回退 |
| --- | --- | --- | --- |
| 0　记录基线 | 从当前静态页面、服务、启动器和既有测试整理固定输入及预期 | 记录实际请求/响应、CPU/GPU、冷启动和连续调用、启动与退出流程；使用合成图或已登记验证图 | 仅增加对照证据 |
| 1　网页 TypeScript 化 | 新建网页 TS 源码与本地构建配置，沿用现有 JS 文件名 | 干净构建可复现；真实浏览器上传、识别、替换坏图、下载、折叠资料和窄屏测试通过 | 回退本阶段提交即可使用旧 JS |
| 2　推理 worker 与 Node 服务 | 先测独立 worker，再联调 HTTP；旧服务并行保留，用不同本地端口比较 | 下表接口行为通过；验证连续请求复用模型、两模型选择、异常退出与进程清理；记录整棵进程树的内存和时延 | 启动原 Python HTTP 入口 |
| 3　移除桌面入口并交付部署说明 | 删除 Tk 与 WinForms 启动器、快捷方式生成、应用启动 CMD、桌面专属测试及失效文档入口；保留网页、favicon 与可在 Windows/Linux 运行的 Node + Python 服务；按实际协议编写构建、权重、环境、启动停止、回环、反向代理与外部入口提示 | 真实浏览器经本机反代模拟入口完成资源加载、上传、推理与下载；非回环 Host 仍被拒绝；Python 回归与 Node 测试通过 | 由对应提交恢复桌面入口文件；兼容的 Python 服务保留 |

每个实施阶段单独记录验证并本地提交。Python 模块继续使用现有回归套件。

## 核心验收合同

- **静态资源与边界。** 维持现有六个资源路径、Content-Type、CSP、禁止缓存、Host/Origin 检查和仅监听回环地址。缺省端口 8765，支持动态端口。
- **模型与上传。** 保留 GET /api/models、POST /api/predict、X-Model-Id、缺省 baseline、可选 candidate、8 MiB 字节上限、静态图片类型与解码尺寸限制。对照空正文、未知模型、坏图、跨源、预览繁忙及错误 JSON；上传与下载过程中不持久化原图。
- **预测。** 同图、同模型、同设备验证类别顺序、字节摘要、图片尺寸、权重摘要、known_splits 及分数字段；CPU/GPU 分别建立对照，记录浮点容差依据。elapsed_ms 按真实耗时单独检查。显式设备优先，普通模式默认 GPU 0，预览模式默认 CPU。
- **模型完整性。** 核验文件变更、检查点与配置/数据指纹不符、缺少可选本地清单等既有分支。服务进程不得自行推算或覆写模型分数。
- **真实使用。** 桌面宽度与 390px 窄屏浏览器、经反向代理的外部入口、中文路径、损坏图片后保留旧结果、重连及 JSON 下载纳入实测。2 GB 主机的资源结论需要独立测量；本机模拟部署不代替云主机验收。

## 决策与下一步

当前交付范围为网页、Node 服务和部署说明。发布目标由用户评估后决定，部署步骤见[网页服务部署](../deploy/README.md)。

2026-12-07 已按用户确认完成 ECS 常驻服务迁移并退役仓库中的旧 Python HTTP 入口。网页使用 Node 启动，Python 负责训练与推理。原部署的回退步骤见[部署说明](../deploy/README.md)。下文保留各阶段验收时使用的命令。

## 阶段 0 验收记录

2026-12-05 在迁移前提交 `9dec027` 上，分别以 CPU 与 GPU 0 启动原服务（端口 0）。从就绪行取得端口后读取模型列表，同一已登记验证头像连续预测两次，再提交损坏数据。列表返回 baseline、8 MiB 上限和普通模式。两次有效请求均返回 200；同一设备除耗时外全部预测字段一致，尺寸为 1785 × 2634，登记划分为 val，类别为 wearing_goggles。CPU 佩戴分数 0.50894421，GPU 0 为 0.50883013。损坏数据均返回 422。结束各自服务后，原端口无法再连接。

模型返回的首次/第二次 elapsed_ms 分别为 CPU 20002.7/31.9、GPU 4065.2/71.7；这些是本机本次观测，未作为性能门槛。使用真实 Chrome 复验了选图、GPU 推理、JSON 下载与源图摘要、损坏及多图替换时保留上次结果、资料展开、清空和 390px 布局。证据保存在本机忽略目录的 ts-baseline.log 与 ts-baseline-browser.log。本阶段未重测 Tk 启动器窗口，亦未评估模型准确率。

## 阶段 1 验收记录

2026-12-05 11:58 北京时间。阶段 1 网页 TypeScript 迁移完成，CodeBuddy 实施，主 Agent 独立验收。网页应用逻辑和图表源码在 web/src；npm 锁定 TypeScript 5.9.3，严格检查后仍输出原有两个普通 JS 文件。HTML、CSS、服务端和模型未改。更新根 README、web/README.md、.gitignore 及 web 构建配置。
空目录仅复制配置、锁文件和源码，npm ci、npm run check、npm run build 均通过，两份 JS 的 SHA-256 与交付文件完全相同。项目回归 238 项通过（30.332 秒）。Chrome 验收前两次在选图后等待按钮可用超时；将实窗置前并调整浏览器后台节流参数后完整通过，未确认前两次超时的唯一原因。GPU 识别、下载字段与源图摘要、损坏及多图替换、训练指标和资料切换、清空、390px 布局均通过。未重测 Tk 实窗或重新评价准确率。本次授权阶段 0–1 至此结束。日志 .cache/ts-accept-build.log、.cache/ts-accept-focus.log 和 build.log。

上述根目录历史 `build.log` 的本机归档路径为 `.archive/2026-12-09-ppe-local-archive-batch-01/build.log`。

## 阶段 2 验收记录

2026-12-05 12:21 北京时间，实施基线 `ba9568b`。阶段 2 的常驻 Python stdio worker 与 Node.js + TypeScript 本机服务已完成，CodeBuddy 实施，主 Agent 复核。旧 Python 服务、Tk 启动器、快捷方式和 `start_demo.cmd` 未改，默认入口仍是旧服务；阶段 3 尚未开始。

### 实现范围

- `src/backend/inference_worker.py`：4 字节大端长度前缀 + UTF-8 JSON header + 元数据 + 原始图片的帧协议；启动握手返回模型清单与上传上限；复用 `DemoApplication` / `ImageClassifier`，模型按进程缓存；日志只写 stderr；损坏帧、截断正文、超界长度直接关闭流，单次预测错误按 422/500 返回并保持后续帧可用。
- `server/`：Node TypeScript 服务、worker 客户端、HTTP 层、CLI 与测试。`server/dist/src/*.js` 为提交的运行产物，`server/dist/test/` 由测试生成并忽略。Node 只在 worker 握手和 HTTP 监听都成功后打印原有就绪行。
- HTTP 继续使用 `web/dist` 的六个静态路径、原 Content-Type、CSP、`no-store`、Host/Origin 检查和 `127.0.0.1` 绑定；保留 `GET /api/models`、`POST /api/predict`、`X-Model-Id`、8 MiB 上限、模型选择、预览单请求占用与中文错误。
- 普通模式按 HTTP 请求 UUID 关联 worker 结果；预览模式在读取正文前占用名额，中断或完成后释放。关闭时拒绝待处理请求、停止监听、关闭管道并按进程树回收 Python（Windows 使用 `taskkill /T`，因为项目 `.venv` 的 `python.exe` 会再启动实际解释器）；worker 意外退出时服务以非零码结束并释放端口，不自动重启。

### 验证结果

- Python 回归 245 项通过（29.032 秒，包含新增 7 项 worker 协议测试）；Node 14 项通过（8.201 秒）。`npm ci`、`npm run check`、`npm run build` 通过；在只复制配置、锁文件和源码的空目录中构建，五个 `dist/src/*.js` 的 SHA-256 与交付文件完全一致。证据：`.cache/language-phase2/build-check-final.log`、`repo-hashes-final.txt`、`temp-hashes-final.txt`。
- 真实新旧服务对照使用已登记验证头像 `sh17_p15200454`（1785 × 2634，`val`，`wearing_goggles`，源图 SHA-256 `98a41de71919780b1c6abe667e1da0121ade8c3fe330fe408d1bb5008b72512b`）。CPU 与 GPU 0 分别启动旧 Python 服务和新 Node 服务，端口均为 0；两侧模型清单、baseline/candidate 预测字段、损坏图及未知模型（422）、空正文（413）、跨源（403）、目录穿越（404）全部一致，浮点最大差 0.0，结束后两个端口均不可连接。
- CPU：baseline 首次/第二次 `elapsed_ms` 旧 3307.7/36.5、新 2921.2/35.6；HTTP 墙钟旧 3467.1/201.3、新 3091.7/211.0 ms；candidate 首次旧 148.2、新 133.3 ms。整棵进程树峰值 RSS 旧 638.3 MiB、新 720.2 MiB；私有提交旧 1656.2 MiB、新 1687.1 MiB。启动到就绪旧 177.9 ms、新 317.1 ms；停止旧 67.2 ms、新 67.6 ms。
- GPU 0：baseline 首次/第二次 `elapsed_ms` 旧 3530.0/83.5、新 3514.9/34.5；HTTP 墙钟旧 3683.4/281.0、新 3684.6/241.4 ms；candidate 首次旧 216.1、新 151.5 ms。整棵进程树峰值 RSS 旧 1061.9 MiB、新 1159.5 MiB；私有提交旧 2210.5 MiB、新 2267.1 MiB。启动到就绪旧 178.2 ms、新 317.4 ms；停止旧 116.0 ms、新 108.1 ms。以上为一次本机观测，不作为性能门槛。
- 真实预览模式（新服务 CPU）：首张 200、`elapsed_ms` 3015.4，占用期间第二张 503 且返回原繁忙提示，首张结束后重试 200（35.6 ms），停止后端口关闭。证据：`.cache/language-phase2/preview-new.json`、`preview-new.log`。
- 真实并发（新服务 CPU）：三张不同图片分别使用 baseline/candidate/baseline 并发提交，全部 200，`source_sha256` 与模型 ID 均对应自己的请求，端口关闭；证据：`.cache/language-phase2/concurrent-new.json`、`concurrent-new.log`。
- 失败清理：终止新服务的 Python worker 进程树后，Node 以退出码 1 结束，端口关闭，后续连接被拒绝；证据：`.cache/language-phase2/worker-crash-new.json`、`worker-crash-new.log`。直接调用 worker 关闭后，系统中不再有 `src.backend.inference_worker` 进程。
- 旧回归的跨源用例改为不发送正文，避免旧 Python 服务在读取正文前返回 403 时的 Windows 客户端竞态；修复后 245 项全量回归通过，该用例连续 5 次通过，旧服务代码未改。
- 新旧服务都使用同一 `goggles_v2_control` 与 `goggles_v4_tail4` 权重；未重新训练、未改数据、未消耗封存测试集。完整输出见 `.cache/language-phase2/compare-cpu-final.json` / `.log`、`compare-gpu-final.json` / `.log`。

### 限制与下一步

- 本次未重新执行 Chrome 页面验收，也未重测 Tk 实窗；`web/dist` 文件未修改，Node 服务的六个静态路径与响应头由 Node 测试覆盖。阶段 3 按移除桌面入口后的新范围验收，桌面启动器不再重测。
- Node 进程树比旧服务多 Node 本身与 Windows `conhost`；CPU 与 GPU 峰值 RSS 分别多约 82 MiB、98 MiB，私有提交多约 31 MiB、57 MiB。2 GB 主机上的余量仍需在部署前单独测量。
- 未实现 worker 自动重启、跨平台实机验证或应用打包；这些属于后续阶段或另行授权范围。
- 主 Agent 复核了实现范围和验证记录，本机重新构建并通过全部 14 项 Node 测试。阶段 2 独立本地提交。

## 阶段 3 验收记录

2026-12-05 15:16 北京时间，实施基线 `933bb24`。用户取消 Windows 桌面应用后，本轮把阶段 3 改为移除专用桌面入口并交付网页部署说明；CodeBuddy 实施，主 Agent 验收提交。

### 实施范围

- 移除 `scripts/launch_frontend.py`（Tk）、`scripts/create_frontend_shortcut.ps1`、未提交的 WinForms 启动器 `scripts/launch_frontend.ps1`、`start_demo.cmd`、`tests/test_frontend_launcher.py` 及本机生成且已失效的快捷方式。启动器任务为测试引导加的 `--shutdown-on-stdin-close` 与 CMD 的 Node 分支一并回退，工作区未保留该任务的未提交改动。
- 保留 `web/dist/favicon.svg` 与 Node 服务的六个静态路径；保留 Windows 与 Linux 下运行 Node + Python 服务的能力（`.venv/Scripts/python.exe`、`.venv/bin/python`、`cmd` 与 `xdg-open`）。
- 网页在 `web/src/app.ts` 增加入口判断：回环地址显示“本机服务已连接”“图片仅在本机处理”，经其他主机名或代理打开时显示“服务器已连接”和“图片会上传到这台服务器，在内存中处理”。重新构建 `web/dist/app.js`。
- 重写 [网页服务部署](../deploy/README.md)：构建产物、权重与 Python 环境、Windows/Linux 启动停止、本机接口、回环与 SSH 隧道、nginx 的 Host/Origin 改写、外部入口提示和资源占用。同步 README、server/README、web/README 与 CHANGELOG。
- 未改推理核心、模型、数据、权重或封存测试；未放宽 Host/Origin 校验，服务仍只监听 `127.0.0.1`。

### 验证结果

- Python 回归 242 项通过（32.140 秒），较阶段 2 的 245 项减少已移除的 3 项桌面启动器测试。`web` 的 `npm run check`、`npm run build` 与 `server` 的 `npm run check`、`npm test` 通过，Node 14 项通过（9.2657 秒）。
- 本机反代模拟部署入口：Node 服务监听 `127.0.0.1:8765`（CPU），前置最小转发脚本监听 `127.0.0.2:18080`，按文档把 Host 改写为 `127.0.0.1:8765`、Origin 改写为 `http://127.0.0.1:8765`。六个静态路径经代理全部返回 200 且 Content-Type 正确（`/` 23863 字节、`/favicon.svg` 423、`/app.js` 16853、`/style.css` 34071、`/training.js` 7798、`/training-summary.json` 9295）。
- 服务自身仍拒绝未登记的主机：直接向 `127.0.0.1:8765` 发送 `Host: demo.example.com` 或外部 Origin 均返回 403；本轮没有增加通配主机放行。
- 真实 Chrome 经 `http://127.0.0.2:18080/` 访问：页面显示“服务器已连接”与“通过外部页面访问，图片会上传到这台服务器，在内存中处理”，六个资源中浏览器实际加载的五个均 200，无网络加载失败。上传已登记验证头像 `sh17_p15200454`（1785 × 2634，`val`）完成 CPU 推理，页面显示“已佩戴护目镜”与佩戴分数 50.9%，下载的 JSON 中 `source_sha256` 与图片 SHA-256 `98a41de71919780b1c6abe667e1da0121ade8c3fe330fe408d1bb5008b72512b` 一致，设备 `cpu`，首次 `elapsed_ms` 7559.5。改从 `http://127.0.0.1:8765/` 打开同一页面时恢复“本机服务已连接”“图片仅在本机处理”。截图与数据见 `.cache/language-phase3/external-entry-result.png`、`deploy-entry.json`、`deploy-qa.log`。
- 终止服务进程后 8765 与 18080 端口均关闭，系统未残留 `src.backend.inference_worker` 进程。

### 限制与下一步

- 本轮没有 nginx、systemd 或云主机环境，部署示例未实际执行；只验证了等价转发脚本所需的 Host/Origin 约定、静态资源、上传、推理与下载。实际部署前需按说明逐项核实。
- 未重测 390px 窄屏、中文路径、损坏图片替换等旧页面项，也未重评准确率；本轮识别使用验证集图像，仅验证交互与入口文案。
- 优雅停止（Ctrl+C）沿用阶段 2 与 Node 测试的结论；本轮以终止进程验证端口释放与 worker 回收，未重跑控制台信号路径。
- 根据用户最新确认，数据和训练继续由 Python 承担，原阶段 4–5 的迁移任务已取消。
