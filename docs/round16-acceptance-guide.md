# Round 16 明早验收简明指南：本机纯图片护目镜佩戴识别

> 项目目录：`F:/ML_ppe_detectation`（Windows 11 + 项目 `.venv` + Node 20+；本机 Node v24.16.0）。当前为**纯图片单人识别**：返回「佩戴护目镜 / 未佩戴护目镜 / 无法判断」，视频模块已按 Round 10 彻底下线归档，不恢复。模型仍为 **E06 seed123 + R13 规则**（Round 14 的 E09/E10 均未达目标且不优于现役，按预登记保留现役，未切换默认/未换权重/未改阈值；Round 15 仅前端与 explain 元数据，Round 16 仅后端性能/超时/恢复）。

## 1. 30 秒启动与打开（验收完请关闭，不预留后台服务）

在项目根目录打开 PowerShell（确认已激活 `.venv`，或把 `python` 换成 `.\.venv\Scripts\python.exe`），二选一：

```powershell
# 推荐：直接启动最终构建的 Node 服务 + 单常驻 Python worker（固定 CPU 默认配置）
node server/dist/src/main.js --server-preview --device cpu --port 8765

# 或使用项目既有入口（读取本机 configs/local.yaml 默认权重，走同一服务）
.\.venv\Scripts\python.exe -m scripts.serve --device cpu --port 8765
```

- 看到终端输出 `OpenCV 推理线程：20（默认 min(20, CPU 逻辑核数)）；可用 GOGGLES_CV_THREADS 覆盖。`、`推理进程就绪：yolo_two_stage（device cpu）` 与 `Local goggles demo: http://127.0.0.1:8765` 后，浏览器打开 `http://127.0.0.1:8765`。只监听本机 `127.0.0.1`，无外网请求/无 CDN。
- 可选后端参数：`--predict-timeout-ms <正整数ms>`（单次推理等待上限，默认 30000ms）；`GOGGLES_CV_THREADS=8` 可显式复现旧默认 8 线程（不设时默认 `min(20, 逻辑CPU数)`=20，本机 20）。
- **停止**：终端按 `Ctrl+C`；确认端口释放（无输出表示已释放）：
  ```powershell
  Get-NetTCPConnection -LocalPort 8765 -State Listen -ErrorAction SilentlyContinue
  ```

## 2. 模型版本、权重与现状（未变）

| 角色 | 路径 | SHA-256 |
|---|---|---|
| 人脸定位 | `weights/face.onnx` | `fd27189bfe5750a017648445700473459a6d02e7c3b0a3bfd8a54af77dd3b046` |
| 佩戴分类（演示 E06 seed123） | `weights/goggles.pt` | `d863fb2574ab3ebdc289196de4d6259e243afe058b1c02d7ac53b653ef593bff` |
| 普通眼镜反向排除 | `weights/reverse.pt` | `18df0912d5d5037dec57cbb7f0d3f299c2b4741dc6f268f36928be3064e52626` |
| 权重清单 | `weights/manifest.json` | `0bead1acb17ef0007723963c75a9859cdfb05a2b0f8afe01dd566a71c7e96320` |

- 核对命令：`Get-FileHash .\weights\face.onnx, .\weights\goggles.pt, .\weights\reverse.pt -Algorithm SHA256`。
- 模型版本 `course1000-e06-seed123-demo`、训练数据集 `course1000_v1_20261219`、默认设备 `cpu`（`/api/models` 与模型说明页 `/model.html` 显示；正式生产记录仍为 `docs/releases/production-2026-12-16.md` 的 `course300-20261216`，本次仅本机演示选择，未改生产/回滚资产）。
- 现役真实指标（Round 13/14 真实 CPU 同入口；**未读 test/holdout**）：V2 val150 **141/150=94.0%**、拒判 1、TP56/61=91.80%、P93.33%、F1 92.56%、未戴 FP 4/89=4.49%；固定旧147 **138/147=93.88%**；PPT 主原照 13/20、主显示 14/20 仅诊断非盲测；未戴 FP 4.49% 仍高于 ≤4% 目标（换算 ≤3/89），如实披露；Round 14 E09（138/150、FP7）与 E10（135/150、召回 51/61）无净收益未采用。

## 3. 页面验收步骤（约 5 分钟；桌面大屏 + 窄窗口）

准备本机静态单人图（不提交 Git）：例如 `dataset/goggles/val/wearing/ac6adf560000a6f7c2dfbf3bd2572044078f585c5fbc9029ed9a7230af5777c6.jpg`（佩戴）、`dataset/goggles/val/not_wearing/4fba4ed125ada5311f92887b396eca2521476961e6d7d66c1be1659e85be8911.jpg`（未佩戴竖图）、`input/01.jpg`；另可用任意纯色小 PNG 验证“无法判断”。

1. **首次打开**：首页为中文「护目镜佩戴识别」，顶栏有 `/`（当前页）与 `/model.html` 导航及连接状态，无视频入口/无旧大型培训图表、无模型说明或历史归档。点击“模型说明”进入 `/model.html`（可直接访问/刷新，当前页高亮）：运行信息显示模型版本 `course1000-e06-seed123-demo`、训练集 `course1000_v1_20261219`、CPU、模型状态（首次打开为 `standby`，完成一次识别后刷新该页显示「已加载」）；下方为摘要、两阶段/阈值/三态、指标口径、局限与拍摄建议，历史归档默认折叠。
2. **选图/提交**：用选图按钮（或把单张图拖入、Ctrl+V 粘贴、手机相册入口、独立“拍照”入口——手机实机未测，见 §6）选择示例图；选图后**不会自动上传**，点“开始识别”才提交。首次识别冷加载约 2.7–2.8 秒，之后热态一般约 0.08–0.15 秒（个别重试/大图可达数百毫秒）。
3. **结果与真实数据**：结果卡显示三态文字+颜色 + 真实耗时(ms)/设备/尺寸/模型版本状态；有概率才显示真实四舍五入值（如佩戴示例 99%/1%），无概率显示“本次未返回概率/—”，不编造 0%/100%；阈值显示后端真实返回 0.60/0.50/0.75；判定原因有中文可操作提示并保留原始代码。佩戴示例预期：`wearing_goggles / yolo_classified`，`face_box [274,92,485,305]`，`eye_region_box [247,11,512,258]`（实际概率/耗时以本次真实响应为准）。
4. **真实框/眼周/裁片/步骤/下载**：
   - 预览图上默认显示真实人脸框（青蓝）与眼周区域（粉）叠加，可分别开关；无真实框时不画假框、开关禁用并说明。
   - 展开“查看识别步骤”（默认折叠）：可见 ①原始图片 ②真实 `face_box`/`eye_region_box` 或未定位原因 ③实际 224×224 眼部裁片（来自后端真实 `eye_patch`，`blob:` URL，非 `data:`，无裁片时不造假）④真实概率/原因/阈值说明 ⑤最终结果。
   - 点击“下载带框结果图”才生成 PNG（原图原生分辨率+当前开启的真实框，文件名 `goggles-result-<时间戳>.png`，不含本地路径）；无真实框或全部关闭时按钮禁用并提示。
5. **替换/清空/隔离**：选第二张竖图（未佩戴示例预期 17%/83%，竖图坐标仍准确）或清空：旧结果/框/裁片/步骤全部清除、旧预览/裁片 ObjectURL 被 revoke；清空后可用“拍照”入口再选图走同一流程；不保存用户图片到磁盘、不显示本地路径。
6. **错误与恢复**：用不支持文件（如 `.txt`）或损坏 JPG 替换：客户端即时中文错误、保留原图、不提交；服务端 503/429/排队超时/网络/非法 JSON 给中文可操作错误与“重新识别”按钮，重试无需重选图；替换/清空后旧结果/旧迟到响应不会串到新图。
7. **窄屏**：把窗口缩到约 390/320px 宽或打开开发者工具设备模拟：图像区与结果区上下堆叠、无横向溢出、按钮可点、叠加框与步骤不溢出（我们已用桌面 Chrome 设备模拟验证 390×844 DPR2 与 320×568 DPR3；**真实手机/相机未测**）。
8. **可选后端恢复验收**：运行中在任务管理器结束自己启动的 `.venv` Python worker（不要动 Node 进程），正在推理/排队的请求会得到明确 5xx JSON（如 503「识别进程意外退出，正在恢复，请稍后重试。」或恢复期「识别服务正在恢复，请稍后重试。」），Node 服务不退出并自动有限重启（默认最多 3 次，退避 500/1000/2000ms，稳定 30s 重置）；约 0.7–1.3s 后 `/api/models` 恢复 200，新提交真实图片成功且结果/SHA 正确；连续失败达上限进入 fail-closed（`/api/predict` 503「识别服务恢复失败，请重启本机服务。」，需重启服务）。`--predict-timeout-ms` 单次超时返回 504「识别超时（超过 X 秒/毫秒），请稍后重新识别。」并触发同一受控恢复。队列仍为单 Node + 单 Python worker 串行推理，最多准入 100 张/128MiB/排队 60s。

## 4. 自动化检查命令与当前预期（前台串行执行，耗时约 1 分钟）

```powershell
.\.venv\Scripts\python.exe tests\run_regression.py          # 预期 Ran 298 tests ... OK
cd server; npm run check; npm test; cd ..                    # 预期 check 无错；tests 52 / pass 52 / fail 0
cd web; npm run check; npm test; cd ..                       # 预期 check 无错；tests 30 / pass 30 / fail 0
.\.venv\Scripts\python.exe -m scripts.verify_r5_assets --root .  # 预期 overall_status=pass，9/9 checks，issues 0，warnings 0
node server\dist\src\main.js --help                          # 含 --predict-timeout-ms 与 GOGGLES_CV_THREADS 说明
```

- Round 16 当时实跑结果：Python **298 / 298 OK**（24.576s）；server **52/52 pass**（15.0s）；web **25/25 pass**（0.17s）；资产校验 **9/9 pass，issues 0，warnings 0**；全部 exit 0（日志 `.cache/dataset_work/r16/lead/`，位于正确项目根、Git 忽略）。前端拆页后（2026-12-20）web 为 **30/30 pass**，server **52/52 pass**，Python **298 tests OK**，日志在 `.cache/dataset_work/frontend_split_20261220/`。
- 真实可见 Chrome 实窗前端验收（Round 15-Q，最终清版）：真实服务 + 非 headless Chrome 159 可见窗口 **159/159 PASS，0 FAIL，0 FATAL**；证据 `.cache/dataset_work/r15/qa/{REPORT.md,checks.json,run.log,*.png,downloads/…}`（截图/逐图证据不入 Git）。覆盖桌面并排、真实佩戴/未佩戴竖图/空白图、真实框与眼罩坐标映射误差<0.8px、步骤默认折叠与 5 步真实数据、带框 PNG 下载、替换/清空/拍照入口、非法/损坏/多文件拒绝、503 拦截重试、390/320 窄屏、无 console/CSP/路径泄露、清理。
- 双页拆分后（2026-12-20）真实可见 Chrome：桌面 **76/76 PASS**、窄屏 390/320 **271/271 PASS**，证据 `.cache/dataset_work/frontend_split_20261220/{desktop,mobile}/`（含截图与 checks.json；Git 忽略）。

## 5. 后端性能与真实并发/故障恢复实测（Round 16，最终构建）

- 硬件：12th Gen Intel Core i7-12700H（14 物理核 / 20 逻辑处理器），内存约 15.6 GiB，Windows 11 家庭中文版，Node v24.16.0，Python 3.14.0，torch 2.11.0+cu128（CPU 运行），ultralytics 8.4.174，OpenCV 5.0.0。最终构建 dist：`http.js 78663728…`、`inference-worker.js ec8cf3aa…`、`main.js d48e3b9b…`。
- **分段定位与优化**：R15 基线串行 100 张 11.108s，其中 face 检测（OpenCV DNN）55.124ms/张占 49.71% wall；PNG 级别/keep-alive/JSON/协议校验均收益<1%未改。采用唯一真实优化 **OPT-1**：默认有效 CV 线程 8→`min(20, 逻辑CPU数)`=20（torch 仍 2；env 可覆盖；低核机自动 clamp）；最终串行 **8.958s（−19.4%）**、face 35.978ms（−34.7%），100/100 输出 label/reason/框/裁片长度完全一致、概率最大绝对差 **0.0**、0 翻转。
- **统一条件真实图片 1→100 HTTP 并发短批**（命令行见 `docs/reports/round16-backend-performance.md` §4；每级独立真实服务+真实 CPU 权重+warmup+并发 barrier+recovery probe+清理，每级 stderr 确认有效 CV=20）：

| 并发数 | 成功/提交 | 总排空 drain | 吞吐/s | warm wall P50 / P95 / max ms | elapsed P50 / P95 ms | Node+worker RSS 峰值 MB | 错配 |
|---:|---|---:|---:|---|---|---:|---:|
| 1 | 1/1 | 0.104 s | 9.65 | 102.31 / 102.31 / 102.31 | 55.8 / 55.8 | 809.3 | 0 |
| 10 | 10/10 | 0.653 s | 15.32 | 354.79 / 619.63 / 649.29 | 55.0 / 57.71 | 827.0 | 0 |
| 25 | 25/25 | 1.639 s | 15.26 | 838.9 / 1551.46 / 1629.52 | 55.4 / 62.08 | 836.5 | 0 |
| 50 | 50/50 | 3.713 s | 13.47 | 1824.88 / 3546.32 / 3695.8 | 55.9 / 83.73 | 896.9 | 0 |
| 75 | 75/75 | 6.307 s | 11.89 | 2844.34 / 5700.56 / 6258.49 | 59.7 / 98.72 | 947.0 | 0 |
| **100** | **100/100** | **7.564 s** | **13.22** | **3766.21 / 7075.22 / 7522.47** | **57.25 / 83.98** | **948.5** | **0** |

- **目标全部 PASS（无未达项）**：100/100 成功、0 错误、0 错配（全部 `source_sha256`=上传图 SHA）、总排空 **7.564s ≤12s**、Node+worker RSS 峰值 **948.5MB ≤1200MB**（Node 90.9MB，可用内存最低 2982.9MB）、6/6 级 recovery probe 200。口径：单常驻 Python worker **串行**推理，100 HTTP 并发在 Node 队列排队；总排空是真实 HTTP 并发墙钟，不是单帧 elapsed，不声称并行推理；每级冷 warmup 约 2.7–2.85s 属首次模型懒加载，不在并发 drain 内。
- **真实故障恢复**（真模型/真 worker，端口 8796/8798）：① 在途 kill（30s 默认超时）：2 轮杀 worker 树，Round1 4 并发=1 已完成真实 200+1 在途 503「识别进程意外退出，正在恢复，请稍后重试。」+2 排队 503「识别服务正在恢复，请稍后重试。」（均明确 JSON、无挂起/错配/重放），Node 存活/PID 不变、旧 worker PID 全消失、新 PID 出现；日志 500ms(1/3)/1000ms(2/3) 退避与 generation 2/3 ready；kill 后 0.68s/1.247s `/api/models` 恢复 200；恢复后 6/6 真实探针 200 且 SHA/label/reason/框/裁片/概率与基线完全一致。② 真实短超时 `--predict-timeout-ms 500`（冷加载>500ms）：4 轮真实请求均 504 精确中文错误；前 3 轮受控终止旧 worker+单飞有界重启（spawn 共 4=1+3，退避 500/1000/2000ms，scheduled→ready 0.67/1.15/2.16s 递增）；第 4 次后 fail-closed `/api/predict` 503「识别服务恢复失败，请重启本机服务。」、`/api/models` 500 同消息，Node 存活无重启风暴。③ 限制：真实模型已 warm 后“卡死活跃 worker→超时→重启→新请求成功”自然路径未真实制造，由 server 假 worker 单测/集成 52/52 覆盖；初步 kill 运行曾出现 1 次 stdin 写竞争明确 JSON 500「无法向识别进程发送请求。」（无挂起/错配/重放，主运行已得典型 503 路径），如实披露。
- 详细证据：`.cache/dataset_work/r16/{REPORT.md,perf/PROFILING.md,fault/fault_analysis.json,runs/final_opt1/summary_opt1.{json,md},backend/REPORT.md}`（Git 忽略）与 `docs/reports/round16-backend-performance.md`。

## 6. 未验证项与如实限制

- **真实手机未测**：前端 390×844 DPR2 / 320×568 DPR3 仅为桌面 Chrome 设备模拟；`accept="image/*"` 相册与独立静态拍照 `capture="environment"` 入口仅验证属性与桌面文件选择器走同一状态机，未在 iOS/Android 实机测触摸/相机；真实 OS 剪贴板 Ctrl+V 与合法单文件鼠标拖拽未在实窗复测（由 web 单测覆盖），实窗仅以合成 DataTransfer drop 验证多文件拒绝并保留原图；文件选择器经 CDP 注入，非人工点击系统对话框。
- 后端真实故障恢复限制见 §5（warm 超时恢复成功路径由假 worker 单测覆盖；初步 kill 运行 1 次明确 JSON 500 write-error 竞争已披露）；压测为单硬件 i7-12700H/16GB/Windows 11/CPU/val 前 100 张固定夹具，不外推其他硬件或更大规模；更高 CV 线程默认会提高 CPU 占用/温升，可用 `GOGGLES_CV_THREADS=8` 恢复旧默认。
- 未读 `dataset/goggles/test` 或 challenge holdout；PPT 指标为诊断非独立盲测；Round 15 未在实窗逐一触发 429/超时/取消/排队轮询/ordinary_eyewear_veto 无概率有框路径（单测覆盖）；未部署/远程/恢复视频/多人；未做 R17/18、未动 PPT。验证结束本机无运行中服务/worker、测试端口均无监听。

## 7. 回滚与 Git

- 当前主线提交（均已 push，无强推；`git status` tracked clean，数据/权重/逐图证据/缓存/日志/本机配置均未入库）：R14 报告 `0d69f68…`、R15 代码 `1ff2b2a…` + 文档 `e33a256…`、R16 代码 `67b057f…`（`feat(round16): add inference timeout, bounded worker recovery, and default CV thread tuning`）+ 本轮 R16 报告/验收指南/说明文档提交（`git log --oneline -6` 与 `git ls-remote origin refs/heads/main` 可核对最新文档提交与远端一致）。最终验收前可用 `git status --short`、`git rev-parse HEAD`、`git ls-remote origin refs/heads/main` 核对。
- 回滚：仅需回滚后端时 `git revert 67b057f`（只涉及 Node 源码/测试/生成物，无权重/数据/前端迁移；回滚后执行 `cd server; npm run build`）；回滚前端/explain 元数据 `git revert 1ff2b2a` 并重跑 `cd web; npm run build`、`cd server; npm run build`。模型/数据/生产/回滚资产未改，无需数据迁移；仅想恢复旧 CV 默认可设 `GOGGLES_CV_THREADS=8`。
- 相关文档：`docs/reports/round16-backend-performance.md`、`docs/reports/round15-image-frontend.md`、`docs/reports/round14-clean-binary-eval.md`、`docs/reports/round13-image-inference-delivery.md`、`server/README.md`、`web/README.md`。
