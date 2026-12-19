# Round 16 仅后端性能、并发、稳定性与故障恢复交付报告：推理超时、有界 worker 恢复、默认 CV 线程调优与真实 1→100 压测全部达标

- 规范版本：`docs/agent_development_standard.md` v1.0（2026-12-19 北京时间）；基线 `main=e33a2563470f791bc8eb8cab985159a4237aed04`（Round 15 交付、tracked clean）；R16 代码提交 `67b057f4fd74b1dc6c30c604a3049322c49053e8`（`feat(round16): add inference timeout, bounded worker recovery, and default CV thread tuning`，8 路径：`server/src/{inference-worker,main,http}.ts`、`server/test/{inference-worker,http}.test.ts`、生成 `server/dist/src/{inference-worker,main,http}.js`）；本报告与验收指南随 R16 文档提交入库。
- 本阶段只做后端性能、并发、稳定性与故障恢复。**识别结果/权重/阈值/裁剪/旋转/反向/validity/标签/概率语义/前端/冻结数据均未改变**：face `fd27189bfe5750a017648445700473459a6d02e7c3b0a3bfd8a54af77dd3b046`、`weights/goggles.pt`（E06 seed123）`d863fb2574ab3ebdc289196de4d6259e243afe058b1c02d7ac53b653ef593bff`、reverse `18df0912d5d5037dec57cbb7f0d3f299c2b4741dc6f268f36928be3064e52626`、`weights/manifest.json` `0bead1acb17ef0007723963c75a9859cdfb05a2b0f8afe01dd566a71c7e96320` 未改；模型版本 `course1000-e06-seed123-demo` / 数据集 `course1000_v1_20261219` / 默认设备 CPU；未联网下载、未读 `dataset/goggles/test` 或 challenge holdout 调参、未恢复视频/多人/集成/部署、未碰 PPT、未做 R17/18。团队含经理 3 人（R16-B 后端、R16-P 性能与故障验证 + 负责人 ≤8）；证据全部在 `.cache/dataset_work/r16/{backend,perf,fault,runs,lead}/`（Git 忽略未提交）。

## 1. 执行摘要与目标达成

| 目标 | 要求 | 最终实测（最终 dist / 默认配置） | 结果 |
|---|---|---|---|
| 100 并发成功 | 100/100（100%） | **100/100（100.0%）** | PASS |
| 错误 | 0 错误 outcomes | `{"success":100}`，0 非成功 | PASS |
| 结果隔离 | 0 错配（全部 `source_sha256`=上传 SHA） | **0 错配** | PASS |
| 100 并发总排空（真实 HTTP 墙钟） | ≤12s | **7.564 s**（吞吐 13.22 张/s） | PASS |
| 内存峰值 | Node+worker RSS ≤1.2GB（1200MB） | **948.5 MB**（Node 90.9MB；可用内存最低 2982.9MB） | PASS |
| 恢复探针 | 每级 200 且 SHA 匹配 | 6/6 级全部 200 + 匹配 | PASS |
| 真实故障恢复 | 在途/排队明确 JSON、无挂起/错配/重放、有界恢复、新探针成功 | kill 2 轮 + timeout 4 轮全部通过 | PASS |
| 未达项 | — | **本轮无未达项**（限制见 §5） | — |

- 口径声明：服务保持**单 Node + 单常驻 Python worker + 单 pipeline，Python 串行执行推理**；100 个真实 HTTP 并发请求在 Node 有界队列（maxAdmitted=100、字节预算 128MiB、排队超时 60s）排队。`drain_wall_s` 是真实 HTTP 并发客户端自 barrier 发起至全部响应完成的墙钟（含连接、上传、排队、串行推理、响应传输），不是单帧 `elapsed_ms`，也不声称并行推理；`elapsed_ms` 为解码后帧处理耗时（含 R15 explain PNG 编码）。
- 核心性能：最终默认 CV=20 / torch=2 下，100 并发 drain **7.564s**，warm 客户端 wall mean 3845.8 / P50 3766.21 / **P95 7075.22** / max 7522.47ms；单帧 `elapsed_ms` mean 61.88 / P50 57.25 / **P95 83.98** / max 358.9ms。最终代码 100 张串行复测 **8.958s**，相对 R15 默认 CV=8 基线 **11.108s −19.4%**，100/100 输出 label/reason/框/裁片长度完全一致、概率最大绝对差 **0.0**、0 翻转（`comparison_vs_baseline.json`）。
- 实际硬件/软件：CPU 12th Gen Intel Core i7-12700H（14 物理核 / 20 逻辑处理器）；内存可见 16,390,092 KiB（约 15.6 GiB）；Windows 11 家庭中文版 10.0.26300；Node v24.16.0；Python 3.14.0；torch 2.11.0+cu128（CPU 运行）；ultralytics 8.4.174；OpenCV 5.0.0；numpy 2.5.2；Pillow 12.3.0；psutil 7.2.2；requests 2.34.2。

## 2. 阶段 1：分段耗时剖析与唯一优化 OPT-1

- 方法：真实 `node server/dist/src/main.js --server-preview --device cpu --port 8797` + 真实常驻 Python worker + 真实 CPU 模型，`dataset/goggles/val` 前 100 张不同原图（与 loadtest `select_images(100)` 同选择，路径/SHA 见 `perf/profiling_baseline.json`），3 张 warmup 后逐张串行真实 HTTP 测量（n=100）；仅在独占目录以 `PYTHONPATH` 薄包装 `sitecustomize.py` 与 `NODE_OPTIONS=--require node_preload.js` 计时，不改产品代码/输出；`baseline_clean` 为无补丁落盘基线（R15 dist `inference-worker.js 16de32ae`）。
- R15 基线（默认 cv=8/torch=2）：100/100 HTTP 200、0 错配；串行 drain 11.108s；客户端 wall mean 110.888 / P50 96.319 / P95 131.682 / max 477.411ms；响应 `elapsed_ms` mean 79.166 / P95 100.095ms；冷 warmup 首张 2742.4ms；RSS 峰值 954.4MB。
- 分段（mean ms，占 wall）：`application.predict` **89.279（80.51%）**；其中 **face 检测（OpenCV DNN，105 次调用）55.124（49.71%）**、decode_image 9.422（8.50%）、reverse 10.257/次（触发 56/100，分摊 5.18%）、classify 6.803（6.14%）、validity 4.716（4.25%）、explain 2.042（1.84%，PNG 编码 1.774）、crop 0.569（0.51%）、预处理残差 3.223（2.91%）、retry 其它 1.515（1.37%，idx40 一张触发 soft_focus+rotation，face 共 6 次 274.9ms outlier）；Python `json.dumps` 0.348ms；Node 帧解码 0.176ms、`isPredictionResult` 0.744ms、stringify 0.121ms、response.end 0.605ms；HTTP/IPC/连接/上传残差 19.409ms（17.50%，串行新连接与 Windows 调度尾抖动，非推理）。触发率：reverse 56%、soft_focus 1%、rotation 1%、classify/crop/decode/explain/PNG 各 1 次/请求；R15 eye_patch base64 mean 99,308.5 字符（PNG 74,480.3 B），HTTP 响应 mean 100,033 B。
- 有边界假设验证：
  1. **线程 OPT-1（唯一采用）**：cv8/t2 串行 11.108s（face 55.124ms）→ cv12 10.260s（旧 dist）/10.224s（中间 dist）→ cv16 9.974s（运行中 dist 变更仅趋势）→ **cv20/t2 9.174s（face 37.767ms，−17.4%）**；torch 1 vs 2 无稳定收益。全部候选 100/100 label/reason/框/eye_patch 长度一致、概率最大绝对差 **0.0**、0 翻转；最终构建默认 cv=20 复测（§4.3）串行 8.958s（较基线 −19.4%），100/100 仍完全一致。
  2. **PNG 压缩级别（不改）**：默认即最快无损档（1.243ms / 74,480B）；level 0 只省 0.35ms/张但载荷翻倍（151,056B），level 1/3/6/9 编码更慢（2.4–29.2ms）；无损逐像素 100/100。
  3. **HTTP keep-alive（不改）**：100 并发为 100 个一次性客户端，keep-alive 不减连接数/服务端工作、收益≈0，有 socket/测试风险；现有 `Connection: close` 保持。
  4. **JSON/base64/协议校验（不改）**：Python dumps 0.348 + Node 解码/校验/stringify/end 约 1.65ms，合计约 2%；弱化 `protocol.ts` 校验或去 base64 复核省 <1%，维持安全校验；R15 explain 2.04ms（≈1.8% wall）为前端真实裁片契约必需，保留。
  5. **不可改**：权重、阈值/概率语义、decode/crop/rotation/retry/veto/validity 算法、单常驻/单 worker、R15 explain 字段/安全校验、冻结数据。
- **OPT-1 正式实现（R16-B）**：`server/src/main.ts` 启动 worker 构造环境时，仅当 `process.env.GOGGLES_CV_THREADS` 未设置或空串，设置 `workerEnv.GOGGLES_CV_THREADS = String(Math.min(20, availableParallelism()))`（本机 20，低核机自动 clamp；显式非空 env 原样透传，可设 `GOGGLES_CV_THREADS=8` 复现旧默认）；`GOGGLES_TORCH_THREADS` 不强制覆盖（Python 默认 2）；启动 stderr 打印有效线程声明（默认 `OpenCV 推理线程：20（默认 min(20, CPU 逻辑核数)）；可用 GOGGLES_CV_THREADS 覆盖。`），`--help` 增加说明；未改 `src/inference/**`/Python worker/识别逻辑。更高 CV 线程会提高 CPU 占用/温升，属显式声明的默认运行时配置变更；不同硬件压测结果不外推。

## 3. 阶段 2：超时、有界恢复与真实故障恢复验证

- **R16-B 实现**（`server/src/inference-worker.ts`、`main.ts`、`http.ts` 最小 1 处状态保留）：`InferenceWorkerOptions` 新增 `predictTimeoutMs` 默认 **30000ms**（可通过 CLI `--predict-timeout-ms <正整数ms>` 配置，非法/0/负数/小数/非数字/>2147483647 报错并退出码 2）、`maxRestarts` 默认 **3**、`restartBackoffMs` 默认 **500ms**（指数退避 cap 5s，默认 500/1000/2000ms）、`stableResetMs` 默认 **30000ms**（重启 ready 后稳定运行达时长清零重启计数）。
  - **单次预测超时**：每请求独立计时并在成功/错误/abort/超时/退出/close 时清理 timer 与 abort listener；超时立即移除 pending、不重放、向当前请求返回 **504** `识别超时（超过 X 秒/毫秒），请稍后重新识别。`；同会话其它在途请求 503 `识别进程无响应，正在重启恢复，请稍后重试。`；将 worker 视为不健康，受控终止旧进程树（Windows `taskkill /T /F` 保留），等待旧子进程退出后单飞按退避 spawn 新 worker。
  - **意外退出与生成隔离**：每会话独立 generation、FrameDecoder、pending、metadataPending、握手/稳定 timer；旧 generation 的 stdout/stderr/close/error/帧（含旧请求 ID 迟到 result/error）一律丢弃，不结算新请求、不误伤新 worker、不触发额外重启。意外退出时在途 predict/metadata 立即 **503** `识别进程意外退出，正在恢复，请稍后重试。`；不自动重试/重放失败请求；恢复窗口新 predict **503** `识别服务正在恢复，请稍后重试。`；`/api/models` 恢复期按既有契约返回 **500** 同中文消息；重启失败/握手超时/立即再退出均计数并退避；达上限 fail-closed：不再 spawn，`/api/predict` **503** `识别服务恢复失败，请重启本机服务。`，`/api/models` 500 同消息。`close()`/`terminate()` 清除全部 timer、阻止后续 spawn、幂等且进程可自然退出无残留 handle。
  - **main/http**：`main.ts` 初始 ready 失败仍退出 1，SIGINT/SIGTERM 正常关闭；`onUnexpectedExit` 仅记录 `推理进程意外退出（…），正在自动恢复；本机服务保持运行。` 不再停止 Node 服务；`http.ts` 仅保留 metadata `ApplicationError` 状态码（fail-closed `/api/predict` 503），队列/背压/隔离/静态/安全头/CSP 全部未动。客户端 abort 原语义保留；提交后断开不重发不串结果。
- **R16-B 假 worker 单测/集成验证**：`cd server; npm run check` exit0；`npm test` **52/52 pass，0 fail**（15.0s；原 39 + 13 项新测试），覆盖超时 504 精确消息/旧 worker 终止/重启/恢复成功/无重放、超时 pending/timer/abort 不冲突、旧请求 ID 迟到帧忽略且不额外重启、意外 exit 同时在途 predict+metadata 503、单飞重启仅 2 次 spawn、重启风暴 `spawn=1+maxRestarts` 及退避、达上限 fail-closed（predict/queryMetadata/metadata 全拒且后续不再 spawn）、重启握手超时计数、稳定运行计数重置、`close()` 恢复中/退避中取消 timer 不再 spawn、recovery 握手期间 close、CLI `--help`/非法 `--predict-timeout-ms` exit2；HTTP 保留全部既有测试并新增超时 504 JSON + 排队释放 + 两轮连续超时恢复后并发探针 200（小 `maxAdmitted/bytes` 验证不泄漏）+ 无重复执行、worker 意外退出服务保持监听/在途与排队 503 JSON/恢复期 `/api/models` 500 中文错误/恢复后 `/api/models` 200 + `/api/predict` 200 正确 `source_sha256`/仅 2 次 spawn、`maxRestarts=0` fail-closed 稳定 JSON。证据 `.cache/dataset_work/r16/backend/{npm_check_r16b.log,npm_test_r16b.log,python_regression_r16b.log,REPORT.md}`。
- **真实服务故障恢复（R16-P，最终 dist，真模型/真 Python worker，端口 8796 kill / 8798 timeout，全部 stderr 确认有效 CV=20；脚本 `fault/run_fault_recovery.py`、汇总 `fault/fault_analysis.json`、主运行 `fault/run_20261220-023136/`）**：
  - **在途 worker 被杀主运行**（默认 30s 超时）：初始 `/api/models` 200（0.545s），warmup 1 张真实图 200（冷 2816.51ms，基线一致）。Round1 4 张并发（`ac6adf56…`+3 张真实 val 图），t=191.91ms 用 psutil kill 自己启动的 worker 树（launcher/真解释器/conhost；Node PID 不变且存活）：1 张已完成真实 **200**（wall 155.0ms，SHA/label/reason/框/裁片/概率与基线一致、概率差 0.0）+ 在途 1×**503** `识别进程意外退出，正在恢复，请稍后重试。`（210.62ms）+ 排队 2×**503** `识别服务正在恢复，请稍后重试。`（211.34/210.92ms）；全部明确 JSON、<0.22s 完成、无挂起/错配/重放。旧 worker PIDs 全消失、新 PID 出现；日志 `exited unexpectedly (exit code 15)`、`restart scheduled in 500ms (attempt 1/3)`、`restarted worker ready (generation 2)`；kill 后 0.68s `/api/models` 恢复 200。恢复后 4 张真实探针全 **200** 且 SHA/label/reason/框/裁片长度/概率与基线完全一致（`ac6adf56…` 冷加载 3034.94ms→`wearing_goggles/yolo_classified`，其余 159.6/83.19/104.96ms）。Round2 3 张并发，t=231.47ms kill；3 张均以真实 **200** 完成（172.87–231.9ms，全部基线一致）；触发第 2 次恢复 `restart scheduled in 1000ms (attempt 2/3)`、`restarted worker ready (generation 3)`、kill 后 1.247s `/api/models` 200；总 Python worker spawn=3（初始+2 次，≤1+3）；恢复后 2 张探针全 200 基线一致；停止后端口关闭/残留 PID 0/TEMP 空目录清理。
  - **超时路径真实短测**：`--predict-timeout-ms 500`（冷加载 ~2.5s > 500ms 每代新 worker 真实 predict 均超时）：4 轮真实请求均 **504** `识别超时（超过 500 毫秒），请稍后重新识别。`（wall 871.74/967.96/1007.22/985.63ms）；前 3 轮每次受控终止旧 worker 并单飞自动恢复：`restart scheduled in 500/1000/2000ms (attempt 1/3,2/3,3/3)`、`restarted worker ready (generation 2,3,4)`、scheduled→ready 实测 **0.6708 / 1.1487 / 2.1564s**（递增非风暴），恢复期 `/api/models` 先 500 中文错误后 200（轮询 0.673/1.151/2.181s）；Python worker 实际 spawn 共 **4**（=1+3；另 4 个 `taskkill.exe` 为 killChild 辅助非 worker）；第 4 次超时后日志 `recovery failed after 3 restart attempts; entering fail-closed mode`，不再 spawn，`/api/predict` **503** `识别服务恢复失败，请重启本机服务。`（14.84ms）、`/api/models` 500 同消息（27.14ms），Node 存活/PID 不变、等待无新 spawn/风暴；清理端口关闭/残留 0。
  - **真实 vs 单测边界**：真实服务已覆盖 kill 路径、冷加载 timeout→受控终止→有界重启→fail-closed 路径；真实模型已 warm 后“卡死活跃 worker→超时→重启→新请求成功”的自然场景未能真实制造，由 R16-B 假 worker 单测/集成测试覆盖（52/52 pass），不夸大。
  - **初步运行披露**（`fault/run_20261220-022826/` 保留未删）：首次 kill 尝试因轮询准备耗时恰落在 Node 向 worker 写帧窗口，出现 1×明确 JSON **500** `无法向识别进程发送请求。`（日志 `worker: predict write error: write ECANCELED`，既有 write-error 路径，无挂起/错配/其它图结果/重放）+3×503；其 round2 为 1×在途 503+2×排队 503；恢复/探针/清理通过。主运行改用 60ms 休眠后直接 kill 记录 pending 得到典型 503 路径。该 500 为明确 JSON 失败而非成功，不影响目标，如实披露。

## 4. 阶段 3：统一条件真实图片 1→100 HTTP 并发短批与最终串行复测

### 4.1 命令与条件

- 最终命令（前台 exit 0，输出目录全新）：`.venv/Scripts/python.exe server/tools/r7_loadtest/loadtest_r7.py --scenario images --levels 1,10,25,50,75,100 --port 8797 --out-dir .cache/dataset_work/r16/runs/final_opt1`。
- 条件：真实 `node server/dist/src/main.js --server-preview --device cpu --port 8797`（最终 dist：`http.js 78663728…`、`inference-worker.js ec8cf3aa…`、`main.js d48e3b9b…`）+ 真实常驻 Python worker + 真实 CPU 权重；每级独立启动服务 + 默认 warmup（1 张真实 val 图）+ barrier 并发提交 + 默认 `/api/queue` 轮询 + recovery probe + 清理/停止；启动前显式清空 `GOGGLES_CV_THREADS`/`GOGGLES_TORCH_THREADS`，每级 `server_stderr.log` 均记录 `OpenCV 推理线程：20（默认 min(20, CPU 逻辑核数)）；可用 GOGGLES_CV_THREADS 覆盖。`（有效 CV=20、torch=2）；夹具 100 张 val 图与阶段 1 完全相同；未读 test/holdout。时间 2026-12-20 02:33:12–02:34:03 北京时间；原始 `runs/final_opt1/{run.json,summary.md,summary_opt1.json,summary_opt1.md,images_*/**}`。

### 4.2 每级结果（全部 6 级 100% 成功，0 错误，0 错配）

| level | 成功/提交 | outcomes | drain s | 吞吐/s | warm wall mean/P50/P95/max ms | warm elapsed mean/P50/P95/max ms | Node+worker RSS 峰值 MB | Node RSS MB | 可用内存最低 MB | 错配 |
|---:|---:|---|---:|---:|---|---|---:|---:|---:|---:|
| 1 | 1/1 | `{"success":1}` | 0.104 | 9.647 | 102.31 / 102.31 / 102.31 / 102.31 | 55.8 / 55.8 / 55.8 / 55.8 | 809.3 | 52.5 | 3159.7 | 0 |
| 10 | 10/10 | `{"success":10}` | 0.653 | 15.317 | 358.72 / 354.79 / 619.63 / 649.29 | 55.19 / 55.0 / 57.71 / 57.8 | 827.0 | 54.2 | 3162.6 | 0 |
| 25 | 25/25 | `{"success":25}` | 1.639 | 15.257 | 846.2 / 838.9 / 1551.46 / 1629.52 | 55.71 / 55.4 / 62.08 / 77.2 | 836.5 | 60.1 | 3136.3 | 0 |
| 50 | 50/50 | `{"success":50}` | 3.713 | 13.465 | 1854.17 / 1824.88 / 3546.32 / 3695.8 | 63.3 / 55.9 / 83.73 / 344.2 | 896.9 | 68.5 | 3090.8 | 0 |
| 75 | 75/75 | `{"success":75}` | 6.307 | 11.892 | 2988.88 / 2844.34 / 5700.56 / 6258.49 | 68.18 / 59.7 / 98.72 / 382.7 | 947.0 | 92.6 | 2980.0 | 0 |
| **100** | **100/100** | `{"success":100}` | **7.564** | **13.22** | **3845.8 / 3766.21 / 7075.22 / 7522.47** | **61.88 / 57.25 / 83.98 / 358.9** | **948.5** | **90.9** | **2982.9** | **0** |

- level=100：成功 100/100（100.0%），`outcomes={"success":100}`、`errors_sample=[]`；`result_isolation_mismatches=0`（全部 `source_sha256` 匹配上传 SHA）；labels wearing 55 / not_wearing 44 / unable 1；reasons `yolo_classified` 99 / `yolo_low_confidence` 1；device cpu 100；labels/reasons 与阶段 1 基线完全一致。
- 每级 cold warmup 均 200 且 `sha_match=true`（wall 2692.55–2764.68ms，含首次模型懒加载；`before_status=standby`→`after_status=loaded`）；每级 recovery probe 均 200 且 `sha_match=true`（wall 62.03–98.24ms）；每级日志“推理进程就绪”1 行、“推理进程意外退出”0 行；`stop.port_closed=true`、`residual_pids=[]`、`safety_triggered=[]`、`models_before/after path_leaks=[]`；level 100 outcomes 全部 success。
- 目标核对（`summary_opt1.json` `all_targets_pass=true`）：100/100 PASS、0 错误 PASS、0 错配 PASS、drain 7.564s ≤12s PASS、RSS 948.5MB ≤1200MB PASS、每级 recovery probe PASS、每级清理 PASS；**无未达项**。

### 4.3 最终代码默认 OPT-1 串行 100 张复测（对比阶段 1 R15 基线）

- `perf/run_serial_profile.py --port 8797 --out-dir .../runs_serial/final_default_opt1 --warmup 3 --limit 100`（最终 dist，未设 GOGGLES env，stderr 记录有效 CV=20 声明行；真实串行 HTTP）：100/100 成功、0 错配；串行 drain **8.958s**（vs R15 默认 8 线程 `baseline_clean` 11.108s，**−19.4%**）；客户端 wall mean 89.376 / P50 77.977 / P95 114.793 / max 384.978ms；face 检测 mean 35.978ms（基线 55.124，−34.7%）、classify 7.898、reverse 10.838（56 触发）、decode 8.998、validity 5.942、PNG 1.883、explain 2.172、app_predict 72.321ms；RSS 峰值 955.7MB。逐图对比 `comparison_vs_baseline.json`：label/reason/框/eye_patch 长度完全一致、概率最大绝对差 **0.0**、0 翻转。

## 5. 未达项、限制与如实披露

- **本轮无未达目标项**；未强行刷指标、未改口径/识别/多 worker/模型/阈值/权重。
- 真实故障恢复限制：真实模型已 warm 后“卡死活跃 worker 触发 predictTimeoutMs 并随后新请求成功”的自然路径未能真实制造（需人为暂停活跃进程），由 R16-B 假 worker 单测/集成测试（52/52）覆盖；真实服务实测覆盖了 kill 路径与冷加载 `--predict-timeout-ms 500` 超时→受控终止→有界重启→fail-closed 路径。
- 初步真实 kill 运行出现 1 次 stdin 写竞争路径明确 JSON 500 `无法向识别进程发送请求。`（无挂起/错配/重放；主运行 60ms 休眠后 kill 得到典型 503 路径），已保留记录并披露。
- 阶段 1 线程候选对比中 3 组使用 R16-B 中间 dist（同配置 cv12 旧/新差 0.4%，不影响结论）；阶段 3 全部在最终 dist 重跑；阶段 3 压测为单硬件（i7-12700H 14C/20T、16GB、Windows 11、CPU）、val 前 100 张固定夹具，不外推其他硬件/更大规模；每级 cold warmup 2.7–2.85s 属首次模型懒加载，不在并发 drain 内（loadtest 默认 warmup 口径）。
- 未读 `dataset/goggles/test` 或 challenge holdout；未做真实手机/部署/远程；R15 报告已披露真实手机未测等前端限制，本轮未改变前端。
- 清理：最终端口 8795–8798/8831/9265 无监听，无 `inference_worker`/`server/dist/src/main.js`/loadtest/fault 残留进程，所有运行 `port_closed=true`、`residual_pids=[]`，独占 TEMP 空 `torchinductor_hao11` 目录已清；**未留服务空跑**。

## 6. 修改文件、验证与回滚

- 代码变更（提交 `67b057f4…`，8 tracked）：`server/src/inference-worker.ts`（核心超时/受控恢复/generation 隔离/有界重启/fail-closed/close）、`server/src/main.ts`（`--predict-timeout-ms` 校验/帮助/透传、`onUnexpectedExit` 不再停服、OPT-1 默认有效 `GOGGLES_CV_THREADS=min(20, availableParallelism())` 与启动 stderr/help 声明）、`server/src/http.ts`（仅 `handlePost` 读取 metadata `ApplicationError` 保留状态码 1 处）、`server/test/inference-worker.test.ts`、`server/test/http.test.ts`（保留既有测试+新增）、生成 `server/dist/src/{inference-worker,main,http}.js`。未改 Python/前端/权重/数据/配置/文档。
- 负责人最终闸门复跑（前台全 exit0）：`tests/run_regression.py` **Ran 298 tests in 24.576s OK**；`cd server; npm run check` exit0、`npm test` **52/52 pass 0 fail**（15.0s，dist 哈希与 R16-P 压测最终构建一致：http `78663728`、worker `ec8cf3aa`、main `d48e3b9b`）；`cd web; npm run check` exit0、`npm test` **25/25 pass 0 fail**（0.17s）；`scripts.verify_r5_assets --root .` exit0 **overall_status=pass 9/9 checks issues0 warnings0**；默认权重 4 者 SHA 前后一致；`node server/dist/src/main.js --help` 含 `--predict-timeout-ms` 与 `GOGGLES_CV_THREADS`；`git diff --check` exit0（仅既有 CRLF 提示）。日志 `.cache/dataset_work/r16/lead/`。
- 验收指南：`docs/round16-acceptance-guide.md`（明早直接验收：启动/打开/样例/测试命令/模型与 SHA/性能硬件/未验/回滚/Git）；`README.md`、`server/README.md`、`docs/round7-demo-guide.md` 已同步当前前端、恢复语义、CLI 与性能现状。本机日志 `docs/change_logs/2026-12-20-22-round16-backend-performance.md` 与索引、`AGENT_HANDOFF.md` 已更新（Git 忽略）。
- 回滚：`git revert 67b057f4`（仅后端 Node 源码/测试/生成物，无权重/数据/前端迁移）；如只需旧 CV 行为可显式设 `GOGGLES_CV_THREADS=8`；如需旧故障行为则 revert 后重新 `cd server; npm run build`。证据目录 `.cache/dataset_work/r16/` 可保留供验收或整目录清理。
