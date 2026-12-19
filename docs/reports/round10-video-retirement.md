# Round 10 交付报告：视频模块彻底下线与纯图片前后端（2026-12-19）

- 规范/基线：`docs/agent_development_standard.md` v1.0（2026-12-19 北京时间）、`AGENTS.md`、`AGENT_HANDOFF.md`；起点 `main` = `34ebb2fac5c8111e241a38b54060539893f1c8fc`（与 `origin/main` 一致，初始仅协作方在途 `web/` 改动）。本轮主经理=负责人，协调 5 名主侧工作者 R10-W01～W05 与协作经理（独占 `web/` 及 `web_snapshot/`），全部完成、在途 0；作业遵循同一 OpenCode Go DeepSeek V4.1 Flash 1214 Max、独立写入边界、串行 Git 窗口。
- 用户决定/执行口径：Round 10 **彻底下线视频模块**，活动应用只保留静态单人图片识别与前后端；先在本机 `.archive/video/round10/` 完成可恢复归档并逐文件校验，再移除活动视频代码、协议、接口、测试、压测模式、专属缓存与 `dataset/videos`；保留 Course1000 E06 seed123 默认分类器、face/reverse 权重、全部图片/标注/来源/分组、冻结快照和历史证据的事实；不训练、不新采集/外采、不远程部署、不替换或回滚权重、不删除既有历史归档或 `.git` 历史。
- 结论：**活动代码/接口/worker/压测/现行文档均为纯图片口径；视频模块可恢复归档已完成并验证；非视频图像资产、权重 SHA、冻结快照保持不变；最终 Python 回归 284 tests OK、server 34/34、web 19/19、真实 Chrome 纯图片 68/68、资产校验 9/9 pass、真实模型纯图片压测 sessions 1000/1000 与 images 1..100 全成功。** 视频能力现由 API/静态/CLI/压测明确拒绝或返回 404，不再作为任何活动入口。

## 1. 视频归档（先归档、校验、抽样恢复，后移除）

- 顶层说明：[`.archive/video/round10/README.md`](../../.archive/video/round10/README.md)。归档为 Git 忽略的本机目录，**不提交 Git**，不替代既有 `.archive/` 其它目录、`.archive/weights/offline/` 或 Git 历史；`.cache/dataset_work/rollback/**` 与既有历史归档未触碰。
- 非 web 快照：`.archive/video/round10/nonweb_snapshot/`（R10-W01，在任何活动移除之前完成）
  - **619 个文件 / 1,751,543,939 B**，按仓库相对路径保存：`mixed_original` 132、`pure_video` 10、`dataset_video_data` 456、`dataset_metadata_original` 4、`local_overlay` 4、`cache_video` 13；`__pycache__` 74 个仅记录未复制；`web/` 路径 0。
  - 含 `dataset/videos/**` 456 文件 / 1,745,653,581 B、`.cache/dataset_work/conversion/challenge_videos/**` 13 文件 / 2,399,829 B、活动 `dataset/metadata/{versions,statistics,checksums}.json` 与 `dataset/README.md` 原件、非 web 活动源码/构建/测试/文档/脚本原件及 4 个本地活动 overlay。
  - `MANIFEST.json`（SHA-256 `437adc55f666f8b3caee84f582257d63abfea033ddf1264d094df4bd4bfb0fe4`）、`MANIFEST.csv`、`SHA256SUMS.txt`、`RESTORE.md`、`ARCHIVE_VERIFY.json`（SHA-256 `23e7682dc373799c17685090eb2256d0b9bbbe79300d0ba99505212ff37f1202`）、`ARCHIVE_SNAPSHOT_READY.json`（`verified=true`，2026-12-19T20:04:04+08:00）。
  - 逐文件 SHA/大小校验 **619/619 匹配**，`mismatches=[]`、`archive_mismatches=0`、`source_mismatches=0`；`MANIFEST.csv` 与 `SHA256SUMS.txt` 自检通过；抽样恢复 **12/12 通过**（覆盖混合源码、纯视频源码、构建、测试、文档、本地 overlay、annotations、clip mp4、license evidence、metadata 原件、cache_video），临时恢复目录已清理。
- Web 快照：`.archive/video/round10/web_snapshot/`（协作经理，独立于主侧）
  - 基线工作树中 `web/` 全部 **22 个文件 / 596,623 B**（排除 `node_modules`），按 `web/...` 相对路径保存源码/构建/测试/文档及快照时未提交改动补丁 `uncommitted.patch`（9,459 B）。
  - `manifest.json`、`SHA256SUMS.txt`、`RESTORE.md`、`ARCHIVE_VERIFY.json`（`verified=true`、`mismatches=[]`）。
- 恢复方法：默认**不自动恢复**；先停止本机服务/worker 并备份当前活动状态，按各子快照 `RESTORE.md` 与 `manifest/SHA256SUMS` 逐相对路径复制并核对 SHA。仅恢复视频素材时保持活动代码为纯图片版本并恢复 `dataset/videos` 即可；若整体回到 Round10 前状态，需同时恢复活动 `dataset/metadata` 原件与对应代码/文档（归档保留原件字节），随后运行 `scripts.verify_r5_assets`、`tests/run_regression.py` 及相关测试。归档不是活动运行时依赖。

## 2. 数据集迁移（可逆退役，非视频资产零变化）

- 活动 `dataset/videos` 已移除（456 文件 / 1,745,653,581 B，现状不存在）；活动 `.cache/dataset_work/conversion/challenge_videos` 已移除（13 文件 / 2,399,829 B，现状不存在）。移除前归档副本与活动原件逐文件 SHA 复核 **456/456、13/13、metadata 4/4** 匹配。
- 活动 `dataset/` 根仅 `README.md` + `originals/`、`goggles/`、`faces/`、`challenge/`、`metadata/`（物理 3,420 文件）。
- 活动 metadata 以 `video_retirement`/`retired_videos` 记录可逆退役与归档路径；修订 4 文件 SHA-256：
  - `dataset/README.md`：`e529c9fa37e648510fa22ef46fa64c5b2c4fdb54012e40b4f4a231f8047f7a58`
  - `dataset/metadata/versions.json`：`03fae041d1decfe46ca477379084ca8d17ce60bcddd801e1ddb90bbed50a628e`
  - `dataset/metadata/statistics.json`：`c4b4d64eaf604790f52eb83a2a04d24cef162b9decaf9c8b95181884826f8785`
  - `dataset/metadata/checksums.json`：`1d8587479e75225f5f3fc97b81e97582b1ca2a66bf9cbda95a6d630c13a4f0f2`
- 非视频资产迁移前后 **3,416/3,416 文件逐字节/哈希不变**（原 checksums 非视频 3,419/3,419 预检通过；迁移后 checksums **3,419/3,419 自洽**，videos 456 条及对应 tree_digest 移除，其余 3,416 条 exact）；新 `counts={files:3419, bytes:1374610071}`。
- 冻结快照 **49/49 原字节保留**（`metadata/versions` 41 + `metadata/frozen` 8；含 `m5_realvideo` 2 文件、`m5b_30clip` 1 文件，仅作历史追溯只读保留）。
- 数据集分类计数保持不变：originals/images 1,201；goggles 1,000；faces train 210/210、val 45/45；challenge non_human 81、eyewear 85、low_quality 15、occlusion 20。
- 权重 SHA-256 未变：`weights/face.onnx` `fd27189bfe5750a017648445700473459a6d02e7c3b0a3bfd8a54af77dd3b046`；`weights/goggles.pt` E06 seed123 `d863fb2574ab3ebdc289196de4d6259e243afe058b1c02d7ac53b653ef593bff`；`weights/reverse.pt` `18df0912d5d5037dec57cbb7f0d3f299c2b4741dc6f268f36928be3064e52626`；`weights/manifest.json` `0bead1acb17ef0007723963c75a9859cdfb05a2b0f8afe01dd566a71c7e96320`。

## 3. 代码与工具变更

### 3.1 Python 引擎 / worker（R10-W03，提交 `be55b05`）
- 删除活动 `src/video/`（`__init__.py`/`aggregation.py`/`config.py`/`engine.py`/`frame_source.py`）、`src/backend/video_service.py`、`tests/test_video_backend.py`、`tests/test_video_engine.py` 及过期字节码残留。
- `src/backend/inference_worker.py`：移除视频常量/`VIDEO_VERDICTS`、视频 Request/dataclass、`_read_video_path`、视频 op 分支、`video_application` 参数及 `handle_probe/run_video/handle_video/handle_cancel`、视频线程/取消/进度/日志；`main()` 直接构建 `DemoApplication(yolo)` 单管线。保留图片 `verdicts` 仅用于既有图片预测日志；worker 收到 `video`/`video_probe`/`video_cancel` 统一走既有 `ProtocolError("unsupported operation")` 失败关闭路径（退出码 2、无副作用）。
- `src/backend/application.py` 未改（SHA 与基线一致），`create_inference_pipeline()` 单常驻图片管线、阈值、反向排除与输出字段不变。
- 调整 `tests/test_inference_worker.py`（16 项）与 `tests/test_r7_service_runtime.py`（4 项），覆盖纯图片 predict/metadata、单管线一次创建/懒加载、串行主线程、错误保持服务可用、拒绝已移除视频 op、无视频临时文件/线程回归。

### 3.2 Node 服务端（R10-W02，提交 `cb58be2`）
- 删除 `server/src/video-tasks.ts`、`server/dist/src/video-tasks.js`；移除 `server/src/{application,protocol,http,inference-worker,main}.ts` 中视频任务表、视频接口/路由/静态白名单/能力字段/协议消息与 worker 视频 op 发送；`server/package.json` 未改。
- 新 API 契约：
  - `GET /api/models` 顶层键严格为 `models`、`max_upload_bytes`、`server_preview`，**无 `video` 字段**；模型一项 `yolo_two_stage`（`course1000-e06-seed123-demo` / `course1000_v1_20261219` / `cpu` / `standby→loaded`），无本机路径泄漏。
  - `POST /api/video*`、`DELETE /api/video*` 返回 `404 {"error":"接口不存在。"}`；`GET /api/video*` 返回通用 `404 {"error":"页面不存在。"}`；不接收上传、不建 `goggles-video-*` 临时目录、不占 `/api/queue`。
  - `/video-logic.js` 从静态白名单移除，返回 404；其余 9 个允许静态资源及安全头/CSP 不变。
  - Worker 协议仅发送 `metadata`/`predict`，仅处理 `ready`/`metadata_result`/`result`/`error`。
- 保留共享图片能力：队列 100 / 128 MiB / 60s、上传 8 MiB / 15s、`readBody` 上界、`MAX_REJECT_DRAIN_BYTES=101 MiB` 通用慢上传 drain、错误文案、安全隔离/背压测试；新增视频路由 404、无队列占用/无写盘、模型无 video 字段、未知 worker op 拒绝且服务继续等回归。`npm --prefix server test` **34/34 pass**（http 20 + worker 14）。

### 3.3 纯图片压测与资产校验（R10-W05，提交 `71eefa4`）
- `server/tools/r7_loadtest/loadtest_r7.py` 与 `README.md`：移除 `watch`/`mixed`/`cancel` 视频场景、视频请求/轮询/取消、`--video`/`--mixed-*` 参数、`video_fixture`/`video_capabilities`/`/video-logic.js`/`video-tasks.ts` 哈希与 `goggles-video-*` 例外；CLI choices 仅 `{all,sessions,images}`（`watch` 现由 argparse 拒绝，exit 2）。保留真实模型/真实服务入口/100 张 val 夹具/隔离与 PID/端口/临时目录清理/安全阈值，仍走 `node server/dist/src/main.js --server-preview --device cpu` + 常驻 Python worker。
- `scripts/verify_r5_assets.py` 升至 v1.2：活动根仅允许 `README.md + originals/goggles/faces/challenge/metadata`；强制 `dataset/videos` 与专属缓存不存在、README/metadata 不含活动 video 条目、必须存在 `video_retirement`/`retired_videos` 退役记录；存在归档时校验 manifest/verify 的 SHA 与可读性；校验 `metadata/versions/m5_realvideo`、`metadata/versions/m5b_30clip` 冻结快照逐文件 SHA/字节；移除 `videos/annotations.json` 活动要求，原有权重/数据/冻结快照/配置/Git 校验未弱化。
- `tests/test_verify_r5_assets.py` 增加退役元数据、活动 videos 拒绝、归档 manifest 校验回归；`tests/test_dataset_layout.py` 无 videos 依赖保持未改。针对性测试 **24 tests OK**（verify 19 + layout 5）。

### 3.4 前端纯图片单窗口（协作经理，提交 `3c6b37f`，主侧未触碰 `web/`）
- 仅提交 `web/` 9 条路径（源码/构建/测试/README，含删除 `video-logic.ts`、`dist/video-logic.js`、`video-logic.test.js`）：单一图片上传窗口/唯一 `#file` 接受 JPG/JPEG/PNG/BMP/WebP；选择与拖拽视频或其他非图片均拒绝并保留原图/显示可恢复提示，多文件拖拽拒绝；移除旧媒体 UI/状态/事件/API/类型/选择器/构建残留/视频专项测试；保留图片预览/显式提交/队列/503/429/超时/断连/替换保留原图/清空与 `pagehide` ObjectURL 释放+DOM 重置/键盘选图/390 与 320 窄屏；活动源码不请求 `/api/video`、`/video-logic.js`，不依赖 `models[].video`。
- `npm --prefix web run check` exit 0；`npm --prefix web test` **19/19 pass**（app-behavior 13 + model-status 6）。

### 3.5 文档与历史注记（R10-W04 + 主经理补 `weights/README.md`，提交 `ea30bc7`）
- 现行文档 `README.md`、`configs/README.md`、`deploy/README.md`、`server/README.md`、`docs/round7-demo-guide.md` 改为纯图片/前后端口径，移除活动视频命令、视频队列、抽帧、压测 `watch|mixed|cancel`、`/api/video`、`/video-logic.js` 与 `/api/models` 视频能力字段说明，标明归档位置与拒绝行为。
- `AGENTS.md`、`docs/agent_development_standard.md` 顶部/相关条款补充 Round10 注记：P1 应用仅图片、视频已归档退役、dataset 根移除 videos；保留规范 v1.0 与历史条款。
- 历史/发布文档（8 个 `docs/reports/*.md`、3 个 `docs/plans/*.md`、`docs/releases/demo-2026-12-19-course1000-e06-seed123.md`）仅加一行 Round10 退役注记，原始事实/指标/SHA/结论未改；`weights/README.md` 单常驻管线行移除“视频”活动表述并注明归档。
- 检查：19 个 W04 文件 UTF-8 严格解码、无 U+FFFD/NUL；94 个本地相对链接缺失 0；`git diff --check` exit 0（仅 LF/CRLF 提示）。`weights/manifest.json` 与历史报告脚本模板未改以保持 SHA/历史口径。

## 4. 最终验收证据（整合后真实运行）

| 检查 | 结果 | 证据 |
|---|---|---|
| 完整 Python 回归（最终工作树） | **exit 0，Ran 284 tests，OK**（50.431s） | `.cache/dataset_work/temporary/r10_coord/lead/R10-lead/python_regression_final_postcommit.log` |
| 资产校验 `scripts.verify_r5_assets --root .` | **exit 0，overall_status=pass，9/9 checks pass，issues 0，warnings 0，tool_version 1.2**；checksums 3419/3419；video_retirement ok、archive_present=true、archive_manifest_verified=true；冻结视频快照 3/3 | W05 `R10-W05/real_verify_summary.json`、`real_verify_stdout.json`；主经理最终运行 `R10-lead/verify_r5_assets_final.log`（exit0） |
| 主经理杂项终验脚本 `final_verify_r10.py` | **exit 0**：权重 4 SHA 一致；dataset 计数一致；活动 videos 不存在、退役记录存在、冻结视频快照 SHA 一致；归档 619 项 manifest SHA 与逐项内容一致、web 归档 `verified=true`；真实 server 冒烟 `ok=true`、残留 worker 0 | `R10-lead/final_verify_r10.json`、`final_verify_r10.log` |
| Server 类型检查/测试 | `npm --prefix server run check` exit 0；`npm --prefix server test` **34/34 pass，0 fail**（约 18.4s；http 20 + worker 14） | `R10-lead/server_check.log`、`server_test.log`；W02 `R10-W02/{check,test}.log` |
| Web 类型检查/测试 | `npm --prefix web run check` exit 0；`npm --prefix web test` **19/19 pass，0 fail** | `R10-lead/web_check.log`、`web_test.log`；W04/协作证据 |
| 真实 CPU 默认 E06 CLI 图片 / 视频拒绝 | `python -m scripts.predict --image input/01.jpg --weights weights/goggles.pt --device cpu` exit 0（`wearing_goggles`，E06/face SHA 匹配，CPU）；`predict --image <mp4>` exit 2（“图片无法读取，请使用完整、尺寸合适的静态图片。”） | 主经理实测；`R10-lead/final_verify_r10.json`（`cli_image_exit=0`、`cli_video_file_exit=2`） |
| 真实服务 HTTP 冒烟（新 server dist） | `/api/models` 200 顶层仅 `models/max_upload_bytes/server_preview`、无 `video`、无路径；9 静态资源 200，`/video-logic.js` 与 `/video-logic.ts` 404；`GET/POST/DELETE /api/video*` 全部 404（drain 无写盘/无队列占用）；`/api/predict` 真实图片 200 `wearing_goggles`（0.9027，elapsed 9.49s，E06/face SHA 匹配）；视频字节上传 `/api/predict` 422 图片不可读 | `R10-lead/final_verify_r10.json`、`final_verify_r10.log`；W02 `server/test/http.test.ts` |
| 真实 Chrome 159 纯图片集成复跑（新 server dist，协作经理） | **68/68 PASS，0 FAIL，0 FATAL**；`/api/models` 直接与页面顶层键 `[max_upload_bytes, models, server_preview]`，`apiModelsHasRetiredCapabilityField=false`；真实 01/02/03.jpg 推理；视频选择/拖拽/多文件拒绝且保留原图、未发 POST；503 拦截重试恢复、损坏图/不支持格式可恢复；清空/pagehide 释放 URL+DOM 重置；390x844/320x568 无横向溢出；无 `/api/video`/`/video-logic.js` 请求/DOM/文本残留；清理后端口/进程 0、profile 移除。另快照前旧 dist 复跑 **64/64 PASS** 佐证页面不依赖后端 video 字段 | `.cache/dataset_work/validation/r10_web/chrome_run_20261219202135/browser_report.json`、`checks.json`、15 张截图；旧 dist `.cache/dataset_work/validation/r10_web/chrome_run_20261219200410/browser_report.json` |
| 真实模型纯图片压测（新 server dist，端口 8799，`loadtest_r7.py --scenario all`） | exit 0。`sessions`：100 会话×10 请求=**1000/1000 成功、0 失败**、1.097s、911.8 req/s，覆盖 9 静态路径+`/api/models`，全 200。`images`：**1/1、10/10、25/25、50/50、75/75、100/100 全部 success、0 失败/503/超时**；100 级冷加载 5.30s、排空 14.367s、吞吐 6.96 张/s、暖态端到端 P50 7.211s/P95 13.373s、推理 elapsed P50 119.3ms/P95 162.8ms、Node+worker RSS 峰值 963.1MB、child PID 集合恒定、隔离 0 错配、恢复探针 200、端口关闭、残留进程 0、临时目录仅既有 `torchinductor_hao11` | `.cache/dataset_work/temporary/r10_coord/lead/R10-lead/loadtest_all/`、`loadtest_all.log` |
| 遗留活动视频扫描 | `server/src`、`server/dist/src`、`src/backend` 零 video 匹配；`web/src|dist` 仅拒绝视频选择/拖拽的纯图片校验与提示；`tests/test_inference_worker.py` 仅“已移除视频操作拒绝”回归；`scripts/verify_r5_assets.py` 仅退役校验逻辑；文档命中均为归档/退役/404/历史注记说明；`src/video`、`src/backend/video_service.py`、`server/src/video-tasks.ts`、`server/dist/src/video-tasks.js`、`dataset/videos`、活动 `challenge_videos` 均不存在 | W02/W03/W05 REPORT、主经理 grep 复核 |
| `git diff --check` / 工作树 | 各阶段暂存 `diff --cached --check` exit 0；最终工作树 tracked clean（本机忽略日志/归档/缓存不在 Git） | Git 记录 |

补充压测观察：100 图排空 14.367s 为共享主机本轮实测（全部成功、无拒绝/超时）；Round8 同权重旧版双场景实测 11.882s 仅作历史参考，本轮未改模型/图片准入/线程配置，不作为性能回退或提升结论；模型吞吐仍以 CPU 2 线程 + 单 worker 串行处理为准。

## 5. Git 与交付物

- 分支 `main`，基线 `34ebb2fac5c8111e241a38b54060539893f1c8fc`；按阶段串行提交并逐次 `git push origin main` 后核对 `origin/main` 与本地 HEAD 一致：
  1. `3c6b37fb6153e3dff734de9e1790a9144f27cbb3` — `feat(round10): retire video module and make web pure image`（协作经理，仅 `web/` 9 路径）
  2. `be55b053ab8a81595a24163f42448f7178b6f5dc` — `refactor(round10): remove Python video engine and worker video ops`（W03）
  3. `cb58be2c7c42fe02a016c234d15ecf63f0341b1a` — `refactor(round10): remove Node video API and worker protocol`（W02）
  4. `71eefa4645ca6ae889eb6c19450a3171580a1214` — `test(round10): adapt asset verifier and loadtest to pure-image dataset`（W05）
  5. `ea30bc7e44a974e9f8d5d5a13e36286eee09680c` — `docs(round10): rewrite active docs for pure image and mark video history retired`（W04 + `weights/README.md`）
  6. 本报告文档提交（`docs/reports/round10-video-retirement.md`）随后单独提交/推送，最终哈希与远端核对记录在 `AGENT_HANDOFF.md` 与本机日志。
- 未提交/保持本机忽略：`.archive/video/round10/**`、`dataset/**`（含迁移后 metadata 与移除记录）、真实权重、`results/`、逐图证据、`.cache/**`、`configs/local.yaml`、`AGENT_HANDOFF.md`、`docs/change_logs/**`。未强推；未改既有未提交用户配置或历史归档。
- 回滚/恢复：归档按 §1 的 `RESTORE.md` 手动可恢复；代码回退使用 Git 历史对应提交（或 rev 回退组合）；分类/face/reverse 权重未变，无需权重回滚。本机日志：`docs/change_logs/2026-12-19-16-round10-video-retirement.md` 与索引。

## 6. 限制与如实披露

- 本轮未训练、未新采集/外采、未远程部署、未做新的独立盲测；视频相关指标仅作为历史事实保留在历史报告/冻结快照中，不再作为活动验收入口。归档为**本机可恢复归档**且 Git 忽略，需随项目本机副本一并保留；归档不是运行依赖。
- 冻结快照/历史文档中仍保留视频字样与旧指标（仅追溯，已加退役注记）；`dataset/metadata/versions/m5_realvideo`、`m5b_30clip` 冻结文件原字节保留；`weights/manifest.json` 含历史视频回归字段因 SHA 冻结未改；历史报告脚本模板中个别历史视频常量为历史报告语义，不构成活动入口。活动入口、API、worker 协议、构建、静态资源、CLI/压测均无视频执行路径。
- 已知既有运行/模型限制不变：无新盲测；E06 为演示选择非生产门槛达标（val 136/150=90.67%，历史 test 117/150=78.00% 已访问）；非真人 holdout、透明/深色/推额/遮挡等仍为已知局限；仅本机回环、单 worker 串行。详见历史报告与 `docs/round7-demo-guide.md`。
- 主经理未触碰 `web/` 与 `web_snapshot/`；前端归档与改造由协作经理按其窗口独立完成并复核。本报告与根交接/日志由主经理统一整理。
