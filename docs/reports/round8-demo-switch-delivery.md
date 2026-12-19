# Round 8 交付报告：演示默认分类器切换为 course1000 E06 seed123（2026-12-19 北京时间）

> Round10 退役注记（2026-12-19 北京时间）：视频模块已按用户决定彻底下线并归档至 `.archive/video/round10/`；本文保留当时历史事实与数据，不再作为现行操作/入口。

- 任务范围：按用户最新明确要求真正用上 course1000，将本机演示默认佩戴主分类器切换为 course1000 训练的最佳单模型 **E06 seed123**；核对训练来源与 SHA，验证图片/视频/CLI/Web 实际加载一致，保持单常驻、不集成、禁止静默回退，保留原 course300 离线回滚与正式生产记录，不远程部署，明确区分演示选择与生产门槛，披露历史 test 与风险，不调参/不重训/不新采集，并完成真实入口运行验证、val 与 100 图本机压测、回归、文档与 Git 提交推送。
- 规范：`docs/agent_development_standard.md` v1.0、`AGENTS.md`、根 `AGENT_HANDOFF.md`；基线 `main` = `94a6f00c6a0fb3b566566ffb122988430bde3b0c`（开工工作树 clean）。
- 分工/资源：主经理直接完成核心切换、验证与 Git；按需派 2 个只读工作者（`R8-01` 训练来源与 SHA 独立核对、`R8-02` 活跃引用清点与更新清单，均完成、在途 0，写 `.cache/dataset_work/temporary/r8_coord/lead/R8-{01,02}/`）。仅本机 CPU；未训练/未调参/未新采集/未使用 GPU/未联网/未远程部署/未删回滚资产。
- 交付结论：**演示默认已切换为 `course1000-e06-seed123-demo`（训练集 `course1000_v1_20261219`，`weights/goggles.pt` SHA `d863fb25…`），仅作本机演示选择、明确非生产门槛达标；正式生产记录仍为 `course300-20261216` 未改写，原 course300 分类权重离线保留作回滚；默认入口固定 SHA fail-closed、无静默回退。** 最终代码 val150 136/150=90.67% 与历史 E06 逐项一致；真实入口（pipeline/CLI/服务图片+视频/Chrome Web）实际加载均为新 SHA/版本，Web 与 API 一致；100 图本机压测 100/100 成功、排空 11.882s；全量回归 306 OK、server 47 pass、web 24 pass、verify_r5_assets pass。**真实视频风险：clip05 仍 `wearing_throughout`，clip01 在 E06 下由 Round 7 的 `wearing_throughout` 变为 `unable_to_determine`（覆盖 73.16%、有效时段佩戴率 100%、long_unable_segment 2.8s，Chrome 2 线程与默认 watch 均复现）；需按指南预热实际片段并如实披露。**

## 1. 演示模型、SHA 与来源核对

| 角色 | 活跃标准路径 | SHA-256 | 字节 | 说明 |
| --- | --- | --- | ---: | --- |
| 人脸定位 | `weights/face.onnx` | `fd27189bfe5750a017648445700473459a6d02e7c3b0a3bfd8a54af77dd3b046` | 12139175 | 沿用现役，未变 |
| 演示佩戴分类（默认） | `weights/goggles.pt` | `d863fb2574ab3ebdc289196de4d6259e243afe058b1c02d7ac53b653ef593bff` | 3189378 | **course1000 训练 E06 seed123 best.pt 同字节副本** |
| 普通眼镜反向排除 | `weights/reverse.pt` | `18df0912d5d5037dec57cbb7f0d3f299c2b4741dc6f268f36928be3064e52626` | 3202337 | 沿用现役，未变 |

- 来源权重原位保留：`results/course1000_e06_seed123/formal/weights/best.pt`（SHA `d863fb2574ab3ebdc289196de4d6259e243afe058b1c02d7ac53b653ef593bff`，3,189,378 字节）；切换前 `weights/goggles.pt` 为 course300 `23f84b58…`，现与 `.archive/weights/offline/goggles-yolo11n-cls-course300.pt` 同字节离线保留（`lead/R8-lead/weights_switch.txt`）。
- **训练来源独立核对（R8-01，`lead/R8-01/REPORT.md`）**：
  - 实验 `course1000_e06_seed123`：`run.json`/`config_snapshot.yaml`/`formal/args.yaml`/`formal/verified.json`；基础配置 `configs/experiments/course1000/e04_hard_negative.yaml`，种子配置 `configs/experiments/course1000/e06_seed123.yaml`。
  - 数据：冻结 `course1000_v1_20261219`（训练时历史设备路径 `dataset/processed/course1000_v1_20261219_yolo`）；冻结 manifest SHA `fc0593b75bf6f26d5b42e60e2c49bb7f7ed4d68e9ccc1eca63d163307e30779a` 已核实存在（`dataset/metadata/frozen/course1000_v1_20261219/manifest.json` 与 versions 副本 2,295,015 B、SHA 匹配，并被 checksums/versions/freeze_record 记录；当前活动布局为 `dataset/goggles`）。
  - 配方：`crop_geometry=production`、`augment.mode=none`、`hard_negative.mode=e01_train_misclassification_oversample_v1`（train-only，实际 7 样本/8 副本）、`seed=123`、`epochs=50`、`batch=8`、初始权重 `results/ppe-yolo-two-stage-20261208/yolo11n-cls.pt`（实测 SHA `c62d41bf9625777760018bf914d2e6cd472420ccd01706d97a61cb6c82502bd7`，5,790,624 B）；train 688 裁片、val 148 裁片；训练记录 GPU/评估 CPU，未改变权重/阈值/门控/反向规则。
  - SHA 一致性：`formal/verified.json` 的 `checkpoint_sha256`、`best_candidate.json` 的 `weights_sha256`/`weights_files.best`、`eval_val_final_code/metrics.json` 与 `eval_test/metrics.json` 的 `weights_sha256` 全部等于 `d863fb25…`；`weights/goggles.pt` 切换后实测同 SHA/字节。
- 演示运行标识：`model_version=course1000-e06-seed123-demo`、`training_dataset=course1000_v1_20261219`、`device=cpu`、`status=standby→loaded`；`weights/manifest.json` SHA `0bead1acb17ef0007723963c75a9859cdfb05a2b0f8afe01dd566a71c7e96320`（`release.id=course1000-e06-seed123-demo`、`status=demo_selection_not_production`、三条活跃权重 `role=demo`、`offline_evidence` 含 `rollback`/`previous_default_classifier`/`demo_selection_provenance`、`compatibility`）。

## 2. 单一演示配置、禁止静默回退与回滚

- **演示权重目录**：`weights/` 仍仅 `face.onnx`、`goggles.pt`（E06）、`reverse.pt`、`manifest.json`、`README.md`、`.gitkeep`；真实权重不入 Git。
- **无静默回退/静默替换**：`src/inference/weights_manifest.py` 固定 `CLASSIFIER_SHA=d863fb25…`、`FACE_SHA`/`REVERSE_SHA` 不变，活跃 `role=demo`，分类条目 version/training_dataset 必须等于 `course1000-e06-seed123-demo`/`course1000_v1_20261219`；`create_inference_pipeline("cpu")` 默认走 manifest 校验，`weights/goggles.pt` 缺失/漂移立即 `ValueError`，不会退回 course300 或 2026-12-09 回滚权重；离线/回滚摘要 `runtime_info()` 返回 `unregistered`。`scripts/verify_r5_assets.py` 增强校验（E06 来源结果与 `weights/goggles.pt` 唯一活跃副本、`weights/` 无重复候选副本、正式生产记录保留、离线 course300 与 2026-12-09 文件 SHA 等）。
- **旧 classifier 别名不再映射**：`weights/goggles-yolo11n-cls-course300.pt` 已从 `LEGACY_WEIGHT_ALIASES`/`MANIFEST_LEGACY_ALIASES` 移除，不再静默解析到新 E06；显式传入该旧路径（文件不在 `weights/`）会按文件缺失失败（`tests/test_goggles_yolo.py` 新增断言）。face/reverse 同字节旧别名（`weights/yolov8n-face.onnx`、`weights/goggles-reverse-type.pt`）仍映射标准名。
- **保留原 course300 离线回滚与正式生产记录**：course300 分类权重 `23f84b58…`（3,189,378 B）离线在 `.archive/weights/offline/goggles-yolo11n-cls-course300.pt`；2026-12-09 回滚分类 `2488feb3…645`（3,199,713 B）离线在 `.archive/weights/offline/goggles-yolo11n-cls-reverse-v1.pt`；`docs/releases/production-2026-12-16.md` 保持原样（verify 校验仍含 face/reverse/course300 分类 SHA）；新增演示选择记录 `docs/releases/demo-2026-12-19-course1000-e06-seed123.md`，明确区分演示选择与生产门槛，未改正式生产记录。
- **回滚方式**：
  1. 演示回退 course300：停止服务/worker → 备份当前 `weights/goggles.pt`/manifest → 复制 `.archive/weights/offline/goggles-yolo11n-cls-course300.pt` 为 `weights/goggles.pt` 并核对 SHA `23f84b58…`（3,189,378 B）→ 回退 manifest 分类条目与 `weights_manifest.py` 的 `CLASSIFIER_SHA`/版本信息（或 `git revert eccd7c5` 后仅恢复分类权重文件）→ 运行 `verify_r5_assets`、回归与真实入口校验，确认 `/api/models` 显示 `course300-20261216`。
  2. 回退 2026-12-09 分类权重：停止服务/worker，按授权与 `docs/releases/production-2026-12-09.md` 显式复制并核对 SHA `2488feb3…645` 后切换回归，不自动触发。
  3. 历史 E00 等配置复现：显式从 `.archive/weights/offline/` 恢复 `weights/goggles-yolo11n-cls-course300.pt` 或传显式路径，不能依赖旧名映射到 E06；详见 `weights/README.md`。
- **单常驻/不集成**：全服务仍 1 Node + 1 Python worker + 1 `SerializedPipeline`，图片/视频共用、懒加载后常驻；无 S2/多模型/模型选择 UI；`--local-config` 仍 `require_release=True` 拒绝 experiment/自定义/旧 classifier 别名权重；阈值/有效性门控/反向规则/输出字段/默认 CPU/线程配置不变。server/web 源码逻辑无需改动（web 安全 token 正则接受新版本/训练集；仅同步文档与测试示例）。

## 3. 生产门槛区分与风险披露（仅演示选择）

- **演示选择（非生产达标）**：E06 seed123 满足用户“演示默认使用 course1000 最佳单模型”的要求；**不满足正式生产门槛**：val 佩戴精确率 92.73% < 95%、佩戴召回 83.61% < 90%；非真人拒识未达 95%（无新的非真人独立验收）；无新独立盲测/历史 test 已访问。本轮未调参、未重训、未新采集、未用 test/holdout 调优。
- **val 150（历史已访问选型集，非新盲测，CPU/原图/reverse ON）**：既有最终代码记录与本次最终代码复验均为正确 **136/150=90.67%**、覆盖 **148/150=98.67%**、佩戴精确率 **51/55=92.73%**、佩戴召回 **51/61=83.61%**、佩戴 F1 **0.87931**、未佩戴误报 **4/89=4.49%**；TP51/FP4/FN10/TN85；reasons `yolo_classified` 145、`ordinary_eyewear_veto` 3、`yolo_low_confidence` 2；`face_box` 返回 150/150（仅定位服务计数，无人工头框不计算 IoU）。本次最终代码复验与历史逐样本：label/reason 差异 0、face_box 差异 0、概率最大绝对差 5e-7；metrics/原因/混淆完全一致（`lead/R8-lead/e06_val_verify.json`）。
- **历史 test 150（仅披露，不作为新盲测/发布依据）**：既有记录正确 **117/150=78.00%**、覆盖 **133/150=88.67%**、佩戴精确率 **46/55=83.64%**、佩戴召回 **46/66=69.70%**、未佩戴误报 **9/84=10.71%**、F1 0.7603；3 张 >8MiB `input_rejected`（均 wearing）仍计入 150 分母（可解码 147 口径 117/147=79.59%）；历史已访问（含并发访问记录），非新盲测，未用于本轮调参/选模。
- **真实入口/模型风险**：
  - 透明/浅色、深色焊接镜、推额、面屏/太阳镜、遮挡/侧脸及非真人（玩偶/插画等）仍为已知模型局限；非真人拒识/真人 holdout 覆盖沿用 Round 6 风险（非真人总 70/80=87.50%、holdout 23/32=71.88%）。
  - **真实视频退化**：Round 8 默认 E06 下，真实短视频 `clip05`（9.88s/50 帧）仍为 `wearing_throughout`（约 43.1s）；但 `clip01`（10.43s/53 帧）返回 `unable_to_determine / long_unable_segment`（有效时段 7.633s 全 wearing、覆盖 73.16%、最长 unable 2.8s），Round 7 course300 为 `wearing_throughout`。Chrome 验收（2 线程）与默认 watch 均复现。该差异属模型召回/置信边界行为，已如实记录；演示前须用实际片段预热试跑并优先使用已通过片段，不硬编码/不调阈值/不伪造结果。
  - 无新独立盲测；演示选择不构成生产放行依据；正式生产仍为 course300-20261216。

## 4. 真实入口、val 与 100 图本机压测验证（全部真实模型 CPU）

- **默认 pipeline**：`create_inference_pipeline("cpu")` → `runtime_info` standby/loaded 均为 `{course1000-e06-seed123-demo, course1000_v1_20261219, cpu}`；`classifier_digest=d863fb25…`、face `fd27189b…`、reverse `reverse.pt`；旧 classifier 路径 `classify_weight_path` 返回 None、显式调用按文件缺失失败；离线摘要 `classifier_metadata(23f84b58…)` 返回 `unregistered`。
- **CLI**：`.venv\Scripts\python.exe -B -X utf8 -m scripts.predict --image dataset\goggles\val\wearing\0022fa3f…jpg --device cpu` exit 0：`wearing_goggles / yolo_classified`，probabilities wearing 0.902660 / not_wearing 0.097340，`weights_sha256=d863fb25…`、`face_weights_sha256=fd27189b…`、`device=cpu`、elapsed 5,231.2ms（冷启动）；日志 `lead/R8-lead/cli_predict.log`。
- **最终代码 CPU val150**（真实 `create_inference_pipeline("cpu")`，150 张真实 val 原图，include_face_box=True）：`metrics` 与历史 E06 完全一致（136/150=90.67%、覆盖 148/150、P 51/55=92.73%、R 51/61=83.61%、F1 0.87931、FP 4/89=4.49%、reasons 145/3/2）；150/150 `source_sha256` 对应历史行，label/reason/face_box 0 差异、概率最大差 5e-7；全部 device=cpu、weights_sha 均为 `d863fb25…`；耗时 mean 130.31ms/P50 103.53ms（共享机，cv2 8/torch 8）；证据 `lead/R8-lead/e06_val_verify.json`、`e06_val_rows.json`、`e06_val_verify.log`。
- **真实服务入口 `watch`（loadtest_r7.py，端口 8798，`node server/dist/src/main.js --server-preview --device cpu`，真实 worker）**：`/api/models` 初始 `version=course1000-e06-seed123-demo, training_dataset=course1000_v1_20261219, device=cpu, status=standby`、无路径，页面前 10 静态资源成功；真实图片 HTTP 200 `wearing_goggles/yolo_classified`、`weights_sha256=d863fb25…`、`face_weights_sha256=fd27189b…`、`device=cpu`、wall 5,258.1ms（冷加载）、状态转 loaded；真实 `clip05` 上传 202、任务 succeeded `wearing_throughout`、processing 43,105.7ms、总墙钟 49.46s；RSS 峰值 1,271.7MB、单 worker 进程集合恒定、停止后端口/进程/临时目录无残留。证据 `lead/R8-lead/loadtest_watch/watch/summary.json`、`loadtest_watch.log`。
- **真实 Chrome Web 复验（复用 Round 7 E06 脚本并把期望版本改为新演示标识；端口 8797/9224，真实可见 Chrome，2 线程限）**：**119/121 PASS，0 FATAL**；运行信息四项在页面/API 一致为 `course1000-e06-seed123-demo / course1000_v1_20261219 / CPU / 待加载→已加载`，真实图片结果/分数/耗时/尺寸与 API 一致，无模型选择 UI/S2、无路径泄露、console/network/HTTP 错误 0、空闲无轮询放大、视频取消成功、停止后端口 8797/9224/自有 node/worker/chrome/临时根零残留、运行期间源码/构建哈希稳定。**2 项 FAIL 仅为测试预期 `clip01` 应为 `wearing_throughout`，实际 E06 返回 `unable_to_determine`，页面与 API 一致显示“无法判断”（属上节模型行为差异，非 UI/加载不一致）**；证据 `lead/R8-lead/chrome_run/{browser_report.json,checks.json,run.log}`、`chrome_run.log`。
- **100 图本机压测（loadtest_r7.py `--scenario images --levels 1,10,25,50,75,100`，端口 8798，真实 val 100 张不同原图、真实模型、每级新服务+预热+750ms 队列轮询+恢复探针）**：
  - 各级 **1/1、10/10、25/25、50/50、75/75、100/100 全部成功**，0 个 503/超时/错误；100 级标签 52 wearing/46 not_wearing/2 unable，reasons 96 classified/2 veto/2 low_confidence，device 全 cpu，结果隔离 0 错配，恢复探针与清理通过。
  - 排空时间 0.127 / 1.055 / 2.753 / 6.112 / 9.612 / **11.882 s**；成功吞吐 7.85 / 9.48 / 9.08 / 8.18 / 7.80 / **8.42 张/s**；100 级端到端暖态 P50 **5.978 s** / P95 **11.334 s** / max 11.829 s / mean 6.059 s；推理 `elapsed_ms` P50 **98.2 ms** / P95 **129.34 ms** / max 600.4 ms / mean 104.94 ms；冷预热单张 ~5.2s；Node+worker RSS 峰值 795.6→**935.3 MB**，可用内存最低 4096 MB；每级 ready 日志 1 次、无 worker 退出、worker 子进程 PID 集合恒定 1 套。
  - 与 Round 7 course300 历史压测（100 级排空 9.702s、P50 4.798s/P95 8.765s、吞吐 10.31 张/s、RSS 956.7MB）相比，E06 端到端约慢 ~2s/尾延迟约 +2.6s（推理均值 104.94ms vs 84.44ms，共享机波动），100/100 仍全部成功且内存略低；不承诺 100 人实时提交/视频并发。证据 `lead/R8-lead/loadtest_images/images_*/summary.json`、`loadtest_images.log`。
- **回归/资产校验**（日志 `lead/R8-lead/final/`）：
  - `.venv\Scripts\python.exe -B -X utf8 tests/run_regression.py` → **exit 0，Ran 306 tests in 47.376s，OK**。
  - `server npm test` → **exit 0，47 tests / 47 pass / 0 fail**；`web npm test` → **exit 0，24 tests / 24 pass / 0 fail**。
  - `.venv\Scripts\python.exe -B -X utf8 -m scripts.verify_r5_assets --root .` → **exit 0，overall_status=pass，9/9 checks，issues=0，warnings=0**（含 E06 唯一活跃副本、正式生产记录保留、离线 course300 回滚 SHA、2026-12-09 回滚、CHECKSUMS、weights 目录允许列表）。
  - `git diff --check` exit 0（仅 LF/CRLF 提示）；权重 SHA/旧别名拒绝/默认 fail-closed/旧归档测试通过。

## 5. 变更文件与 Git

- 阶段提交：`eccd7c5`（`eccd7c553523d36c21e54faa86f2875fd6ec9443`）— `feat: switch demo default classifier to course1000 E06 seed123`（24 文件：manifest/weights README/权重标识源文件、weights_manifest/verify_r5_assets/相关脚本、活跃文档 README/configs/guide/server/deploy/web、演示选择记录 `docs/releases/demo-2026-12-19-course1000-e06-seed123.md`、更新测试夹具与新增断言/负向测试）。
- 本报告 `docs/reports/round8-demo-switch-delivery.md` 作为后续文档提交并推送 `origin/main`；最终 `origin/main` HEAD 与工作树 clean 以收尾 `git ls-remote` 和 `AGENT_HANDOFF.md`/本地日志为准。未提交真实权重/数据/结果/日志/本机配置/归档；未强推。
- 本机未跟踪/忽略产物：`weights/goggles.pt`（新 E06，Git 忽略）、`.archive/weights/offline/*`（原有离线保留）、`.cache/dataset_work/temporary/r8_coord/lead/**` 证据、`docs/change_logs/2026-12-19-14-*.md` 本地日志。

## 6. 限制与后续

- 本轮仅完成用户明确要求的**本机演示默认切换**；不宣称 E06 达标生产，不自动升级正式生产/回滚权重，不修改正式生产记录。
- 未调参/未重训/未新采集/未远程部署；历史 test 已访问（117/150=78.00%）仅披露；非真人/透明镜/深色镜/推额/面屏/遮挡等已知局限仍在。
- 真实视频 clip01 在 E06 下出现 `unable_to_determine`（与 course300 不同），clip05 正常；演示前用实际候选片段预热验证并如实解释“无法判断”；如后续需要视频退化修复/生产升级，须按新预登记与独立验收流程另行授权。
- 若未来有新的本地独立验收证据并希望正式升级，需重新对照生产门槛（P≥95%、R≥90%、真人准确率≥90%、未佩戴 FP≤5%、覆盖≥95%、非真人拒识≥95%、真实视频不退化）并按发布流程处理；本轮不自动执行。

## 7. 证据索引

- 主经理：`.cache/dataset_work/temporary/r8_coord/lead.md`；`lead/R8-lead/{weights_switch.txt,e06_val_verify.json,e06_val_rows.json,e06_val_verify.log,cli_predict.log,loadtest_watch*,loadtest_images,chrome_run,chrome_run.log,final/*}`；`lead/R8-01/{REPORT.md,summary.json}`；`lead/R8-02/{REPORT.md,summary.json}`。
- 文档：`weights/manifest.json`、`weights/README.md`、`configs/README.md`、`docs/releases/demo-2026-12-19-course1000-e06-seed123.md`、`docs/round7-demo-guide.md`、根/服务/部署/前端 README。
- 历史正式记录保持：`docs/releases/production-2026-12-16.md`、`docs/releases/production-2026-12-09.md`、`docs/reports/round6-delivery.md`、`docs/reports/round7-delivery.md`、`configs/experiments/**`、`results/**`。
