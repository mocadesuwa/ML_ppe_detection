# Round 14 清洗版二分类工作集（filtered_binary_v2）模型定稿报告：E09/E10 均未达目标且不优于现役，保留 E06+R13

- 规范版本：`docs/agent_development_standard.md` v1.0（2026-12-19 北京时间）；基线 `main=2fd092c277204290b9f62c5ad13acb8cd5f7165b`（Round 13 交付完成、tracked clean）；本阶段仅新增本报告与交接/日志文档，**未修改任何运行时代码、默认权重、manifest、回滚资产、冻结数据或视频归档**。
- 预登记（冻结，未事后修改）：`.cache/dataset_work/r1416_coord/R14_PREREGISTRATION.md`（SHA-256 `890622863d26fb32f5052da9a2d67061f0a5afa6a4c7d55640e020d6c151504c`）；仅授权 E09 `r14_e09_clean_e06_recipe_s123` 与 E10 `r14_e10_clean_hardcases_s123`，E11 未预登记且**未启动**。
- 结论：**E09 与 E10 均未同时达到主目标，且均不优于现役 E06+R13 在 V2 val150 的正确数（141/150）与综合表现；按预登记停止规则保留现役 E06+R13 定稿，不切换默认权重、不执行 R8 演示切换、不调整阈值/规则、不再追加实验。** 现役默认权重前后 SHA 未变：face `fd27189bfe5750a017648445700473459a6d02e7c3b0a3bfd8a54af77dd3b046`、`weights/goggles.pt`（E06 seed123）`d863fb2574ab3ebdc289196de4d6259e243afe058b1c02d7ac53b653ef593bff`、reverse `18df0912d5d5037dec57cbb7f0d3f299c2b4741dc6f268f36928be3064e52626`、`weights/manifest.json` `0bead1acb17ef0007723963c75a9859cdfb05a2b0f8afe01dd566a71c7e96320`。
- 证据根（Git 忽略，未提交）：`.cache/dataset_work/r1416_coord/`、`.cache/dataset_work/r14/{train,crops,hardcases,eval,lead}/`、`results/r14_e09_clean_e06_recipe_s123/`、`results/r14_e10_clean_hardcases_s123/`。所有数据/权重/逐图证据/日志/截图均不入 Git。
- 约束遵守：未外采/下载/扩量；未读 `dataset/goggles/test` 或 challenge holdout；未训练 face、未恢复视频、未做多人/集成、未部署/SSH；GPU 单卡串行仅 R14-T 执行；CPU 候选评估仅 R14-E 串行执行（线程 2/1）；全项目含经理 4 人（≤8）。

## 1. 执行摘要

- 真实调用 `.cache/dataset_work/r13/filtered_binary_v2/loader.py` 校验并加载：`loaded_ids=850`（unique 850），train **700**（wearing 323 / not_wearing 377）、val **150**（wearing 61 / not_wearing 89），excluded 19 残留 **0**、replacements **19/19**、test_split_rows **0**、全部路径存在。
- 用现役 `weights/face.onnx` 与 production `eye_region_patch`/`square_pad_resize`（224）从清洗后原图/资产**重新构建**专属裁片（未复用旧冲突训练清单/旧裁片/旧困难缓存）：850 行 → **824** 张（train 678 = 302W/376N；val 146 = 59W/87N）；**无框损耗跳过 26 行**（no_face 24、multiple_faces 2；train 22 / val 4），逐行记录并如实披露。
- 两次训练共用已冻结配方：初始权重 `results/ppe-yolo-two-stage-20261208/yolo11n-cls.pt`（SHA `c62d41bf…`）、seed 123、batch 8、imgsz 224、optimizer `auto`（Ultralytics 解析为 AdamW lr 0.001667）、max 50 epochs、early stopping patience 10、deterministic、workers 2、device 0、offline augment none。两次 `--start` 前均先运行无 `--start` 预检并 exit 0（E09 52 项、E10 62 项检查）。
- **E09** `r14_e09_clean_e06_recipe_s123`（复现 E06 配方）：实际训练量 train **690**（= base 678 + E01 基线 train-only 硬负过采样 12 份：FP 副本+2/1 命中、FN 副本+1/7 命中、低 margin 3 命中；wearing 310 / not_wearing 380），val **146** 原样不变；exit **0**，**34/50** epochs 早停（best epoch 24，训练内置 val 裁片 Top-1 最高 0.92466，末轮 0.91096），训练墙钟 90.205s；候选 `formal/weights/best.pt` 3,188,354 B，SHA `7ada57f305f18d2acbadfb4520929832ec1747831cb76897284f12d5585e12ea`。
- **E10** `r14_e10_clean_hardcases_s123`：在 E09 配方基础上叠加 R14-H 冻结的 train-only 类别规则强化（不按样本 UID 硬编码、无模型置信度选样；R1 regular_glasses+not_wearing +1：计划 151 行/151 副本→实际 **150**；R2 transparent/other_goggles+wearing +1：计划 300/300→实际 **284**；R3 forehead_or_incorrect+not_wearing +2：计划 34/68→实际 **68**；合计计划 485 行/519 副本→实际物化 **502**，17 个被强化行因无 base 裁片跳过并逐行记录；uncertain 16 行与无 C 标签替代 16 行均 0 强化，val 额外副本 0），另独立叠加与 E09 相同的 E01 硬负副本 **12**（两类副本分开记录、互不重复叠加）。实际训练量 train **1192**（wearing 594 / not_wearing 598），val **146** 原样；exit **0**，**18/50** epochs 早停（best epoch 8，val 裁片 Top-1 最高 0.91096，末轮 0.84247），训练墙钟 79.744s；候选 `formal/weights/best.pt` 3,187,266 B，SHA `bee478972e4cb6e77b7a992845fa09ab438ae3c07674086ed5e85fa0e38319c5`。
- **失败披露**：E09 第一次 `--start`（attempt1）完成 34 轮早停并保存权重后，自写驱动的后置校验因 `np.asarray(cuda_tensor).cpu()` 顺序错误 exit 1；现场日志/结果完整保存并移入 `.cache/dataset_work/r14/train/quarantine_E09_driver_postcheck_failure_attempt1/`，**不计正式结果，未覆盖/混入正式输出**；修复为 `probs.data.detach().cpu().numpy()` 并排查同类调用后，重新干净预检 exit 0 并以同授权实验名新目录完成**唯一正式 attempt2**（attempt1/2 曲线除 time 列外一致）。E10 prepare 中将 `rule_definitions.categories` set 序列化为 list 仅修复记录 JSON 写出，不影响裁片内容。
- **真实 CPU 公平评估**（R14-E，唯一 CPU 重任务串行，线程 2/1，经 `create_inference_pipeline("cpu", classifier_weights=候选)`；阈值/规则严格断言为 R13 契约 `0.60/0.50/0.75`，无样本特判；候选为未注册权重 `candidate_unregistered=true`，face/reverse 仍为 R13 现役）：
  - **V2 val150 主分母**：现役基线 **141/150（94.0%）**，拒判 1，TP56/61=91.80%、P93.33%、FP4/89=4.49%；**E09 138/150（92.0%）**，拒判 3，TP59/61=96.72%、P89.39%、FP7/89=7.87%；**E10 135/150（90.0%）**，拒判 3，TP51/61=83.61%、P94.44%、FP3/89=3.37%。
  - **固定旧 147 同图**：基线 138/147（TP54、FP4/88=4.55%、拒 1）；E09 135/147（TP57、FP7/88=7.95%、拒 3）；E10 132/147（TP49、FP3/88=3.41%、拒 3）。新 val3 三组均 3/3 正确。
  - **PPT 主 20+20（诊断，非盲测）**：原照基线 13/20 拒1、E09 14/20 拒2、E10 15/20 拒2；显示版基线 14/20 拒2、E09 14/20 拒2、E10 13/20 拒3；配对 label 一致基线 18/20、E09 18/20、E10 15/20。均未达到 17/20 且拒≤1 及配对≥19/20 的诊断目标。
  - **challenge dev120（仅 dev，非盲测）**：基线 95/120、E09 91/120、E10 90/120；nonhuman48 三组均 47/48（唯一漏放 `M2-CAR-004` 不变）；human_reject21 16/17/16；human_verdict51 32/27/27；hard_true_wearing 4/9、3/9、1/9。
  - **input10（无标签仅预测成功）**：三组均 10/10 成功（2 wearing / 5 not_wearing / 3 unable）。
- **目标换算（V2 val150，分母固定）**：正确≥ceil(150×92%)=138；佩戴召回≥ceil(61×90%)=55/61；未戴 FP≤floor(89×4%)=3/89 且 P≥92%。现役：正确 PASS（141）、召回 PASS（56）、未戴 FP FAIL（4>3）、P PASS；E09：正确 PASS（138，刚好等于门槛）、召回 PASS（59）、未戴 FP FAIL（7>3）、P FAIL（89.39%）；E10：正确 **FAIL**（135<138）、召回 **FAIL**（51<55）、未戴 FP PASS（3≤3）、P PASS（94.44%）。三者 `all_main_targets_pass=false`，无候选达标。
- 逐图转移（相对现役缓存，有标签 316 行）：E09 fixed 13 / wrong 17 / label flip 32 / reason change 11（V2 val150：fixed 4 / wrong 7，净 −3 正确，FP 4→7、FN 5→2）；E10 fixed 12 / wrong 20 / flip 35 / reason change 11（V2 val150：fixed 5 / wrong 11，净 −6 正确，FP 4→3 但 FN 5→10、hard_true_wearing 4/9→1/9）。全部逐图明细见 `candidate_comparison.json`。
- 验证：`tests/run_regression.py` **Ran 286 tests OK**（exit 0，24.398s，`.cache/dataset_work/r14/lead/python_regression_r14.log`）；`scripts.verify_r5_assets --root .` **exit 0，overall_status=pass，9/9 checks，issues 0，warnings 0**（`.cache/dataset_work/r14/lead/verify_r5_assets.log`）；loader verify、裁片清单、候选权重 SHA、预检/训练/评估退出码与默认权重前后 SHA 均已核对。

## 2. 数据加载与清洗版裁片重建（真实入口与无框损耗）

- loader 真实校验/加载（只读调用 `verify()` 与 `load_rows(("train","val"))`，未调用会写文件的 CLI 入口）：loaded 850 / unique 850；train 700（323W/377N）、val 150（61W/89N）；excluded 19、residue 0、replacements expected/present 19/19、missing/overlap 空、target_complete true、deficits `{}`、fixed_old_val_ids 147、new_val_replacement_ids `R5A-SS-001/R5A-TG-002/R5B3-OG-021`、test_split_rows 0、全部路径存在；manifest SHA `8744e8c7…f224`。记录：`.cache/dataset_work/r14/train/loader_verification.json`、`loaded_ids.json`。
- base 裁片只由本次 loader 结果重建：对 850 行按 `display_path` 读取并核对 SHA，`cv2.imdecode(IMREAD_COLOR)` 解码；用 `weights/face.onnx`（`fd27189b…`）调用 production `scored_faces(training=False)`；仅当恰好检测到 1 张脸时以 `square_pad_resize(eye_region_patch(frame, box))` 生成 224×224 PNG；0 张或多张记录跳过，不伪造/不借用他图裁片，旧冲突训练清单/旧裁片/旧硬负例缓存未读取复用。
- 裁片 824/850（96.94%），跳过 26（3.06%）：train:wearing 323→302（skip 21 = no_face 19 + multiple_faces 2）、train:not_wearing 377→376（skip 1 no_face）、val:wearing 61→59（skip 2 no_face）、val:not_wearing 89→87（skip 2 no_face）；共 no_face 24 + multiple_faces 2。跳过 UID 全清单在 `.cache/dataset_work/r14/crops/base/crop_build_record.json` 的 `skipped_rows`（含 `HY4-A-hy4sup__01_navy_milling`、`HY4-F-1378`、`HY4-G-hy4official__pnnl_fentanyl_2023_bradley`、`R5A-SS-001`、`R5B3-OG-021` 等）。
- 关键 SHA：base `crop_manifest.json` `8ac90b6656d201bba6086d356202ae0dfc7927137b2dcfdd6c09ad45dd248a57`（850 行）；val 合并 SHA `14955da52e1fb9a28f3226aad0c6f6687cf32c891f0ebbbce531a6c5d35b0e06`（E09/E10 一致、未增强）。无框损耗使 E09/E10 主训练量少于逻辑清单行数，后续比较统一以相同 V2 val150 索引在真实原图上端到端评估（含定位门控），不把无框跳过算作模型提升。
- E09/E10 训练物化（仅 train 复制，val 原样）：E09 836 PNG = train 690 + val 146（effective manifest SHA `1c5e32e2…f660`）；E10 1338 PNG = train 1192 + val 146（effective manifest SHA `92e4fc4d…a5b7`）。E10 计划校验 47 项断言通过（`e10_plan_validation.json` SHA `d9f1f38a…7265ca`）；计划逻辑 700→1219（+519）与物理可训练 678→1180（+502 类别副本）差异 17 全部来自被强化行无 base 裁片，逐行记录于 `e10_category_manifest.json`（SHA `06e87b32…c152`），未伪造裁片、未转嫁其他行。

## 3. 公平比较协议与结果

- 统一索引：PPT46（主 20 原照 + 20 显示版，辅助 6 行单列）、V2 val150（固定旧 val147 + 新 val3 显式标记）、challenge dev120（总体 + nonhuman48 / human_reject21 / human_verdict51 / hard_true_wearing / per_category）、input10（无标签仅预测）；共 326 行 / 322 唯一文件。评估路径守卫拒绝 test/holdout；不读 `dataset/goggles/test` 或 challenge holdout；PPT/dev 不用于 checkpoint、阈值、seed 或超参选择。
- 预登记选模/停止规则：val150 端到端正确数优先、未戴 FP 少、佩戴 F1、覆盖、耗时、epoch 早；目标 val≥92%（≥138/150）、佩戴 P≥92%、R≥90%（≥55/61）、未戴 FP≤4%（≤3/89）且 P≥92%；PPT 两版 ≥17/20 且拒≤1 及配 label ≥19/20 仅诊断；容差/隶属明确；任一组无净收益或未达主目标即停止，两组无净收益直接停止。现役基线缓存由 `baseline_cache_validation.json` 52/52 项核对通过（git 溯源 `2f9f661` 行为、默认权重/规则常量/阈值一致），候选以真实 CPU 入口串行评测（E09 wall 62.89s/内部 61.577s exit0；E10 wall 61.39s/内部 60.027s exit0），权重 SHA 与训练产物一致、`candidate_unregistered=true`、face/reverse SHA 仍为 R13 现役。
- 三组完整表见 `.cache/dataset_work/r14/eval/candidate_comparison.json` 与 `REPORT.md`（含 latency：V2 val150 mean/P50/P95 max 基线 166.4/149.3/205.3ms，E09 158.9/144.1/196.5ms，E10 154.3/139.2/190.8ms；均为 CPU 线程 2/1 串行单帧，非 HTTP 并发指标）。关键结果与逐图转移已列于 §1。

## 4. 决定：保留现役 E06+R13 并定稿（不切换、不 E11）

- 决策依据（按预登记，不做事后调参）：E09 仅把佩戴召回提高至 59/61（96.72%）与 V2 val150 正确刚好持平目标下限 138/150，但正确数低于现役 141/150（−3），未戴 FP 由 4 恶化到 7（7.87%，P 89.39%）、固定 147 135<136、PPT 两版拒判退化至 2、dev120 91<95；E10 唯一的未戴 FP 改善（4→3，P 94.44%）以大幅牺牲佩戴召回（51/61=83.61%，FN 5→10）、正确数 135/150（−6，低于 92% 门槛）、固定 147 132/147、dev120 90/120、dev hard_true_wearing 4/9→1/9、PPT 显示 13/20 与配对 15/20 退化为代价，属安全不可接受的退化。两个候选均**不优于现役且未同时达标**，无净收益。
- 现役 E06+R13 在 V2 val150 仍为 141/150（94.0%）、TP56/61=91.80%、P93.33%、F1 92.56%、拒判 1，唯一未达目标项为未戴 FP 4/89=4.49%（门槛 ≤3/89）；此现状与 R13 记录一致，按本轮“无净收益/未达标保留现役并定稿”明确接受并披露，不再以追加实验/调阈值绕过。PPT 13/20、14/20（诊断）与 dev120 95/120、nonhuman48 47/48 保持不变。
- **未做事项**：未启动 E11（未预登记、无明确收益假设且 E09/E10 均无净收益）；未修改默认权重/manifest/rollback/归档；未执行 R8 演示默认切换；未改阈值/规则/推理代码；未读 test/holdout；未修改冻结数据与 PPT（本轮不涉及 PPT）。保留的现役演示与生产记录见 `docs/releases/production-2026-12-16.md`、`docs/releases/demo-2026-12-19-course1000-e06-seed123.md` 与 `weights/manifest.json`。
- 回滚/清理：本阶段全部本机产物位于 Git 忽略目录（`.cache/dataset_work/r14/` 等）与 `results/r14_*`（未跟踪）；回滚本阶段无需改动代码/权重，删除候选结果与本机证据即可，现役资产从未变更。

## 5. 证据索引与命令退出码

| 项目 | 路径/命令 | 结果/退出码 |
|---|---|---|
| 预登记 | `.cache/dataset_work/r1416_coord/R14_PREREGISTRATION.md` | SHA `890622863d26fb32f5052da9a2d67061f0a5afa6a4c7d55640e020d6c151504c` |
| loader 真实校验 | `.cache/dataset_work/r14/train/loader_verification.json` | loaded 850 / 700 / 150；excluded 19；residue 0；test 0 |
| base 裁片重建 | `.cache/dataset_work/r14/train/logs/build_r14_data.log` | exit 0；824/850；skip 26；manifest `8ac90b66…` |
| E10 规则计划 | `.cache/dataset_work/r14/hardcases/{e10_sampling_plan.json,E10_PLAN.md,REPORT.md}` | SHA `c7b7277c…090e`；计划 +519 / 实际 +502（17 无框跳过） |
| E09 预检/训练 | `.cache/dataset_work/r14/train/logs/{preflight_r14_e09.log,e09_train.log,e09_train.exit.txt}`、`results/r14_e09_clean_e06_recipe_s123/` | 预检 exit 0（52 checks）；训练 exit 0；34 epochs 早停；best SHA `7ada57f3…` |
| E10 预检/训练 | `.cache/dataset_work/r14/train/logs/{preflight_r14_e10.log,e10_train.log,e10_train.exit.txt}`、`results/r14_e10_clean_hardcases_s123/` | 预检 exit 0（62 checks）；训练 exit 0；18 epochs 早停；best SHA `bee47897…` |
| E09 attempt1 失败现场 | `.cache/dataset_work/r14/train/quarantine_E09_driver_postcheck_failure_attempt1/` | exit 1；仅驱动后置校验失败；不计正式结果 |
| 评估脚本/缓存核对 | `.cache/dataset_work/r14/eval/{eval_r14.py,baseline_cache_validation.json,REPORT.md}` | 缓存 52/52 PASS；评估脚本 dry-run exit 0 |
| 候选真实 CPU 评估 | `.cache/dataset_work/r14/eval/runs/<实验名>/{summary.json,per_image.jsonl,per_image.csv,ppt_pairs.csv,eval_stdout.log}` | E09 exit 0 wall 62.89s；E10 exit 0 wall 61.39s |
| 三组对比/逐图转移 | `.cache/dataset_work/r14/eval/{candidate_comparison.json,build_candidate_comparison.py}` | schema `r14_e_candidate_comparison_v1`；`all_candidate_rows_verified=true` |
| 训练/评估汇总 | `.cache/dataset_work/r14/train/{REPORT.md,summary.json}` | summary SHA `ae4c5609…d0e5`；R14-T/R14-H/R14-E 报告齐全 |
| 默认权重复核 | 本轮 lead 命令 SHA256 | face `fd27189b…`、goggles `d863fb25…`、reverse `18df0912…`、manifest `0bead1ac…` 均未变 |
| 完整 Python 回归 | `.venv\Scripts\python.exe tests\run_regression.py` → `.cache/dataset_work/r14/lead/python_regression_r14.log` | **exit 0；Ran 286 tests OK；24.398s** |
| 资产校验 | `.venv\Scripts\python.exe -m scripts.verify_r5_assets --root .` → `.cache/dataset_work/r14/lead/verify_r5_assets.log` | **exit 0；overall_status=pass；9/9 checks；issues 0；warnings 0** |
| Git 闸门 | 仅提交本报告 + `AGENT_HANDOFF.md`；push 后 `git ls-remote origin refs/heads/main` | 见交接与本轮提交记录；远端已核验（无强推） |

## 6. 局限与未验证项（如实披露）

- 未读 test/holdout，无新盲测宣称；V2 val150 为本地过滤工作集（固定 147 + 本地候选池替代 3 张，替代图未参与选图/调参）；PPT 为诊断/审计集非独立外部金标准盲测；challenge 仅 dev split。
- 现役基线指标与耗时来自 R13 缓存（经 52/52 项确定性重算核对，非本轮重新推理）；两候选为真实 CPU 串行实时推理（线程 2/1），耗时受机器负载轻微波动（60–62s wall），不是 HTTP 并发/服务端到端指标。
- 训练内置 val 裁片 Top-1（E09 0.92466、E10 0.91096）仅用于 Ultralytics best.pt 选择/早停监控，不等于端到端指标；最终模型结论仅基于 V2 val150 主分母及预登记公平比较。
- 无框损耗（26/850 行 3.06% 无 base 裁片：no_face 24 + multiple_faces 2）与 E10 计划 519→物化 502 的 17 行差异均逐行披露；E10 的 C 辅助类别仅单轮本地目视辅助标注，替代 19 行中 16 行 train 无 C 标签未强化、未编造标签；不将其视为独立金标准。
- 一次 E09 驱动后置校验失败已披露并隔离，不计正式结果；两次训练/评估均单卡串行、CPU 2/1 线程短时执行，无服务残留。
