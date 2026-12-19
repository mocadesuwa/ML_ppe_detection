# Round 12 交付报告：完整 734 张缓存单次第一阶段人脸定位训练（2026-12-19）

- 规范/基线：`docs/agent_development_standard.md` v1.0（2026-12-19 北京时间）、`AGENTS.md`、`AGENT_HANDOFF.md`；起点 `main` = `6b98a88368dfbac96fe18d474bd9f8a6349ada2b`（Round11 报告，与 `origin/main` 一致，tracked clean）。用户最新授权：使用完整 734 张 R11-B 缓存再训练一次；**仅一次本机 GPU 正式 `--start` 第一阶段人脸定位训练**；保留候选与证据，**不自动切换现役**，报告是否合格。
- **最终结论：唯一正式训练 `r12_e02_full734_s123` 完成（12 轮，exit0，223.87s），但候选按预登记固定取 `last.pt` 在定位收益、清晰真人 ≥98%、val150 端到端正确/覆盖/召回均未达 Round11 前置门槛 → 不合格；不切换现役、不自动切换、未做 holdout 评估、未重训/第二组。** 默认 `weights/face.onnx` 仍为 `fd27189bfe5750a017648445700473459a6d02e7c3b0a3bfd8a54af77dd3b046`（12,139,175 B，零改动）；E06 seed123、reverse、阈值/拒判/冻结数据、manifest/代码均未改；候选/训练结果/证据均保留本机忽略目录，不提交 Git。
- 范围：仅第一阶段人脸定位；无新搜图/外采、无独立真人分类器、无集成、无视频恢复、无远程部署、未读 `dataset/goggles/test`；未按 holdout 调参；本轮 eval 脚本明确硬过滤只读 dev/val（`holdout_read=false`、`holdout_allowed=false`）。

## 1. 预登记与数据/训练加载审计

- 预登记：`.cache/dataset_work/temporary/r12_coord/lead/R12-lead/pre_registration.md`。固定规则：只训 1 组，≤12 轮、早停 patience6，不重跑/不加组；候选统一取训练结束的 **`last.pt`（固定最后一轮，不用 val45/best.pt 挑检查点）**；评估先仅 dev/val，仅全部门槛满足并锁定后才单独一次历史 holdout32（非新盲测）；本次不自动切换。
- 数据精确使用 R11-B 已落盘缓存 `.cache/dataset_work/temporary/r11_coord/lead/R11-B/r11_face_dataset_v1/`，不增删、不用 341 旧快照、不恢复 9 张未核准教师 0 框：
  - `data.yaml` SHA-256 `2630ac07000c0d0a1ecfaad13cc56e734d2fb4eb284323fe2b8bee89660cff8e`；`manifest.json` SHA-256 `30cdb59d3df282c8c01bf43cd2c91526b1013dbfbc3bb112c98e6469af995b62`。
  - 磁盘与 manifest 审计（`cache_load_audit.json`，`ok=true`，errors=[]）：`images/train` 734 / `labels/train` 734；无重复/缺失/多余文件、标签名与图片名一一配对、正例标签全为合法归一化 `0 x y w h`、负例标签全空、433 缺失/损坏=0；`images/val` 45 / `labels/val` 45 与 `faces val45` 标注逐张一致（仅监控/日志，不参与训练）。
  - **train 734 = 691 正例 + 43 限强负例**：691 正例 = 210 张人工审核真人框（`human_reviewed=true`）+ 481 张现役原检测器辅助伪框（`teacher_pseudo`，明确非人工真值；1 张含 2 个教师框）；43 负例 = challenge dev non_human train32 原图 32（空标）+ 类别均衡 `scale075` 派生 11（空标），负:正 6.22%；额外 **9 张教师 0 框未核准仍排除**（未入 train、未标负例）。691 原始正例 source 文件 SHA 与缓存图片逐一匹配；原始 files 均存在。
- **训练实际加载证据**（`train_load_evidence.json` + 原始前台日志 `r12_train.log`，UTF-16LE，SHA-256 `7b92173d1dd779f96d5e473005f015ca50fc576e1fe0c3bddad63193dd4bbd80`）：日志明确 `train: Scanning ...labels\train... 734 images, 43 backgrounds, 0 corrupt: 100% ... 734/734`；`val: Scanning ...labels\val... 45 images, 0 backgrounds, 0 corrupt: 100% ... 45/45`；每 epoch 92 batches = ceil(734/8)，进度完整、无跳过；`43 backgrounds` 对应 43 空标负例。
- **配置（沿用 R11 E01）**：实验名 `r12_e02_full734_s123`，输出 `results/round12_face/r12_e02_full734_s123/`（不存在则启动）；初始化 `init_prod_face.pt` SHA `d9a62a21f8b1efda4917db225f9d2706af10fcf373e885370b0965aa0c2cb2e4`；`epochs=12`（实跑满 12，early-stop patience6 未触发）、`batch=8`、`imgsz=640`、`seed=123`、AdamW、`lr0=1e-4`、`lrf=0.1`、`cos_lr`、`freeze=10`、`mosaic=1.0`、`close_mosaic=2`、AMP、deterministic、workers0；fused BN 保持 eval、`eps=1e-12`；GPU 单卡串行 RTX3060 Laptop 6GB，CUDA 12.8，无并发 GPU 训练。
- **训练实际执行**：前台启动 `START=2026-12-19 21:02:50 +08:00`，`TRAIN_EXIT=0`，`elapsed_seconds=223.87`，`epochs_ran=12`，状态 completed（`round11_summary.json` 由共用 R11 训练脚本写于 Round12 目录）。固定候选 **`last.pt` SHA-256 `b78302a15386673ec20230d0575ff23ee99b1ba610178f842f51e939ec5bf195`**；`best.pt` SHA `54f58e0ea26b94d7c009625d988ae6555e6d5198c3f814d05d1f5a293e91819f` 仅作 val45 监控诊断，**未选用**。
- **ONNX 导出/parity**：`last.pt` → 静态 `[1,5,8400]` ONNX `candidate_eval/r12_full734.onnx`，12,253,988 B，SHA-256 `1a3845a6b517c6d898b17427f5d4081d79dfb242db1176762584d758098c2fed`；PT vs ORT 最大差 **0.001007**、OpenCV vs ORT **0.001709**，ORT/PT 最高分 0.9007573/0.9007570（证据 `r12_export.log`、`candidate_eval/r12_full734.onnx`）。
- 异常副本：训练启动 AMP 检查自动生成 `weights/yolo26n.pt`（21:03:10，5,544,453 B，SHA `9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef`，与既有离线归档同字节；前次 R11 异常同因定位为 Ultralytics AMP 检查下载，不是训练数据/权重）；训练结束后未删除，原字节移至 `.cache/dataset_work/temporary/r12_coord/lead/R12-lead/quarantine_weights/yolo26n.pt.created-20261219-210310`，`weights/` 恢复允许列表（三权重+manifest+README+.gitkeep），默认 face SHA 未变。

## 2. 候选与现役/E01 对照（均为真实 CPU 入口，分开定位与端到端）

候选评估脚本硬隔离：[`eval_r12_direct.py`] 仅读 faces val45、goggles val、challenge dev48；[`eval_r12_pipeline.py`] 仅读 goggles val150 与 challenge `split=dev` + 固定向日葵行，不打开 holdout（`--allow-holdout-locked` 未传，meta `holdout_allowed=false`）；`challenge_non_human_dev48.holdout_read=false`。真实端到端入口 `create_inference_pipeline('cpu', face_weights=候选)`，加载 `GogglesYoloClassifier`、E06 classifier digest `d863fb25…` 未变、`device=cpu`、`status=loaded`。

### 2.1 第一阶段直接定位（无分类器）
| 模型 | faces val45 Recall@IoU0.5 | 漏检零框 | 多框/额外FP | 匹配框 IoU（均值/最小） | |dx|/|dy|（匹配框） | goggles val150 直接覆盖 |
|---|---|---|---|---|---|---|
| 现役 `fd27189b…` | **43/45=95.56%** | `0410`、`0688` | 0 / 0 | 1.000 / 1.000 | 0 / 0 | 148/150（单148/多0/零2） |
| R11 E01 `8121e23a…` | 43/45=95.56% | `0181`、`0646` | 0 / 0 | 0.947863 / — | — | 146/150（单146/多0/零4） |
| **R12 候选 `1a3845a6…`** | **43/45=95.56%** | **`0646`（raw_max 0.3156）、`0688`（raw_max 0.4414）** | **0 / 0** | **0.960695 / 0.7568** | **0.008342 / 0.006912** | **148/150（单147/多1/零2）** |

- R12 相对现役：`0410` 被检出，但仍漏 `0688` 且新漏 `0646`，**Recall 未提升（仍需 45/45 才能满足 ≥98%）**；命中框 IoU 均值 0.9607<1.0、最小 0.7568、中心偏移非零（现役 0），即出现框漂移/回归退化；goggles val150 直接覆盖同为 148/150 但出现 **1 张多框**（现役 0）。
- R12 相对 E01：Recall 同 43/45；匹配 IoU 均值 0.9607 高于 E01 0.9479 但低于现役 1.0；漏检由 `0181/0646` 变为 `0646/0688`；goggles val150 直接检出 148 vs 146，但多框 1 vs 0。→ **定位实测收益不成立，清晰真人通过 ≥98% 失败，未锁定候选。**

### 2.2 goggles val150 端到端（冻结 E06、reverse、阈值/拒判）
| 模型 | 正确/150 | 覆盖/150（率） | TP/FP/FN/TN | P | R | 未戴 FP | face_box_returned |
|---|---|---|---|---|---|---|
| 现役 `fd27189b…`（R9 M0 同代码基线） | **136=90.67%** | **148=98.67%** | 51/4/10/85 | 92.73% | 83.61% | 4/89=4.49% | 150/150 |
| R11 E01 `8121e23a…` | 134=89.33% | 142=94.67% | 51/2/10/83 | 96.23% | 83.61% | 2/89=2.25% | 147/150 |
| **R12 候选 `1a3845a6…`** | **132=88.00%** | **144=96.00%** | **48/2/13/84** | **96.00%** | **78.69%** | **2/89=2.25%** | **148/150** |

- R12 端到端相对现役：正确 −4 张（136→132）、覆盖 −4 张（148→144）、召回 −4.92pp（83.61→78.69）、P +3.27pp（TP 减少所致）、未戴 FP −2 张；reasons：`yolo_classified`142、`ordinary_eyewear_veto`2、`yolo_low_confidence`4、`no_reliable_face`1、`multiple_faces`1；labels：`not_wearing_goggles`94、`wearing_goggles`50、`unable_to_determine`6。
- R12 相对 E01：正确 134→132（−2）、覆盖 142→144（+2）、R 83.61→78.69（−4.92pp）、P 96.23→96.00、未戴 FP 同 2/89。
- **前置门槛判定**：正确 ≥136 **FAIL**；覆盖 ≥98%（≥147）**FAIL**；P ≥92% **PASS**；R ≥83% **FAIL**；未戴 FP ≤5% **PASS**。

### 2.3 challenge dev 非真人 48（仅 dev；训练用 32 与未训练 16 单列；不读 holdout）
| 模型/口径 | dev48 总 | 训练用 train32 | 未训练 16 | 多框 | 误报 wearing | 结果 |
|---|---|---|---|---|---|---|
| 现役直接 any_detection | 18/48=37.50% | 11/32 | 7/16 | 5 | — | — |
| R11 E01 直接 any_detection | 14/48=29.17% | 8/32 | 6/16 | 3 | — | — |
| **R12 直接 any_detection** | **16/48=33.33%** | **11/32** | **5/16** | **5** | — | 类别 anthro5/cartoon3/dolls8/no-human0 |
| 现役端到端拒识（R9 M0 基线） | **47/48=97.92%** | **32/32=100%** | **15/16=93.75%** | — | **0** | 仅漏 `M2-CAR-004` `not_wearing` |
| R11 E01 端到端拒识 | 47/48=97.92% | 32/32=100% | 15/16=93.75% | — | 0 | 仅漏 `M2-CAR-004` `not_wearing` |
| **R12 端到端拒识** | **47/48=97.92%** | **32/32=100%** | **15/16=93.75%** | — | **0** | 仅漏 `M2-CAR-004` `not_wearing`（`yolo_classified`） |

- R12 dev48 端到端总拒识 ≥95%（97.92%）且误报 wearing 0、固定向日葵 `unable_to_determine/no_reliable_face` **PASS**；但未训练 16 拒识 15/16=93.75%（<95%），训练 32 全拒识为 100%（训练用集合，非泛化证明）；直接 any_detection 16/48 较基线 18/48 仅少 2 张，仍多框 5（与基线同；E01 为 3）。整体 dev48 总门槛通过但不构成候选合格。
- **历史 holdout32：本轮未读取/未评估（`holdout_read=false`、`holdout_allowed=false`）**；因候选已在 faces val45 召回/IoU、val150 正确/覆盖/R 等独立前置门槛失败，按预登记不触发锁定 holdout 评估，不因 holdout 调参/重训/复验，也不宣称新盲测。

## 3. 门槛汇总、差值/失败归因与限制

- **门槛汇总**：定位实测收益 **FAIL**（Recall 未提升 43/45；IoU 0.9607<1.0、偏移非零；val150 多框 1）；清晰真人 ≥98% **FAIL**（需 45/45）；val150 正确 ≥136 **FAIL**（132）；覆盖 ≥98% **FAIL**（144/150=96%）；P ≥92% **PASS**（96%）；R ≥83% **FAIL**（78.69%）；未戴 FP ≤5% **PASS**（2.25%）；dev48 非真人拒识 ≥95% **PASS**（总 47/48=97.92%，误报 wearing 0；未训练 16 为 93.75% 单列）；向日葵 **PASS**；ONNX parity/真实 CPU 入口 **PASS**。→ **综合不合格，保留现役 `weights/face.onnx`（fd27189b…），不切换，无 holdout 评估。**
- **相对现役差值**：faces val45 Recall 0；匹配 IoU 1.000→0.9607（−0.0393）、最小 1.0→0.7568、中心偏移 0→(0.00834,0.00691)，漏检 `0410` 修复但新漏 `0646`、仍漏 `0688`；goggles val150 端到端正确 136→132（−4）、覆盖 148→144（−4）、P 92.73%→96.00%（+3.27pp）、R 83.61%→78.69%（−4.92pp）、未戴 FP 4→2 张、直接多框 0→1；dev48 端到端拒识同 47/48（train32 32/32、未训练16 15/16），直接 any 18→16。
- **相对 R11 E01 差值**：faces val45 Recall 同 43/45，匹配 IoU 0.9479→0.9607（+0.0128）但仍低于现役；漏检 `0181/0646`→`0646/0688`；val150 端到端正确 134→132（−2）、覆盖 142→144（+2）、P 96.23→96.00、R 83.61→78.69（−4.92pp）、未戴 FP 同 2/89；dev48 端到端拒识同 47/48，直接 any 14→16（多框 3→5）。
- **失败归因**：完整 734 图虽纠正了 R11 341 图快照的小样本分布，但仍未把 `0646/0688` 等人工难例分数推过 0.45、且框回归出现漂移（IoU 0.9607/最小 0.7568/偏移非零）并引入 val150 1 张多框；691 正例中 481 张（69.6%）为现役原检测器教师伪框、非人工真值，训练目标主要模仿现役输出而非纠正现役难例/框偏移；43 限强负例（6.22%）在冻结前 10 层、lr1e-4、12 轮设置下未能在保真人覆盖的同时改善 dev 泛化（未训练 16 仍漏 `M2-CAR-004`，直接 any 仍 16/48）；整体端到端召回/覆盖下降与定位未改善一致。无自动切换，保留候选与负结果供后续预登记参考。
- **限制/披露**：候选为固定最后轮 `last.pt`（未按 val45 选 best.pt）；训练显存/环境等见 `round11_summary.json`；本地仍无独立人工 face 框留出集，faces val45 与 goggles val 重合/构造性偏置仍在；未做独立新盲测；本轮未读取 `dataset/goggles/test` 或 challenge holdout；未提交权重/数据/缓存/结果；验证：`scripts.verify_r5_assets --root .` exit0，`python tests/run_regression.py` **Ran 284 tests OK**（exit0，52.694s，最终日志 `R12-lead/python_regression_final.log`），Git 报告阶段提交见根交接/日志。

## 4. 证据与交付路径（均本机 Git 忽略）

- `.cache/dataset_work/temporary/r12_coord/lead/R12-lead/`：`pre_registration.md`、`audit_cache.py`、`cache_load_audit.json`、`train_load_evidence.json`、`r12_train.log`、`r12_export.log`、`eval_r12_direct.py`、`eval_r12_pipeline.py`、`r12_full734_direct.json/.log`、`r12_full734_pipeline.log`、`candidate_eval/{r12_full734.onnx,r12_full734_summary.json,r12_full734_val150.json,r12_full734_challenge_dev.json,r12_full734_direct_eval.json}`、`comparison_summary.json`、`quarantine_weights/yolo26n.pt.created-20261219-210310`、`verify_r5_assets_final.log`、`python_regression_final.log`。
- 训练产物（Git 忽略）：`results/round12_face/r12_e02_full734_s123/`（`args.yaml`、`results.csv`、`round11_summary.json`、`weights/{last.pt,best.pt,epoch*.pt}`）。
- 报告与收尾：本文件 `docs/reports/round12-face-localization.md` 提交推送；根 `AGENT_HANDOFF.md`、本机日志 `docs/change_logs/2026-12-19-18-round12-face-localization.md` 与索引更新；默认 `weights/face.onnx` 未切换、仍 `fd27189bfe5750a017648445700473459a6d02e7c3b0a3bfd8a54af77dd3b046`。
