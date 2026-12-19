# Round 11 交付报告：第一阶段人脸定位强化（2026-12-19，时间盒 20 分钟）

- 规范/基线：`docs/agent_development_standard.md` v1.0（2026-12-19 北京时间）、`AGENTS.md`、`AGENT_HANDOFF.md`；起点 `main` = `cfb49c9ea86f5c8767e34a49bee56e93268273bf`（Round10 纯图片完成、与 `origin/main` 一致、工作树 clean）。用户授权本机 GPU `--start` 训练并在达标后切换默认 `weights/face.onnx`；父线程 20:39:46 下达 20 分钟时间盒，最迟 20:59:30、目标 20:57 前交付；主经理统筹并并行 3 个同款 OpenCode Go DeepSeek V4.1 Flash 1214 Max 子线程（R11-A 定位基线/归因、R11-B 数据缓存、R11-C 切换审计），全部在预算内完成并释放。
- **最终结论：唯一预登记候选 E01 未达定位收益与联合验收门槛，按预登记停止，保留现役 `weights/face.onnx`（SHA-256 `fd27189bfe5750a017648445700473459a6d02e7c3b0a3bfd8a54af77dd3b046`，12,139,175 B，零改动）；未切换权重，未进入第二轮复验，未改 E06/reverse/阈值/拒判/数据集；所有权重/manifest/数据/日志/证据未提交 Git。**
- 范围：仅第一阶段 YOLO 人脸定位；无新搜图/外采、无独立真人分类器、无集成、无视频恢复、无远程部署、无训练外运行；Course1000 E06 seed123、reverse、冻结数据与官方发布/回滚记录未动。

## 1. 可复现定位基线与归因（R11-A，CPU，证据 `.cache/dataset_work/temporary/r11_coord/lead/R11-A/`）

- 真实 CPU 入口按 `src/inference/goggles_geometry.py` 同款预处理/后处理：letterbox 长边 640、居中 114 填充、RGB/255 blob、置信度阈值 0.45、NMS IoU 0.45、短边 24 在映射前 640 空间过滤；后处理映射回原图后 `NMSBoxes(xywh)` 并四舍五入角点。
- **ONNX 恢复/BN/坐标核对**：`init_prod_face.pt`（SHA-256 `d9a62a21f8b1efda4917db225f9d2706af10fcf373e885370b0965aa0c2cb2e4`）由现役融合 BN ONNX 恢复；57 个 `BatchNorm2d` 均 eval，`eps=1e-12`（若用默认 `1e-5` 最大差 **0.08832**，故保持 `1e-12`/eval 注入必要）；PT vs ORT 最大差 **0.002670**、平均 2.66e-5、最高分 0.761763/0.761763（差 5.96e-8）；OpenCV DNN vs ORT 最大差 **0.002052**；样例 top anchor 6940 映射框落在图像内，形状 `[1,5,8400]`。
- **faces val45（人工审核框，构造性偏置披露）**：45 张 / 45 框；Recall@IoU0.5 **43/45=95.56%**；零框 2（`0410.jpg`、`0688.jpg`），多框 0，额外 FP 0；43 匹配框与审核框 **IoU 均值/中位/最小均 =1.000**，中心偏移 `dx=dy=0`、宽高比=1.0（审核框由现役 ONNX 预标审核生成，属构造性偏置，不能单独证明泛化）。`faces val45` 45/45 SHA 全部包含于 `goggles val150` 严格子集；val45 中 2 张标签非空但来源 `review.csv suggested_faces=0` 且现役零框，属人工修正/难例，不能当独立盲测。
- **faces train210（人工审核框，含 9 张同源修正难例）**：Recall@IoU0.5 **201/210=95.71%**；零框 9（`0007.jpg`、`0009.jpeg`、`0047.jpg`、`0174.jpg`、`0378.jpg`、`0597.jpg`、`1255.jpg`、`1329.jpg`、`1424.jpg`），多框 1，额外 FP 1；201 匹配框 IoU=1.0、偏移 0。11 张 `suggested_faces=0` 但标签非空的行（train 9 + val 2）说明原预标与人工修正/难例存在偏置，是定位改进的真实目标。
- **goggles val150 仅定位**：任何检测 **148/150=98.67%**，单框 148、多框 0、零框 2（`ac6adf56…jpg`、`a4571da2…jpg`）；top score 均值 0.6944/中位 0.7106/最小 0.4594；与 val45 子集 43/45 匹配 IoU=1.0、眼部裁片几何 IoU=1.0、偏移 0（同源框构造偏置）。端到端基线沿用 Round8-10 同权重/入口证据：**136/150=90.67%**、覆盖 **148/150=98.67%**、P 51/55=92.73%、R 51/61=83.61%、未戴 FP 4/89=4.49%（本轮未重跑端到端基线）。
- **challenge dev 非真人 48（只读 dev，不碰 holdout）直接检测**：any_detection **18/48=37.50%**（cartoon 4/15、dolls 9/12、anthropomorphic 5/9、no-human 0/12），多框 5，零框 30；18 检出 top score 均值 0.7036/范围 0.5875–0.7925；端到端 dev48 拒识沿用 R9 历史 47/48=97.92%、误报 wearing 0（候选筛查本轮另见 §3）。
- 独立本地核准样本说明：本地 255 张 faces 审核框均带现役预标来源且 val45 与 goggles val 重合；旧 `head_detection_v5` 本地人工框是“头部框（class 0/1 佩戴）”，经抽样 IoU 仅约 0.2–0.4 非人脸框，不能冒充人脸框计算 IoU@0.5；本轮未伪造新人工标注，独立人工人脸框留出集仍为后续缺口（如实披露）。

## 2. 现有 course1000 train 困难正例挖掘与缓存 v1（R11-B，证据 `.cache/dataset_work/temporary/r11_coord/lead/R11-B/`）

- 脚本 `build_face_dataset_v1.py`（SHA-256 `fd2c6f2e…291b6766`，耗时 232.17s，20:53:46 完成）仅读 `dataset/goggles/train` 700 原图、`dataset/faces/train` 210 人工审核框、`challenge` dev non_human train32/val16 元数据；**未用 goggles val/test 图像训练，holdout32 仅读 manifest 哈希查重不解码，未解码/训练**。
- 700 张 goggles train 经现役 ONNX（CPU2 线程顺序 700 次）教师检测：**18 张教师 0 框、680 张 1 框、2 张 2 框**；与 faces/train 210 张按原图 SHA 匹配的 210 张全部改用**人工审核框**（教师统计保留），其余 481 张教师伪框作为训练期原检测器回放监督（**明确标记为教师伪框、非人工真值**）。
- 缓存 v1：YOLO train **734 图** = 正例 **691**（210 人工框 + 481 教师伪框）+ 负例 **43**（dev non_human train32 原图 32 + 教师可检出类别均衡 `scale0.75` 派生 11）；负:正 **6.22%**（<15% 限制强度）；val 仅 faces val45 45 图评估副本。18 张教师 0 框中，9 张有人工框已入 train，另外 **9 张未伪造框、未标负例，仅列入待逐图人工核准漏检候选 `teacher_zero_candidates.json`**。SHA/dHash/组键泄漏检查通过（与 val45、dev val16、holdout32 重叠 0）。
- **时间盒限制**：该 v1 缓存完成于 20:53:46，晚于唯一 E01 训练启动（20:48:10），故 E01 未使用 v1；v1 留存供后续真实人工核准/训练。9 张教师 0 框待人工逐图核准、481 张教师伪框非人工 GT 均未完成/未声称完成。

## 3. 预登记与唯一实验 E01（`r11_c01_lowlr_hardpos_replay_s123`，实际运行名 `r11_e01_hardpos_oversample_s123`）

- 预登记见 `.cache/dataset_work/temporary/r11_coord/lead/R11-lead/pre_registration.md`：最多 3 组，本轮时间盒仅 1 组；明确要求相对现役有**实测定位收益** + 清晰真人通过 ≥98% + val150 端到端 ≥136/150/覆盖 ≥98%/P≥92%/R≥83%/未戴 FP≤5% + dev 非真人拒识 ≥95%/误报佩戴 0 + 固定向日葵 PASS + ONNX/CPU 入口；合格锁定后才做历史 holdout32 一次验证，不达标保留现役。
- **实际数据与配置**：因预算与缓存构建并行，E01 使用快速 341 图缓存（R9 269 图人工 faces train210 + challenge dev train32 原图/27 派生空标负例 → 加 9 张人工修正难例各 8 份重复得 **341 图**）；初始化 `init_prod_face.pt`（d9a62a21…）；`epochs=12`（早停 patience6、实际跑满 12 轮，163.72s，无早停）、`batch=8`、`imgsz=640`、`seed=123`、AdamW、`lr0=1e-4`、`lrf=0.1`、`cos_lr`、`freeze=10`（冻结早期 10 层限制漂移）、`mosaic=1.0`、`close_mosaic=2`、AMP、deterministic、workers0；GPU 单卡串行 RTX3060 Laptop 6GB（CUDA 12.8，无并发 GPU 训练）；日志 `R11-lead/r11_e01_train.log`，结果 `results/round11_face/r11_e01_hardpos_oversample_s123/`（Git 忽略）。best.pt SHA-256 `0250638c817acc5fe31c14ed27bf81eec6b1cc278b9df074ef6a9b82f97b0e67`。
- **ONNX 导出/parity**：静态 `[1,5,8400]`，12,253,988 B，候选 ONNX SHA-256 `8121e23a6eb28db16aa675d619e61f1c67cad32caf5f742cf828a9671c579139`；PT vs ORT 最大差 **0.000671**、OpenCV vs ORT **0.000732**，ORT/PT 最高分 0.8714176/0.8714173（证据 `R11-lead/candidate_eval/r11_e01_export*.json`、`r11_e01_export.log`）。
- **实测结果（均独立于分类）**：
  - faces val45 直接定位：**43/45=95.56%**（与基线相同，**无净提升**）；2 张零框变为 `0181.jpg`（raw max 0.3041）、`0646.jpg`（0.2122），原先零框 `0410/0688` 被检出但换来另外两张漏检；匹配框 **IoU 均值 0.947863**（基线 1.000）→ 引出框漂移/退化；多框 0、额外 FP 0。清晰真人 ≥98%（45/45）**FAIL**。
  - goggles val150 直接定位：任何检测 **146/150=97.33%**（基线 148/150=98.67%），单框 146、多框 0、零框 **4**（基线 2）→ 覆盖退化。
  - goggles val150 端到端（冻结 E06/reverse/阈值/门控，真实 `create_inference_pipeline('cpu', face_weights=候选)`）：**正确 134/150=89.33%**（门槛 ≥136 FAIL；基线 136）；覆盖 **142/150=94.67%**（门槛 ≥98% FAIL；基线 148）；P 51/53=96.23%、R 51/61=83.61%、未戴 FP 2/89=2.25%（P/R/FP 项通过但准确与覆盖失败）；reasons `yolo_classified`141、`yolo_low_confidence`4、`no_reliable_face`3、`ordinary_eyewear_veto`1、`face_too_small`1；face_box_returned 147/150。
  - challenge dev 非真人：直接 any_detection **14/48=29.17%**（基线 18/48；multi 3 vs 5；cartoon 3、dolls 7、anthropomorphic 3、no-human 1）；端到端 dev48 拒识 **47/48=97.92%**（与基线同；唯一漏放 `M2-CAR-004` `not_wearing_goggles`，误报 wearing 0）；固定向日葵 `unable_to_determine/no_reliable_face` **PASS**。dev 拒识 ≥95% 与误报 0 通过。
- **历史 holdout32 与操作偏差披露**：候选本应先满足全部合格门槛并锁定后才允许一次 holdout 验证；但筛查脚本复制 R9 版本时发生并发覆盖，E01 端到端筛查意外包含了 challenge 全量（含 holdout32）：非真人端到端拒识 **29/32=90.625%**（基线历史 22/32=68.75%；仍 <95% FAIL），误报 wearing 0，漏放 `M2-DOL-013/014/020`（均 `not_wearing_goggles`）。该数值**未用于选模/调参/重训/决策**（E01 在 faces val45 召回与 IoU、goggles val150 覆盖与正确数、dev 拒识等独立指标上已不达标）；本轮不再进行任何 holdout 复验；此偏差和 E01 仍不合格均如实记录，不宣称新盲测。这不是“锁定合格候选后的一次验证”，属于本轮执行缺陷。
- **判定**：E01 在定位收益（Recall 未提升 + 匹配 IoU 0.948<1.0 + val150 覆盖下降）、清晰真人 ≥98%、val150 正确/覆盖、holdout 非真人 ≥95% 均 FAIL；即使 dev/P/R/FP/向日葵/ONNX parity 通过也不得切换。**按预登记停止，无第 2/3 组；保留现役权重。**

## 4. 失败归因与限制

- **直接归因**：仅 341 图快速缓存（210 人工正例 + 9 难例 8×重复 + 59 负例/派生，缺 481 教师回放与 course1000 train 的广覆盖真人分布）配合冻结前 10 层 + lr 1e-4 仍使分类/框回归边界偏移：难例 `0410/0688` 被救回但引入 `0181/0646` 两张新漏检，匹配框平均 IoU 从 1.0 降到 0.948（眼部裁片随框漂移）；goggles val150 检出 148→146、端到端正确 136→134、覆盖 148→142。说明“小样本难例过采样”不足以在保广覆盖的同时改善定位；需要更大规模、逐图人工核准的真实正例/精确框、包含教师回放的防遗忘训练、以及真正的独立人工人脸框验证集。
- **瓶颈**：20 分钟预算 vs R11-B 教师扫描/缓存耗时 232s（20:53:46 才完成），导致 v1 缓存（691 正例/43 负例/9 待核准零框）未能用于训练；人手逐图核准 700 张/校准框未在预算内完成，E01 只能使用快速缓存；本地没有独立人工人脸框留出集（旧 v5 为头框非人脸框），而 faces val45 与 goggles val 重合且多为构造性预标框，定位结论证据受限。
- **操作偏差**：筛查脚本并发覆盖导致 E01 意外读取 holdout32 一次（已披露，未用于选择，无后续复验）；`weights/yolo26n.pt` 异常副本于 20:48:31 出现（5,544,453 B，SHA-256 `9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef`，与既有离线归档同字节），未删除，原字节移至 `.cache/dataset_work/temporary/r11_coord/lead/R11-lead/quarantine_weights/yolo26n.pt.created-20261219-204831` 保留；`weights/` 恢复允许列表并 `verify_r5_assets` 通过。前一异常发生原因未能归因，保持只隔离不删除。
- 未进入第二轮训练/候选 ONNX 入口真实服务/100 图压测（E01 未合格已停止，按预登记无需性能切换验证）；未改权重/清单/manifest/校验脚本/模型代码/前端/服务端；无新盲测；未来若重启需重新预登记、使用 v1 人工核准后的缓存与独立人工框验证集，不沿用本轮 holdout 结果调参。

## 5. 证据与交付

- 本地证据：`.cache/dataset_work/temporary/r11_coord/lead/`
  - `R11-lead/`：`pre_registration.md`、`train_r11_face.py`、`r11_e01_train.log`、`r11_e01_export.log`、`r11_e01_direct.json/.log`、`r11_e01_pipeline.log`、`candidate_eval/`、`eval_candidate_fast.py`、`compare_candidates_r11.py`、`eval_pipeline_r11.py`、`prepare_r11_cache.py`、`cache_fast_oversample/`、`quarantine_weights/`、`python_regression_final.log`、`verify_r5_assets_final.log`。
  - `R11-A/`：`analyze_localization.py`、`faces_val45.csv`、`faces_train210.csv`、`goggles_val150.csv`、`challenge_dev48.csv`、`misses_raw_check.json`、`metrics.json`、`summary.json`、`run_analyze.log`。
  - `R11-B/`：`build_face_dataset_v1.py`、`r11_face_dataset_v1/{data.yaml,manifest.json,summary.json,REPORT.md,teacher_zero_candidates.json,TRAIN_COMMANDS.md}`（734 train / 45 val；9 待人工核准）。
  - `R11-C/`：`SHORT_CHECKLIST.md`、`REPORT.md`、`reference_inventory.csv`、`round11-face-localization.template.md`（若未来切换：备份旧 face 到离线归档并核 SHA、manifest/weights_manifest/verify_r5_assets/course1000_experiments/测试/README/发布记录 append，旧 `weights/yolov8n-face.onnx` 别名映射保留但不再声称同字节；本轮未执行任何切换/修改）。
- 候选权重/日志保留本机忽略目录：`results/round11_face/r11_e01_hardpos_oversample_s123/`、`.cache/dataset_work/temporary/r11_coord/lead/R11-lead/candidate_eval/`；不提交 Git。
- Git：本报告与根交接/本地日志后续阶段提交推送；代码/权重/manifest/dataset 无生产变更（默认 `weights/face.onnx` 仍 `fd27189bfe5750a017648445700473459a6d02e7c3b0a3bfd8a54af77dd3b046`）；`scripts.verify_r5_assets --root .` exit0、`tests/run_regression.py` 结果见 root 交接与 `R11-lead/python_regression_final.log`（不把未运行/失败项算通过）。
