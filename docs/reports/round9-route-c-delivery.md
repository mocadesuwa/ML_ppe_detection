# Round 9 路线 C 交付报告：第一阶段 YOLO 人脸检测强化与抑制非真人（2026-12-19）

> Round10 退役注记（2026-12-19 北京时间）：视频模块已按用户决定彻底下线并归档至 `.archive/video/round10/`；本文保留当时历史事实与数据，不再作为现行操作/入口。

- 任务范围：按用户批准执行 Round 9 **路线 C**，仅强化第一阶段 YOLO 人脸检测与抑制非真人；冻结 Course1000 E06 seed123 分类器（`weights/goggles.pt`，SHA-256 `d863fb2574ab3ebdc289196de4d6259e243afe058b1c02d7ac53b653ef593bff`）与反向排除（`weights/reverse.pt`，SHA-256 `18df0912d5d5037dec57cbb7f0d3f299c2b4741dc6f268f36928be3064e52626`），不训练/引入真人分类器、不集成额外常驻模型或单图特例；不搜图、不联网采图、不新增图片来源；仅使用本机现有已审核素材，派生物进 `.cache/dataset_work/` 与显式 `results/` 实验目录；不修改冻结数据集/默认权重/生产与回滚记录；本机执行。
- 规范/基线：`docs/agent_development_standard.md` v1.0（2026-12-19 北京时间）、`AGENTS.md`、`AGENT_HANDOFF.md`；起点 `main` = `3569c41cb7602d3fc054f87bbdd47094016bc7e8`（与 `origin/main` 一致，初始工作树 clean）。
- 结论：**三组正式候选均未同时达到 M5 联合验收门槛；保留现役 `weights/face.onnx`（SHA-256 `fd27189bfe5750a017648445700473459a6d02e7c3b0a3bfd8a54af77dd3b046`，未改），默认演示分类器 E06 seed123 与 reverse 未改，未切换权重/阈值/门控/反向排除，未远程部署。M5 结论为部分通过/未达标：现役默认 val 与性能指标满足，但非真人 holdout 拒识 22/32=68.75%<95%；候选 C03 在 dev val16 直接误检 7→3 有局部收益但端到端 val150 覆盖/P/FP/准确率不达标，按“候选无收益或不达标保留现役”停止，不针对 holdout 再调参/扩展/复验。**
- 无新独立盲测：`dataset/goggles/val`（历史选型/开发验证）、`dataset/challenge`（历史已访问，含 holdout32 历史验收集）、`dataset/videos/m5_realvideo`（历史已访问）均**不是全新盲测**；`dataset/goggles/test` 本轮未读取/未用于任何选择；候选选择、阈值/检查点选择只使用 faces train210/val45、challenge dev48 与选模 val；holdout32 仅用于 M0 现役默认基线（非候选调参），候选未在 holdout32 上评估（因未通过开发/val 门槛、未被采用）。

## 1. 阶段与结果总览

| 阶段 | 状态 | 关键结果 |
|---|---|---|
| M0 现役 E06 基线/失败归因 | 完成 | val150 136/150=90.67%（覆盖 148/150、P 92.73%、R 83.61%、FP 4.49%）；challenge 非真人 dev 47/48=97.92%、holdout 22/32=68.75%、总 69/80=86.25%，误报 wearing 0、not_wearing 漏放 11；30 真实视频 28 有效+2 异常拒绝，acceptable/primary 23/28；详见 R9-M0 |
| 并行构思/快速验证 3 思路 | 完成 | W01 困难负样本挖掘（建议原图+检测框 2.0× 裁剪+0.75× 缩放，不读 holdout/test）；W02 多尺度框稳定性（负结果：覆盖掉至 144/150=96%、CPU 延迟 3.10×，不采用）；W03 误拒约束采样/校准（分数 AUC 0.624、Platt 无增益、几何模型仅探索，采样权重负/正 68.5/234=29.27%≤50% 护栏） |
| M1 数据构建/去重防泄漏 | 完成 | faces train210 + challenge dev48 组内 train32/val16（val45 正例+16 负例=61）组无重叠；holdout32 未读取；SHA/dHash 检查 0 重复/0 跨区；硬负例缓存版 train 269（210 正+59 负） |
| M2 训练适配 | 完成 | 新增 `scripts/round9_face_strengthen.py`（prepare/recover-initial/train/export）与 5 项单测；从现役 ONNX 恢复 PyTorch 初始权重 parity max diff 0.00267；修复融合 BN 在 Ultralytics 重建模型/训练态漂移问题；GPU 单卡串行 |
| M3 正式训练（最多 3 组，≤50 轮早停） | 完成（3 组均未入围） | C01 全量微调 38 轮、C02 冻结 0..21 仅头 17 轮、C03 冻结 backbone+硬负例 41 轮；见 §5 |
| M4 ONNX 导出及入入口 | 完成（候选显式路径） | 候选 PT 导出静态 ONNX `[1,5,8400]`，ORT/OpenCV/PT 最大差 ≤0.0016；`create_inference_pipeline("cpu", face_weights=<候选>)` 显式入口验证成功，classifier/reverse 仍为冻结发布值；未替换默认权重 |
| M5 联合验收 | 部分通过/失败（保留现役） | val 与性能目标由现役默认满足（性能沿用 Round8 同权重/管线实测）；非真人 holdout≥95% 未达（22/32=68.75%）；候选 C01/C02/C03 均未同时通过 dev/val 与联合门槛；30 真实视频已用现役默认复测 28 有效+2 异常拒绝（acceptable/primary 23/28） |
| M6 交付/根交接/日志/ Git | 完成 | 模型侧代码/测试提交 `235d6d8` 并推送；协作方 `web/` 9 文件独立提交 `6018ac3` 并推送（本线程未暂存/未触碰，核对 `origin/main` 一致）；本报告/根交接/本地日志；最终回归 311 tests OK、`verify_r5_assets` 9/9 pass/issues0/warnings0 |

## 2. M0 现役 E06 默认基线与失败归因（R9-W04）

证据：`.cache/dataset_work/temporary/r9_coord/lead/R9-M0/{REPORT.md,summary.json,raw/,videos/,logs/}`；脚本/日志退出码 0；权重 SHA 与 Round8 一致（face `fd27189b…`、classifier `d863fb25…`、reverse `18df0912…`、manifest `0bead1ac…`），冻结输入 SHA 未变。

### 2.1 course1000 val150（历史已访问选型集，非新盲测）
- 端到端正确 **136/150=90.67%**、覆盖 **148/150=98.67%**、TP51/FP4/FN10/TN85、佩戴精确率 **51/55=92.73%**、召回 **51/61=83.61%**、F1 **0.87931**、未佩戴误报 **4/89=4.49%**；reasons：`yolo_classified` 145、`ordinary_eyewear_veto` 3、`yolo_low_confidence` 2；`face_box` 返回 150/150；`--resize-oversize` 口径 `resized=0`、结果一致；与 Round8 历史逐图 0 label/reason/face_box 差异、概率最大差 2.7e-07。

### 2.2 challenge 201（200+固定向日葵替代项；历史已访问，非新盲测）
- 端到端：dev **93/120=77.50%**、holdout **51/80=63.75%**、总 200 **144/200=72.00%**；固定向日葵回归 **PASS**（`unable_to_determine/no_reliable_face`，无 face_box）。
- 非真人拒识（非 unable 即漏放）：dev **47/48=97.92%**、holdout **22/32=68.75%**、总 **69/80=86.25%**；**误报 wearing 0**；not_wearing 漏放 **11**：dev `M2-CAR-004`，holdout `M2-DOL-013..020`（8/8 dolls 全部漏放）+`M2-ANT-015`+`M2-NOF-019`，全部为 `yolo_classified` 输出 verdict。
- 对照 Round6 E00/course300：总正确同为 144/200；非真人 70/80（holdout 23/32）→69/80（holdout 22/32），E00 漏放 wearing/not_wearing=2/8，E06=0/11（E06 消除了 wearing 误报但总拒识下降 1 例；holdout 新增 `M2-DOL-017`，`M2-DOL-013/016` 由 wearing 变 not_wearing）。

### 2.3 30 真实视频（`dataset/videos/m5_realvideo/clips`，当前默认 E06，全量复测）
- 30 clip = **28 有效 + 2 解码异常**；异常拒绝 **2/2**（`invalid_resolution`、`unsupported_container`）；时间线不变量 **672/672（28/28 片段）**；明确未佩戴保真 18/18；期望可接受时间覆盖 354275/379082=93.46%，分段主导可接受 51/53=96.23%。
- 有效片段 overall **acceptable 23/28=82.14%**、**primary 23/28=82.14%**；失败 5 段：`clip01`（`unable_to_determine/long_unable_segment`）、`clip02`（`not_wearing_segment`，相对 Round6 新退化）、`clip03`（`not_wearing_segment`，新退化）、`clip14`（`unable_to_determine/long_unable_segment`）、`clip19`（`not_wearing_segment`）。
- 重点 clip：`clip01` W/N/U=7633/0/2800 ms、覆盖 0.7316、有效佩戴率 1.0、53 帧，与 Round8 E06 记录一致；`clip05` 为 `wearing_throughout`（与 Round6 一致）。相对 Round6 R6-02F acceptable 25/28、primary 24/28 有 10/28 clip 变化（含 clip02/03 退化与 clip13/20 改善）。
- 资源：1902 采样帧；有效片段墙钟合计 1183.14s（批次总墙钟 1183.596s，受共享主机并发负载影响慢于空闲预估）；逐帧 elapsed mean 594.65ms/median 309.37ms/P95 1849.09ms；峰值内存 1212.0MiB；CPU-only 2 线程，CUDA 未初始化。

## 3. 三条并行互补判断思路快速验证（仅 dev48/val；不读 holdout32/test）

- **R9-W01 困难负样本挖掘**（`.cache/.../R9-W01/{REPORT.md,summary.json,m1_negative_plan.csv,derived_views.csv}`）：现役 face.onnx 在 dev48 上 18/48=37.50% 有框（24 框；cartoon 4/15、dolls 9/12、anthropomorphic 5/9、no_human 0/12），分数偏高 0.587–0.792；端到端 dev48 拒识 47/48=97.92%，唯一漏放 `M2-CAR-004`（score 0.708422，经 validity 进分类器误判 not_wearing）。误检框方形裁剪 1.25×/1.5×/2.0× 仍有 11/24、11/24、15/24=62.50% 被检出（2.0× 最强），整图缩放 0.75×/1.25× 均 18/18 检出；建议 train-only 空标负例（原图+crop2.0×+scale0.75×，有效负权/正权若全 dev48 则 43.75/210=20.83%），**未训练，无训练后增益证据**。发现 faces val45 的 45/45 哈希全包含于 goggles val150（严格子集，非独立集）；train210、dev48、goggles val 两两重叠 0；阈值 0.80 才清 dev48 但 faces val45 定位跌至 2/45，阈值路径不可行。
- **R9-W02 同一检测器多尺度框稳定性**（`.cache/.../R9-W02/{REPORT.md,summary.json,per_image.csv}`）：480/640/800 同 face.onnx 动态输入；dev48 唯一泄漏 `M2-CAR-004` 三尺度稳定出现（IoU 0.611/0.890），support_k2/k3 均不拒绝；support_k2 τ=0.4 不拒任何 dev48 漏洞、保留 faces val45 43/45，但使 goggles val150 覆盖 148→**144/150=96.00%**（低于 ≥98% 门槛），support_k3 覆盖降至 136/150=90.67%；三尺度 CPU2 延迟 633.9ms vs 204.7ms（3.10×）。**结论：不推荐作为推理门控/集成/阈值替代，保持单 640 前向。**
- **R9-W03 误拒约束下的采样和置信校准**（`.cache/.../R9-W03/{REPORT.md,summary.json,threshold_sweep_primary.csv,sampling_weights_*.csv}`）：dev48 负例 top-box 分数中位 0.6496/max 0.7925，faces val45 正例中位 0.6851/min 0.3075，AUC=**0.6244**（弱）；单调 Platt 只改刻度不改排序，LOO Brier raw 0.2161→0.2263 更差；几何逻辑回归 LOO AUC 0.7363 高过拟合风险且 CAR-004 落在真脸分布内，不建议产品化。primary 扫描 0.45 是完整 trace 中唯一兼顾 dev 放行=1 与真脸 100%（faces45 45/45、goggles150 150/150）的点；升到 0.55/0.71 因 retry/多框变化非单调且真脸崩溃（0.71 faces45 32/45、goggles 103/150）；**不采用阈值/校准修改**。采样权重建议 dev48 负权合计 68.5、faces train210 正权合计 234.0（负/正=29.27%），建议加权负总权≤50% 正权护栏。

## 4. M1 数据与 M2 训练适配

- 新代码：`scripts/round9_face_strengthen.py`（子命令 `prepare` 构建缓存数据集并检查组/SHA/dHash 防泄漏；`recover-initial` 从现役 ONNX 恢复 PyTorch 初始权重；`train` 预检/显式 `--start` GPU 训练，含 BN eval 保持与 `--save-period`；`export` 导出静态 ONNX 并做 ORT/OpenCV/PT parity）；测试 `tests/test_round9_face_strengthen.py`（5 项：组隔离/计数/防泄漏/缓存写保护/val UID 数）。
- M1 数据：正例 `dataset/faces` train210/val45（已核真实人脸框图 0:face）；负例 `dataset/challenge/non_human` 仅 `split=dev` 的 48 张纯非真人空标图（不读取 holdout32 图像），按 `group_key` 隔离划分为 train32/val16（val UID 16 个；group 交叉 0；dev 与 holdout group 交叉 0；records SHA 0 重复、原始近重复 dHash≤6 0 对；faces val45 与 goggles val150 为同一 45 张子集，冻结划分原样使用）。派生缓存目录：
  - `.cache/dataset_work/temporary/r9_face_neg_dataset/`：train 242（210 正+32 负原图）、val 61（45 正+16 负），`manifest.json`/`data.yaml`；
  - `.cache/dataset_work/temporary/r9_face_neg_dataset_hard/`：在 train 负例上仅用基线检测框派生 crop2.0×（16 幅）与整图 scale0.75×（11 幅）空标负例 → train 269（210 正+59 负）、val 61 不变（无 val 泄漏）；`derived_tmp` 已清理。
- M2 初始权重恢复：`weights/face.onnx` 为融合 BN 的 YOLOv8n-face（1 类，输出 `[1,5,8400]`）；从本地 `results/face_detection/face_002/formal/weights/best.pt` 取架构模板，将 ONNX 127 个 float 初始化器映射到 Conv 权重/融合偏置（经 BN identity 注入），保存 `.cache/.../R9-lead/init_prod_face.pt`（SHA-256 `d9a62a21…`），PyTorch vs ORT 最大绝对差 **0.00267**，最高分一致。
- 工程调试记录：初版直接以全量参数加载融合 BN 检查点在 Ultralytics 训练态下发生 BN 训练态/重建模型 eps 漂移，导致验证 mAP 在 1 轮内异常跌落；3 次调试运行已中止并保留在 `results/round9_face/r9_c01_aborted_bn_*`（不计入 3 个正式候选组），修复为自定义 trainer 保持 BN eval/eps=1e-12 + 融合权重不变后，正式组训练正常（正式组日志见 §5）。全部 GPU 训练单卡串行（RTX 3060 Laptop 6GB，共享桌面占用约 1.3GiB，训练进程显存约 0.66–1.37GiB），未与其他 GPU 任务并行；其余验证 CPU 2 线程。未安装依赖、未联网、未改生产权重/数据。

## 5. M3 正式训练三组与选模（最多 3 组、每组 ≤50 轮早停）

统一：`imgsz=640`、`batch=8`、`workers=0`、`optimizer=AdamW`、`amp=True`、`seed=123`、初始 `init_prod_face.pt`、`mosaic=1.0`、`close_mosaic=10`；每组 `epochs≤50` 且早停；仅用缓存数据，GPU 单卡串行；冻结 classifier/reverse 不参与训练。结果均在 `results/round9_face/<name>/`（Git 忽略），候选 ONNX/PT 与直接评估在 `.cache/dataset_work/temporary/r9_coord/lead/R9-lead/candidates/`。

| 正式组 | 配置 | 实际轮数/耗时 | best.pt SHA-256（前 12） | 直接 dev48 漏检（基线 18） | faces val45 直接命中（基线 43/45） | 端到端 val150（显式候选入口） | 结论 |
|---|---|---|---:|---:|---:|---|---|
| C01 `r9_c01_full_lr5e4_s123` | 原始缓存数据 242/61；`freeze=0` 全量微调；`lr0=0.0005`；`patience=12` | 38 轮 / 296.75s（早停） | `2bd88f240655` | **1/48**（val16=1、train32 已见=0） | 42/45 | **119/150=79.33%**，覆盖 133/150=88.67%，TP43/FP6/FN18/TN76，P 87.76%、R 70.49%、未佩戴 FP 6/89=6.74%；reasons：classified132/low_conf3/veto1/no_reliable_face10/face_too_small3/multi1 | 抑制有效但真脸覆盖/准确率严重退化→淘汰 |
| C02 `r9_c02_freeze22_lr5e4_s123` | 原始缓存数据；`freeze=22` 仅 Detect 头可训；`lr0=0.0005`；`patience=12` | 17 轮 / 131.28s（早停） | `817820a7dd42` | 18/48（val16=7、train32=11，与基线相同；last.pt 15/48 仍弱） | 42/45 | 未跑完整端到端（直接 dev48 无抑制收益，已淘汰） | 非真人抑制几乎无收益→淘汰 |
| C03 `r9_c03_freeze10_hardneg_lr3e4_s123` | 硬负例缓存 269/61；`freeze=10` 冻结 backbone；`lr0=0.0003`；`patience=20`；`save_period=1`；41 个 epoch 检查点选择 | 41 轮 / 326.37s（早停） | `066058fe970f`（best；选用 epoch36 导出 `5d1e8844…`） | 全 epoch 检查点 val16=3–7、train32=1–11；选中 epoch36 val16=3、train32=1 | 全 epoch 41–44；epoch36=43/45 | **132/150=88.00%**，覆盖 142/150=94.67%，TP52/FP5/FN9/TN80，P 91.23%、R 85.25%、F1 88.14%、未佩戴 FP 5/89=5.62%；reasons：classified141/low_conf3/veto1/no_reliable_face4/multi1 | dev 抑制有局部收益但 val 覆盖<98%/准确<136/P<92%/FP>5%→淘汰 |

- C03 检查点选择严格按 `r9_coord/lead.md` 预登记（仅 dev/val）：候选检查点需 faces45_tp≥42 且 goggles150 直接覆盖≥147 才能进入 val16_any 最小化排序；实际所有 epoch 检查点均未同时满足（goggles150 直接覆盖 136–147，val16_any 最小 3），按回退规则在 faces45_tp≥42 者中取 val16_any 最小、faces45_tp 最大、直接覆盖最大、train32_any 最小、较晚 epoch → epoch36。直接评估只读 dev16/dev train32/faces val45/goggles val150，不读 holdout32/test；未因结果重新训练或扩组。
- 三组均未通过开发/val 门槛，未进行 holdout32 候选终验（不打开额外验收调参）；按“无收益或不达标保留现役”停止，未做第 4 组训练或扩展尝试。C01/C03 的低 val150 覆盖说明第一阶段强改对已发布人脸定位分布有明显副作用；C02 说明只训头无法学到非真人背景抑制；C03 的硬负例增强在 dev val16 有局部收益但不足以在保真人覆盖的同时稳定压制未见模式，且未见显著收益。

## 6. M4 ONNX 导出与显式候选入口

- 导出：对候选 `.pt` 使用 `torch.onnx.export`（静态 `[1,3,640,640]`，opset 17，输入 `images`，输出 `output0`），RTX/ORT/OpenCV 检查输出 `[1,5,8400]`；C01 best：PT `2bd88f24…`→ONNX `3ee93d8c…`（12,253,988 B，`max_abs_diff_ort_vs_pt=0.000610`、`cv2_vs_ort=0.000671`，score 0.9012/0.9012）；C03 e36：PT `c03_e36` 对应 ONNX `5d1e8844…`（12,253,988 B，ORT/PT 差约 0.001）；C02 best/last 亦导出供直接验证。
- 入口：用 `create_inference_pipeline("cpu", face_weights=<候选 ONNX 显式路径>)`（不改默认 manifest），候选显式路径被接纳并加载；`weights_sha256` 仍为 E06 `d863fb25…`、`reverse` 仍为 `18df0912…`、`runtime_info` 仍为 `course1000-e06-seed123-demo / course1000_v1_20261219 / cpu / standby→loaded`；未改默认 `weights/face.onnx`、`weights/manifest.json`、`src/inference/weights_manifest.py`、阈值/有效性门控/旋转/反向排除；未修改前端/服务端/模型集成。

## 7. M5 联合验收结果（保留现役）

| 验收项 | 目标 | 现役 E06 默认实测（本轮 M0/Round8） | 判定/说明 |
|---|---|---|---|
| 非真人拒识（holdout32） | ≥95% 且误报佩戴 0 | dev 47/48=97.92%；**holdout 22/32=68.75%**；总 69/80=86.25%；误报 wearing 0，not_wearing 漏放 11（holdout 10：8 dolls+ANT-015+NOF-019） | **FAIL**（主要缺口；候选 C01/C03 dev 有局部抑制但 val 退化，未替换） |
| 固定向日葵回归 | 无 verdict（unable） | `PASS`（`unable_to_determine/no_reliable_face`，无 face_box） | PASS |
| 清晰真人通过/覆盖 | ≥98% | goggles val150 覆盖 148/150=**98.67%**；face_box 返回 150/150；faces val45 定位 45/45（历史同源框注意偏置） | PASS（历史集、非新盲测） |
| val150 准确 | ≥136/150 | **136/150=90.67%** | PASS（历史已访问） |
| val 佩戴精确率 P | ≥92% | **51/55=92.73%** | PASS |
| val 佩戴召回 R | ≥83% | **51/61=83.61%** | PASS |
| val 未佩戴误报 FP | ≤5% | **4/89=4.49%** | PASS |
| val 覆盖 | ≥98% | **148/150=98.67%** | PASS |
| 100 图性能 | 100/100 成功、排空≤13s、暖态 P95≤12.5s、RSS≤1.2GB | 沿用 Round8 同一默认权重/推理管线/服务端实测：**100/100 成功**、0 503/超时/错误、排空 **11.882s**、P95 **11.334s**、RSS 峰值 **935.3MB**（推理 elapsed P50 98.2ms/P95 129.34ms） | PASS（Round9 未改默认权重/管线/server，未重跑；证据 `r8_coord/lead/R8-lead/loadtest_images`） |
| 30 真实视频（含 clip01） | 全量复测、如实报告 | 28 有效+2 异常拒绝 2/2；acceptable **23/28=82.14%**、primary **23/28=82.14%**；时间线 672/672；clip01 `unable_to_determine/long_unable_segment`（W7.633s/U2.8s/覆盖0.7316，与 Round8 一致）；clip05 `wearing_throughout`；clip01/02/03/14/19 失败，clip02/03 相对 Round6 退化 | 仅报告；非新盲测、无用户定量视频门槛；见 R9-M0 |
| 无新盲测标注 | 必标 | 所有集合为历史已访问/开发验证集；test 未读；holdout32 仅 M0 现役基线、未用于候选调参/选择；无新独立盲测 | 已标注 |

- 候选停用/回滚：本机默认 `weights/face.onnx` 仍为 `fd27189b…`，配置/阈值/门控/反向排除/演示 E06 权重均未改；候选权重仅在 `results/round9_face/` 与 `.cache/dataset_work/` 证据目录，不流入默认入口。若未来重启路线，应优先解决“保真人分布覆盖同时抑制非真人”的训练目标/数据（如更大规模已审核真人/非真人分离训练、覆盖损失/蒸馏约束等），并另行预登记；本轮不扩展。

## 8. 协作/Git/验证/证据索引与限制

- **Git（按阶段串行，只暂存各自文件）**：模型侧提交 `235d6d81275cdd654ebe3a4b0a8372b8d34d59cc`（`feat(round9): add stage-1 face negative training and ONNX export tooling`：`scripts/round9_face_strengthen.py`、`tests/test_round9_face_strengthen.py`）已推送并核对；协作经理在空暂存窗口仅提交 `web/` 9 文件 `6018ac3faaf68f12383205e9237d509f2f447de9`（`feat(round9): merge image and video into one auto-routing window`：`web/README.md`、`web/dist/{index.html,style.css,app.js,video-logic.js}`、`web/src/{app.ts,video-logic.ts}`、`web/test/{app-behavior.test.js,video-logic.test.js}`）并推送，`git ls-remote origin refs/heads/main` 与该哈希一致；本报告与脚本更新阶段提交在本哈希之上推送并核对（最终远端以 `git ls-remote` 为准）。本线程未触碰/未暂存/未回滚协作方 `web/` 文件，协作方亦未触碰模型侧/根交接/日志/权重/数据；未提交权重、数据、results、日志、缓存或本机配置。
- **协作前端里程碑（协作经理独立提交 `6018ac3`）**：按用户最新澄清落实单一上传窗口 `#workspace` 默认空态；唯一选择/拖放区 `#file` 同时接受图片(JPG/PNG/BMP/WebP)与 MP4，按文件类型自动分流图片识别/短视频分析；移除旧双工作区/tab，共享 `#result-card` 仅显示当前类型面板/标题/状态；更换/清空/切类型先释放结果/ObjectURL/暂停并移除 video src/中止图片请求/停轮询/DELETE 活动视频任务并待清理后再提交，显式取消保留预览显示已取消，仅显式点击提交，不支持/损坏/503 可恢复，窄屏 390/320 无横向溢出；API/模型/server 未改。验证：`npm --prefix web run check` exit0、`npm --prefix web test` 35/35 pass、Python 回归 311 OK、`git diff --check` clean；真实可见 Chrome 159 实窗 CDP（真实 CPU E06 默认模型，端口 8821，既有 `input/01-03.jpg`、`m5_realvideo` clip05/clip06、`m5b` clip29）`.cache/dataset_work/validation/r9_web/chrome_run_20261219193928/browser_report.json` **95/95 PASS、0 FAIL/FATAL**（图片推理、clip05 真实分析 44.389s `wearing_throughout`、显式取消、视频中切图片 DELETE cancelled/停轮询/临时目录清空/无自动重提、503 重试恢复、损坏文件回退、清理后端口/自有进程0、无路径/多模型文案）；只读复核工作者若返回实质问题由协作方另开小提交处理，不影响本轮模型结论。
- **权重目录异常副本处置**：19:08:44 在 `weights/` 发现非本轮默认写入的 `yolo26n.pt`（5,544,453 B，SHA-256 `9b09cc8bd347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef`，与 `.archive/weights/offline/yolo26n.pt` 逐字节相同）；未删除，原字节移至 `.cache/dataset_work/temporary/r9_coord/lead/R9-lead/quarantine_weights/yolo26n.pt.created-20261219-190844` 保留，`weights/` 恢复允许列表（仅三权重+manifest+README+.gitkeep），未改动默认权重与归档；随后 `verify_r5_assets` 通过。
- **根交接/日志**：`AGENT_HANDOFF.md`、`docs/change_logs/2026-12-19-15-round9-route-c.md` 与 `docs/change_logs/README.md` 索引由主经理更新（本地忽略于 Git）。
- **验证命令**：最终 `python tests/run_regression.py` **311 tests OK**（含新增 5 项，exit0；日志 `.cache/dataset_work/temporary/r9_coord/lead/R9-lead/python_regression_final.log`）；`scripts.verify_r5_assets --root .` **exit0，9/9 checks pass，issues=0，warnings=0**（日志 `verify_r5_assets_final2.log`）；`scripts.round9_face_strengthen prepare --hard-crops` 可复跑（输出计数 59/269 与正式硬负例缓存一致）；`git diff --check` 通过；候选 ONNX 导出/入口/直接与端到端评估日志在 `R9-lead/`；W01/W02/W03/W04 各自脚本退出码 0、`REPORT.md`/`summary.json` 完整。
- **本机证据索引**：`.cache/dataset_work/temporary/r9_coord/lead.md`；`lead/R9-lead/{prepare_r9_data.py,train_r9_face.py,export_eval_r9.py,eval_pipeline_r9.py,select_r9_checkpoints.py,candidates/,c03_checkpoint_metrics.json,*_eval/}`；`lead/R9-M0/`；`lead/R9-W01/`、`R9-W02/`、`R9-W03/`；硬负例缓存 `.cache/dataset_work/temporary/r9_face_neg_dataset{,_hard}/`；训练实验 `results/round9_face/r9_c0{1,2,3}_*/`（含 `round9_summary.json`、`results.csv`、`weights/`；调试中止 `r9_c01_aborted_bn_*`）。
- **限制/未验证**：无新独立盲测；challenge holdout32 与真实视频为历史已访问集合；候选未做 holdout/最终视频/最终 100 图压测（因未通过 dev/val 门槛且保留现役）；Round8 100 图性能为同权重/同推理/同 server 证据复用，未在 Round9 重跑；C01/C03 的 val150 结果均为“选模 val 上显式候选入口”，未据此调阈值；W01/W03 的采样/校准仅为离线分析未训练验证；faces val45 与 goggles val150 重合 45 张、faces GT 为现役 ONNX 预标审核存在偏置；C01/C02/C03 正式组之外存在 3 次 BN 调试中止记录（非候选，已隔离保留）；协作方前端已独立提交 `6018ac3`（只读复核工作者如返回实质问题由协作方另开小提交，不在模型侧提交内）；权重目录曾出现意外 `yolo26n.pt` 副本已隔离保留、归档原件未动。
