# Round 6 交付报告（2026-12-19 北京时间）

> Round10 退役注记（2026-12-19 北京时间）：视频模块已按用户决定彻底下线并归档至 `.archive/video/round10/`；本文保留当时历史事实与数据，不再作为现行操作/入口。

- 任务范围：Round 6 公平证据比较与泄漏/历史访问审计、并行误差/定位/反向/非真人/性能/视频分析、仅现有本地合规数据的预登记实验（最多 3 组主要方案）、协作组权重清单与标准入口/应用展示集成、最终验证与 Git 交付。
- 规范：`docs/agent_development_standard.md` v1.0（2026-12-19）、`AGENTS.md`、根 `AGENT_HANDOFF.md`；基线 `main` `60aad2c5d21c99bd74590ea67a600deb4435a98e`。
- 资源与并发：全局上限 20 线程含两经理（覆盖旧 15）；主经理方 11/11（主经理 + 10 工作者），协作经理方 9/9（协作经理 + 8 工作者）；GPU 单卡 RTX 3060 Laptop 6 GB 严格串行，训练/评估期间其他线程 CPU 限 2 线程；任务完成即释放线程。未外采、未下载、未远程部署、未删除冻结/回滚资产，未提交数据/权重/逐图证据/日志。
- 交付结论：**保留已验证的现役 production `course300-20261216` 单权重默认入口与现役阈值/有效性门控/反向排除语义，不升级新模型。** S1 组合训练预登记门槛失败并按停止规则终止；S2 三模型集成在 course1000 val 150 上五项分类目标达标，但非真人拒识在 challenge holdout 仅 68.75%（总 69/80=86.25%）且历史 test 不可作新盲测，按用户“未达标或证据不足保留已验证现役权重，不强推新模型”规则仅留 results 与 manifest 只读候选登记（`eligible_default=false`）。非真人拒识目标是本轮明确未达标项。

## 1. 最终模型版本、SHA 与回滚

| 组件 | 标准路径（manifest production） | 兼容旧名（原位保留） | SHA-256 | 备注 |
|---|---|---|---|---|
| 人脸定位 | `weights/face.onnx` | `weights/yolov8n-face.onnx` | `fd27189bfe5750a017648445700473459a6d02e7c3b0a3bfd8a54af77dd3b046` | 现役，未变；face_002 对照较弱未换 |
| 佩戴分类 | `weights/goggles.pt` | `weights/goggles-yolo11n-cls-course300.pt` | `23f84b58eb3cd3c6a9891d3d1984ccce5386f0c2bef9301c09a919a4581bdac3` | 现役，未变 |
| 反向排除 | `weights/reverse.pt` | `weights/goggles-reverse-type.pt` | `18df0912d5d5037dec57cbb7f0d3f299c2b4741dc6f268f36928be3064e52626` | 现役，未变 |
| 回滚分类 | `weights/goggles-yolo11n-cls-reverse-v1.pt`（manifest rollback） | 同左 | `2488feb304b0188dd86dff4216cb8c91b796bd2aff7353e8328df4fcb9843645` | 2026-12-09 回滚目标，未触发回滚 |

- 发布标识：`course300-20261216`（训练数据集标识 `course300_20261216`）；常驻推理元数据 `runtime_info()` 返回 `{model_version:"course300-20261216", training_dataset:"course300_20261216", device:"cpu", status:"standby"→"loaded"}`，不泄露本机路径。
- 权重清单：`weights/manifest.json`（SHA-256 `a211c0f697221bf681233c5f8fcba38276fe73985bf582962b3c6eecb4a87416`）；说明 `weights/README.md`（SHA-256 `2c4801b18f49e8227ff0cba742f20e561a1144a38b98a7de1fa91bafe5e21eb4`）。标准名为与旧名同字节副本，旧名原位未删未移；真实权重仍由 `.gitignore` 忽略，仅提交 manifest/README 文档。
- 回滚：默认权重未替换，无需权重回滚；如后续需回退到 2026-12-09 分类器，按 `weights/README.md` 与 manifest rollback 条目使用 `weights/goggles-yolo11n-cls-reverse-v1.pt`（未触发）。代码回退使用 Git 提交历史，不重写历史、不强推。

## 2. 公平比较、泄漏与历史访问审计（R6-01）

同口径 course1000 val 150（61 wearing / 89 not_wearing；统一入口、原图上传、production crop、validity gates、reverse ON；未知计错并计入分母；stored metrics 独立重算 6/6 一致）：

| 方案 | 权重 SHA 前缀 | 设备 | 端到端 | 覆盖 | 佩戴 P | 佩戴 R | 佩戴 F1 | 未佩戴 FP |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| course300 生产/E00 | `23f84b58` | cpu | 127/150 (84.67%) | 144/150 (96.00%) | 51/59 (86.44%) | 51/61 (83.61%) | 0.8500 | 8/89 (8.99%) |
| E01 baseline | `d9b3db91` | cpu | 132/150 (88.00%) | 145/150 (96.67%) | 50/56 (89.29%) | 50/61 (81.97%) | 0.8547 | 6/89 (6.74%) |
| E06 seed42 | `b2e13df8` | cpu | 134/150 (89.33%) | 148/150 (98.67%) | 51/56 (91.07%) | 51/61 (83.61%) | 0.8718 | 5/89 (5.62%) |
| E06 seed123（M4 val 选中） | `d863fb25` | cpu | 136/150 (90.67%) | 148/150 (98.67%) | 51/55 (92.73%) | 51/61 (83.61%) | 0.8793 | 4/89 (4.49%) |
| E06 seed777 | `b619204f` | cpu | 131/150 (87.33%) | 147/150 (98.00%) | 51/59 (86.44%) | 51/61 (83.61%) | 0.8500 | 8/89 (8.99%) |
| E07 seed42（预登记失败停止） | `a2310cef` | cuda:0 | 133/150 (88.67%) | 147/150 (98.00%) | 50/54 (92.59%) | 50/61 (81.97%) | 0.8696 | 4/89 (4.49%) |

- E06 三种子：正确 134/136/131（均值 133.67/150=89.11%，样本标准差 2.52）；佩戴召回三种子均为 51/61=83.61%。E07 seed42 预登记 4 项硬门槛 2 过 2 败（端到端 133<135、召回 50<55），裁定 `FAIL_STOP_NO_SEED_EXPANSION`；未启动 seeds 123/777，未因 Round6 重跑或改增强/阈值。
- **历史访问/泄漏**：course300 是 course1000 的精确 300 子集（train 210/val 45/test 45，标签/分区一致）；E00 在旧 course300 val 45 为 43/45=95.56%，其余 105 仅 84/105=80.00%（+15.56pp 暴露差）。course1000 test 在被 M4 E06 seed123 单次预commit 后评估（117/150=78.00%）之前，已被并发 M3 组于 09:04:18–09:05:47 访问；test 150 含 45 张前 course300 test。**course1000 test 及 M2 dev/holdout、course300 val/test、M5 real video 均为历史已访问集合，不是全新盲测，未用于本轮调参/选模/阈值。** E06 seed123 历史 test 仅作披露：117/150=78.00%、覆盖 133/150=88.67%、佩戴 P 46/55=83.64%、R 46/66=69.70%、未佩戴 FP 9/84=10.71%；3 张 >8MiB `input_rejected` 均为 wearing，仍计入 150 主分母（147 可解码口径 117/147=79.59%）。
- 口径：端到端分母 150；crop-only 分母 148/150（缺 2 张 val 裁片：`course1000_0736.jpg` wearing、`course1000_0839.jpg` not_wearing）；训练基础裁片 680/700（缺 20 张：17 wearing 无脸 + 1 not_wearing 无脸 + 2 wearing 双脸，裁片训练未覆盖 19/323=5.88% wearing）；course300 子集 45/扩展 105 分开报告。course1000 无人工头框，不计算定位 IoU；`face_box` 返回仅作定位服务计数。
- 还发现：E04 与 E06_seed42 权重 SHA 不同但 val 150 逐样本预测/概率/原因/框完全一致（被折叠为同组敏感统计）；测试 meta 中历史 `dataset/interim|processed` 路径仅历史溯源，正式证据均在 DS-REF-01 `dataset/` 与只读回滚树。

## 3. 并行证据发现（R6-02A–F、R6-03A、R6-04A、R6-05A）

### 3.1 分类困难样本归因（R6-02A，W02）
- val 六组错误并集 38/150（25.33%）；112/150 六组全对。并集错误主类：透明/浅色防护眼镜/护目镜 14（GT wearing 12 + not_wearing 2）、专用深色/焊接/圆形护目镜 8、推高/额头/头盔眼护具 3、普通眼镜/运动眼镜 4、太阳镜 1、面屏 1、无眼护具/姿态/小脸 7。
- 稳定 6/6 错误 5 例：真实硬正例 `HY4-N-715`（透明侧翼防护镜）、`HY4-N-719`（黑白圆框防护目镜，3 次被 reverse veto 误伤）、`HY4-N-730`（深色圆形焊接护目镜）；以及 2 个需人工仲裁的标签边界候选：`HY4-N-721`（护目镜推在额头、双眼暴露却标 wearing，与项目定义冲突，6/6 模型判未佩戴）与 `HY4-N-701`（透明侧翼防护眼镜却标 not_wearing，6/6 模型判佩戴）；另 `HY4-N-684`（同类边界，5/6 出错）。冻结标签未改，仅登记人工仲裁。
- 历史 test 33 个错误中 17 个为拒判（input_rejected 3、non_real_person 5、eye_occluded 3、face_too_small 2、yolo_low_confidence 4），16 个分类错判；仅描述，不用于调参。

### 3.2 定位对照：face_002 vs 现役（R6-02B，W03）
- faces val 45：现役 ONNX 43/45 命中（P 43/43=100%、R 43/45=95.56%，2 张零检出）；face_002 导出 ONNX 37/45（P 37/38=97.37%、R 37/45=82.22%，7 张零检出，1 张错位 IoU 0.3503）；原生 Ultralytics val 现役 ONNX mAP50 0.9941/mAP50-95 0.9102，face_002 .pt mAP50 0.9500/mAP50-95 0.7257。faces val GT 由现役 ONNX 预标审核（IoU 1.0 构造性偏置），但 face_002 即使在此偏置下仍较弱；goggles val 首轮单脸覆盖现役 148/150=98.67% vs face_002 109/150=72.67%（两者单脸框 IoU 中位 0.8932，≥0.7 为 92/108=85.19%）。
- ONNX 接口均 `[1,5,8400]`，OpenCV DNN/ORT 框解码一致；未改默认定位权重，**保留 `weights/face.onnx`，不建议采用 face_002**。

### 3.3 反向排除 E05 与普通眼镜误报（R6-02C，W04）
- 现役规则两 patch（primary + 扩展 `0.28/0.10`）`other_eyewear` 均 ≥0.70，wearing 且 `p_w≥0.995` 保护，否则 `ordinary_eyewear_veto`→not_wearing；反事实重建与既有 ON 结果 150/150 一致。
- E05 核心：E04 OFF=ON=134/150（0 次否决）；E06 seed123 OFF 137/150 → ON 136/150（TP 53→51、FP 5→4、FN 8→10；修正 1 个 FP、误伤 2 个真 wearing：`HY4-N-719`、`HY4-N-726`）；E07 ON 133 vs OFF 134（误伤 `HY4-N-726`，未救 FP）。9 个 val 运行当前规则合计 14 次否决：10 TP→FN、2 FP→TN、1 unknown→TN、1 unknown→FN；ΣΔ正确 −7、ΣΔTP −10、ΣΔFP −2；仅生产 E00 +1（126→127），E04 中性，seed123/E07 各 −1。
- 反转模型作为 not_wearing 替代标记（both≥0.70）标记 21/150（16 not_wearing/5 wearing；P 76.19%、R 16/89=17.98%、真 wearing 误标 5/61=8.20%）；E04 5 个 FP 中 0 个有反证，E07 4 个 FP 中 0 个有反证；提高阈值 ≥0.80 后所有模型 FP 均无 evidence。结论：当前反向模型无法作为普通眼镜 FP 主防线；不自动改生产决策层/权重（P5/P15 guard 0.80 仅为 val 小样本回看候选，需另行预登记/新证据）。

### 3.4 非真人拒识与覆盖（R6-02D，W05）
- 现役默认管线（CPU，权重/门控未改）：challenge dev 端到端 94/120=78.33%，holdout 50/80=62.50%，总 200 144/200=72.00%；非真人拒识 dev **47/48=97.92%**、holdout **23/32=71.88%**、总 **70/80=87.50%**，未达 ≥95%。10 例漏放全部由分类器 `yolo_classified` 给出 verdict（8 not_wearing + 2 wearing）；holdout 9 例漏放中 7 例为 `dolls_sculptures`；固定向日葵回归 PASS（`unable_to_determine/no_reliable_face`）。
- 覆盖：course1000 val 150 有效性门控拒识 0/150、分类低置信 6/150（覆盖 144/150=96.00%）；challenge dev 期望判定真人覆盖 41/51=80.39%（10/51 拒识：no_reliable_face 8、multiple_faces 2）；holdout 真人覆盖 25/34=73.53%（含 1 例门控误拒 `M2-HRD-011`）。
- 门控为承重墙：dev 25 例门控拒识旁路回放有 24/25 重新输出 verdict（20 not_wearing、4 wearing、1 低置信）；dev 非真人拒识会 47/48→30/48。冻结候选 C1（LQ1 `strong_grad_ratio` 0.20→0.10）/C2（→0.12）仅修 dev 单例 `M2-CAR-004`（dev 非真人 48/48、端到端 95/120），val C1 覆盖 144→143/150（95.33%）；**holdout 验收 0 变化（23/32），总非真人仅 70→71/80=88.75%，仍不达标；不建议合入，保持现役 C0 规则**。

### 3.5 GPU 后端性能（R6-02E，W06）
- 16:10–16:13 短窗使用 GPU（最终释放 16:18:45，最高温 72.75°C<80°C，显存峰值 1557 MiB，CUDA allocated ≤~42 MiB）；其余 CPU 2 线程。val 150×2 pass：CPU pass0 P50 173.77 ms/P95 311.23 ms/吞吐 4.972 img/s，GPU P50 176.20 ms/P95 313.65 ms/5.020 img/s（基本持平）；两 pass 合并 CPU P50 151.28 ms/5.692 img/s vs GPU P50 178.47 ms/4.970 img/s。原因：face 阶段 `cv2.dnn` 始终 CPU（占端到端 72–83%），venv 的 OpenCV 5.0.0 无 CUDA、onnxruntime 1.32.0 无 CUDA provider；分类器仅占 5–8%。分类器微基准 CUDA P50 9.21 ms/P95 17.21 ms 优于 CPU 15.18/57.61 ms，但不足以改变端到端。
- 设备数值差（~1e-3–2e-3）导致 val 2/150 阈值边界样本判定漂移：CPU 已判→GPU unknown（wearing p 0.700731→0.698724；not_wearing p 0.500013→0.499653），重复稳定。**生产/评估默认保持 CPU；本轮最终 production val CPU 复验 127/150 与 E00 基线逐字段一致，GPU 同权重复验 125/150、覆盖 142/150，证明该边界差异。** 提速应针对 face 阶段而非仅切分类器 device。

### 3.6 真实视频效果（R6-02F，W07）
- 用现役统一入口 `create_inference_pipeline("cpu")` + `src.video` 默认参数（5 FPS、hysteresis、默认 AggregationConfig）评估 `dataset/videos/annotations.json` 的 m5_realvideo 全部 30 段：28 段有效（5 全程佩戴、5 全程未佩戴、5 戴上、3 摘下、3 转头/遮挡、3 普通眼镜、2 光照变化、2 无人/非真人）+ 2 段解码异常（moov 缺失，按异常拒收/报告，不计入 28 有效分母）；全 1902 抽帧，CPU-only 2 线程，未使用 GPU/未调阈值/未硬编码 clip。
- 结果（最终冻结代码干净重跑 run2，`source_changed=[]`）：有效 28 段总体判定（允许 acceptable overall 集合）匹配 **25/28=89.29%**；严格主判定匹配 **24/28=85.71%**（差 4 段：clip13 戴上+普通眼镜、clip14 戴上+额头护目镜、clip19 转头+黄色镜、clip20 转头到侧脸误报 wearing 4760ms）。分项 acceptable/primary：wearing_throughout 5/5、not_wearing_throughout 5/5、put_on 3/5、take_off 3/3、head_turn_occlusion 2/3（primary 1/3）、ordinary_glasses 3/3、lighting_change 2/2、no_person_non_human 2/2；光照变化 2 段与无人/非真人 2 段均判 `unable_to_determine`（帧覆盖 0%，clip25 暗帧短路 36 帧后无 valid 原始帧，clip28 原始帧仅剩 1 帧 not_wearing 残留、时间线全 unable）。时间线不变量 28/28 片段、672/672 检查项通过；期望可接受时间覆盖 346151/379082 ms=91.31%；期望分段主导可接受 47/53；严格单一状态时间召回 299341/316301 ms=94.64%（wearing 85.11%、not_wearing 100%、unable 100%）；明确未佩戴保真 18/18；2 段解码异常（clip29 invalid_resolution、clip30 unsupported_container）全部按异常拒收，固定权重 SHA 全部匹配，帧 device 全 CPU，CUDA 未初始化。干净重跑总时长 523.18 s（约 8.7 分钟，含共享主机负载；不是隔离性能基准），1902 帧，逐帧推理 mean 258.85 ms/median 123.06 ms/P95 771.84 ms，吞吐 3.635 帧/墙钟秒，峰值 RSS 1203.5 MB；首轮并发期（src 变更中）已归档在 `run1_archive_thread_uncontrolled/`，不混入最终指标；与历史 M5_real_eval 对照总体匹配持平，仅 clip25 按 R5-07b 暗帧修复变化（wearing 3200→0ms、coverage 0.1391→0）。
- 限制：2 段解码异常/2 段无人及 2 段光照变化覆盖 0% 如实披露，不据此调阈值/阈值门控；真实视频为 30 段本地历史集合（非新盲测）。

### 3.7 方案设计、决策层离线评估与 train 队列（R6-03A/W08、R6-04A/W09、R6-05A/W10）
- R6-03A：确认现有单模型 val 150 无一达全部目标；E07 seed42 失败不扩种子、E08 眼部裁切维持 hold（无新证据；E03 匹配 tight 几何 132/150、生产兼容 117/150）；给出 S1/S2/S3 三方案、预登记草案与停止条件；无外采/未训练。
- R6-04A：仅 val 150 离线搜索（单模型阈值 0/5250、单模型 TTA 0/14000、集成 15/12400、集成+TTA 18/32000 达标），冻结首选 P1（三成员均值集成 `course300+E06_seed123+E07_s42`，p≥0.60→wearing、p≤0.50→not_wearing、中间 unknown，reverse 默认开启）：val 140/150=93.33%、覆盖 147/150=98.00%、TP55/FP2/FN6、P 96.49%、R 90.16%、未佩戴 FP 2/89=2.25%、F1 93.22%（五项 val 目标达标）；但 course300 历史 45 子群 P1 为 45/45，非冻结 105 子群仅 95/105=90.48%（P 94.29%、R 84.62%），对 E06 默认 +4 正确不显著（McNemar p=0.2188）。冻结后 challenge dev 120 仅披露：P1 总体一致 93/120=77.50% vs 生产 94/120=78.33%，期望可判真人两者均 30/51（覆盖 41/51=80.39%），`hard_true_wearing` 均 1/9、`face_shields` 均 3/9，非真人 47/48 两者相同 → P1 未显示优于生产。另主经理 S2 binary 阈值 PoC val 142/150、覆盖 100%。两者均未升级为生产。
- R6-05A：仅 train 700（323 wearing/377 not_wearing，634 组）元数据队列：严格透明护目镜正向 53/323=16.41%（+同组传播 1→54）；颜色未确认 wearing 候选 81/323；严格普通眼镜硬负例 18/377=4.77%，太阳镜 3、额头/头顶 5，合计 26/377=6.90%；遮挡/可见性代理并集 36/700=5.14%；无单脸裁片 20 条（19 wearing/1 not_wearing，其中 7 条严格透明正例）。候选 193 行（143 wearing/50 not_wearing）全部 train；建议后续先人工复核 105 条弱提示并修复 20 条裁片几何，本轮未直接用未审核元数据训练。

## 4. 三组主要方案执行与停止结论

### R6-S1：组合训练（E06 硬样本过采样 + E07 轻增强，seed 123）
- 实验名 `course1000_r5_e12_r6_combo_hn_aug_s123`；预登记 `.cache/dataset_work/temporary/r6_coord/lead/manager/prereg_R6_S1.json`（SHA-256 `13d63875f571ba68eafd00daf11056af535c05405fdcfc678703ee48b6f3f0eb`）；配置 `configs/experiments/round6/r6_s1_combo_hn_photosem_s123.yaml`（SHA-256 `a4011fe6b05ba1aa99b3a5148ee9947161aa5ca5a21f364112557e5c5b61a135`）；预检 exit 0/零写入；正式 `--start` 16:18–16:27:17（518.888 s，GPU 串行，显存 ≤~1.5 GiB，温度 <80°C，exit 0）。
- 数据：train 1368 = 680 基础裁片 + 680 `r5_photosem_v1` train-only 副本 + 8 E01 挖掘硬样本副本（wearing 611/not_wearing 757）；val 148 字节与 E01 baseline 一致；test 0 行。smoke best SHA `c80dd654…`；formal best SHA-256 `e587512f16b779a71f5333fe9fe7159bc80f6e769c1d8700cb1a1b7dc5a72d8b`。
- 最终代码干净复评（`results/course1000_r5_e12_r6_combo_hn_aug_s123/eval_val_final_code`，GPU，src 未变）：端到端 **130/150=86.67%**，覆盖 145/150=96.67%，TP44/FP3/FN17，P 44/47=93.62%，R 44/61=72.13%，F1 0.8148，未佩戴 FP 3/89=3.37%。端到端（<135）、佩戴精确率（<95%）、佩戴召回（<90%）三项硬门槛 FAIL → **按预登记停止，不扩 seeds 42/777、不调增强；权重仅留 results，未复制 weights/、未登记发布**。

### R6-S2：三模型概率集成（候选，未升级）
- 固定成员：`results/course1000_e06_seed123/formal/weights/best.pt`（`d863fb25…`）、`results/course1000_r5_e07_augment_v1_s42/formal/weights/best.pt`（`a2310cef…`）、现役 `weights/goggles-yolo11n-cls-course300.pt`/`weights/goggles.pt`（`23f84b58…`）；均值概率，binary 阈值 p_wearing≥0.60→wearing 否则 not_wearing（无分类低置信 unknown；现役 validity gates 与 reverse veto 保留；reverse ON）。
- val 150（最终冻结代码复评，GPU，`lead/manager/ens3_binary60_rev_on_val_final_code`，src 未变）：**142/150=94.67%**，覆盖 150/150=100%，TP55/FP2/FN6/TN87，P 55/57=96.49%，R 55/61=90.16%，F1 93.22%，未佩戴 FP 2/89=2.25% → 五项 val 分类目标全部达标；但 val 为开发/选择集（含 course300 历史 45 子集），探索并选择了成员/阈值，**不是全新盲测**。
- challenge 实测（最终代码复评，GPU，`lead/manager/challenge_ens3_final_code`，63.09 s）：非真人拒识 dev 47/48=97.92%、holdout 22/32=68.75%、总 69/80=86.25%（**低于 production 70/80=87.50%，未达≥95%**；漏放 11 例含 `M2-DOL-013..020` 等；binary 强制 verdict 使 `M2-DOL-017` 从 production 低置信拒识变为误放）；固定向日葵回归 PASS（`unable_to_determine/no_reliable_face`）。端到端 challenge dev 30/120、holdout 22/80（历史已访问集合，仅披露）。
- 结论：val 分类目标达标但非真人拒识不达标且有历史访问/选择偏差，按用户规则**不升级**；仅在 `weights/manifest.json` 的 `candidates` 登记只读描述（id `round6-s2-ens3-binary60`、`kind:"ensemble"`、`eligible_default:false`、`status:"not_released_nonreal_holdout_target_not_met"`、3 成员路径/SHA、mean_probabilities、thresholds、existing_veto），默认入口不加载该候选。

### R6-S3：有效性门控候选（未合入）
- R6-02D C1/C2 仅 dev 单例改善、val C1 覆盖 144→143/150、holdout 非真人 0 变化；未合入，保留现役 `src/inference/goggles_validity.py` 阈值与规则。E08 未重启，E07 未盲跑，外部采集保持停止。

## 5. 协作组工程交付与集成（R6-02/R6-08）

- 权重/清单/标准名：新增 `weights/{face.onnx,goggles.pt,reverse.pt}` 同字节副本 + `weights/manifest.json` schema v1 + `weights/README.md`；`.gitignore` 放行 manifest/README、仍忽略真实权重；旧名原位兼容；回滚条目 `training_dataset=unknown` 不猜测。
- 推理入口：新增 `src/inference/weights_manifest.py`；改 `src/inference/goggles_yolo.py`、`goggles_reverse.py`、`scripts/local_config.py`、`scripts/verify_r5_assets.py` 及对应测试；默认解析标准名并按 manifest 校验 SHA，`runtime_info()` 支持；旧别名仍作受校验发布默认；无 ensemble 执行分支，候选成员默认不加载。
- 应用展示：Python 后端 `metadata()` 增补 version/training_dataset/device/status 与 worker `op:"metadata"`；Node 服务 `queryMetadata()`/`/api/models`/静态表（含 `/model-status.js`）与 dist 同步；Web 首屏展示模型版本/训练集/运行设备/状态并自动刷新，不泄露路径，保留既有图片/视频交互与 DOM。真实浏览器验收发现 Chromium 对 `display:none` 的 `#video-player` 延迟加载 blob 视频元数据，最小修复 `web/src/app.ts`/`web/dist/app.js` 在 metadata 探测前先显示 video-preview、失败/过期恢复；修复后真实浏览器图片+视频 34/34 项通过。
- 文档/清理：根/`server`/`deploy`/`web` README 同步标准权重路径、元数据字段与静态路径；缓存清理实际 0 文件/0 B（仅审计候选，未删冻结/回滚/证据/权重）。
- 兼容性：W2 报告定向 102 OK、受影响 96 OK、全量回归 298 OK、`verify_r5_assets.py` pass/issues 0；W3 后端 34 tests OK；W4 Node 41 tests pass；W5 Web 15 tests pass；W6 文档校验 101 checks/0 fail；W7 冻结依赖/兼容矩阵只读审计已纳入。

## 6. 验收目标对照（分开分母与证据边界）

| 指标 | 目标 | 现役 production（CPU，最终代码复验） | R6-S2 候选（GPU，val 选择） | 结论 |
|---|---:|---:|---:|---|
| course1000 val 端到端 | ≥90% | 127/150 (84.67%) | 142/150 (94.67%) | S2 val 达标，但非达标 promotion 依据（见非真人） |
| 佩戴精确率 | ≥95% | 51/59 (86.44%) | 55/57 (96.49%) | S2 val 达标 |
| 佩戴召回 | ≥90% | 51/61 (83.61%) | 55/61 (90.16%) | S2 val 达标 |
| 未佩戴误报 | ≤5% | 8/89 (8.99%) | 2/89 (2.25%) | S2 val 达标 |
| 覆盖率 | ≥95% | 144/150 (96.00%) | 150/150 (100%) | 两者 val 达标；challenge holdout 真人仅 25/34=73.53% |
| 非真人拒识 | ≥95% | 70/80 (87.50%)；dev 47/48 (97.92%)，holdout 23/32 (71.88%) | 69/80 (86.25%)；dev 47/48，holdout 22/32 (68.75%) | **不达标（holdout 主缺口，dolls 7/8 漏放）** |

- 定位分母：course1000 无人工头框，不计算定位准确率/IoU；`face_box` 返回 150/150（仅服务计数）；faces val 45 现役定位命中 43/45=95.56%（GT 由现役预标，存在构造偏置）。定位后判定与端到端分开列在证据文件中；未知/拒判在端到端分母计错，不剔除失败样本。
- 历史测试边界：所有 test/holdout/dev/val 集合在本轮前均已不同程度访问；本轮未进行新独立盲测（受仅用现有本地数据限制），所有指标为开发/历史证据，不宣称全新盲测。

## 7. 最终验证、真实入口与 Git

- 集成快照冻结：`src/inference` 哈希（最终代码复评记录）`e71004339a6c52c7a60908f7476fba158736907f9552504b38b13570ae6e1295`；最终 production val 复评、S1/S2 复评均记录 `src_inference_changed_during_eval=false`。`weights/manifest.json` SHA `a211c0f6…`；三个 production 标准名副本 SHA 与旧名/发布值逐字节一致；权重二进制未入库。
- 主经理完整回归：`.venv\Scripts\python.exe -B -X utf8 tests/run_regression.py` **exit 0，Ran 299 tests in 27.510s, OK**（日志 `.cache/dataset_work/validation/r6_lead/final_build.log`，119,652 B，SHA-256 `3329f7035443666574311891444fda7668312f2407082dfcec71c4592402b31d`）。定向 R6 组合测试 2/2 OK，W2 定向 102/受影响 96 OK。
- 前端/服务测试：`server npm test` **exit 0，41 tests pass / 0 fail**（日志 `r6_lead/node_test.log` SHA `9c63326a…`）；`web npm test`（视频预览修复后重跑，`web/dist/app.js` 由 tsc 重建）**exit 0，15 tests pass / 0 fail**（`r6_lead/web_test_after_fix.log`，2,620 B，SHA-256 `240ae710bd3ae2778de6512c0c6fff45ec8c8a23b3fcf92e5642c486472d0768`）；`scripts/verify_r5_assets.py --root .` **exit 0，overall_status=pass, issues=[]**（`r6_lead/verify_r5_assets.log` SHA `ee7d72f8…`）。
- 生产默认入口（最终代码）：`create_inference_pipeline("cpu")` 解析 `weights/face.onnx` 与 `weights/goggles.pt`，`runtime_info()` 预加载 `course300-20261216/course300_20261216/cpu/standby`、推理后 `loaded`；CLI `python -m scripts.predict --image <val/wearing/…> --device cpu` exit 0，输出 `wearing_goggles / yolo_classified / cpu`，权重 SHA `23f84b58…`、face SHA `fd27189b…`（`r6_lead/final_cli_predict.log`）。
- production val（最终代码）：**CPU 127/150=84.67%**、覆盖 144/150=96.00%、P 51/59=86.44%、R 51/61=83.61%、未佩戴 FP 8/89=8.99%、reasons `{ordinary_eyewear_veto:2, yolo_classified:142, yolo_low_confidence:6}`，与历史 E00 基线 metrics 核心逐字段一致（`matches E00 baseline core: True`）；GPU 同权重 125/150=83.33%、覆盖 142/150=94.67%、低置信 8/150，差异正是 W06 发现的 2 张设备阈值边界样本（`final_prod_val_cpu` vs `final_prod_val_gpu` 证据）。默认继续 CPU。
- 真实本机入口：协作组 W8 独立验证（见下）与主经理 API 只读核对：`GET /api/models` 返回 `version=course300-20261216, training_dataset=course300_20261216, device=cpu, status=loaded` 且无本机路径；`GET /weights/manifest.json` 404；`GET /model-status.js` 200。
- W8 独立验证（协作组，`.cache/dataset_work/validation/r6/verify/`）：真实本机 Chrome 可见前台页面 + 真实 HTTP 入口 `http://127.0.0.1:8791/`（server/dist/src/main.js + Python worker CPU），**browser_check 34 项全部 PASS / 0 FAIL**（`browser_check.log`、`browser_report.json`）：上传 `input/01.jpg` → “已佩戴护目镜”/识别完成/分数 80.5%-19.5%；上传真实 H.264 视频 `dataset/videos/m5_realvideo/clips/clip01_full_wearing_scientist_goggles.mp4` → “全程佩戴”/分析完成/wearing 9.833s/coverage 94.25%/rate 100%/53 帧；图片与视频后四项运行信息一致 `course300-20261216 / course300_20261216 / CPU / 已加载`；无本机路径泄露；console/network 错误 0；观测到 `/api/models` 刷新 3 次、`/api/predict` 200、`/api/video` 202 + 多次进度轮询；`api_check_result.json` 全 checks ok（standby→loaded、标准路径参数校验、权重 SHA、`/weights/manifest.json` 404、`/model-status.js` 200、无路径）；清理前记录进程树后全部停止，`cleanup_after.txt` 显示 8791/9223 监听 0、own node/worker/chrome 0 残留；视频取消/队列/临时文件清理由既有 `server npm test` 41 pass 覆盖（含 `DELETE /api/video/:id` cancel 与清理用例）。
- W8 验证中发现的产品缺陷与修复：Chromium 对隐藏（`display:none`）的 `#video-player` 延迟加载 blob 视频元数据，导致真实浏览器上传视频后预览/分析按钮探测超时（旧 `web/src/app.ts` 在 `waitForVideoMetadata` 之后才显示 preview）。协作经理最小修复 `web/src/app.ts`/`web/dist/app.js`：load 前先显示 `video-preview`、隐藏 `video-empty-preview`，成功后更新 UI，失败或过期选择恢复原 hidden/mode 与错误提示；`web npm run check` exit 0、`web npm test` 15 pass/0 fail、`tests.test_demo_application` 11 OK；修复后 W8 重新浏览器实测 34/34 PASS（旧隐藏/后台场景诊断与失败复现保留在 verify 目录，未删证据）。
- W07 干净重跑（R6-02F，最终冻结代码，`run2`）：确认 `source_changed=[]`、权重/数据哈希未变、CPU 2 线程/CUDA 未初始化，28 有效 + 2 解码异常、总体匹配 25/28 与 24/28、时间线 672/672 通过（详见 §3.6，`lead/R6-02F/REPORT.md`、`summary.json`、`per_clip.json`）。
- Git：基线 `60aad2c`；阶段提交 `ffed7bf`（`ffed7bf75f057352376523acdfc81118242f1dfd`，Round6 组合训练配方/测试/配置）、`f2ad578`（`f2ad5782bcc6f86a3778b1b3cd79e30ceece1a7d`，manifest 标准权重/入口/后端/应用元数据/文档）与 `611a7be`（`611a7be65cd5247597ea0c96a273bdfcd2da0728`，视频预览元数据探测修复），均已推送 `origin/main` 并核对远端一致；本报告作为后续文档提交推送，最终 `origin/main` HEAD 见收尾 `git ls-remote` 核对（不提交数据/权重/日志/逐图证据，不强推）。

## 8. 限制、未验证与下一最小步骤

- 未达标：非真人拒识 holdout 23–22/32=71.88%/68.75%（<95%）、总 87.50%/86.25%；challenge 真实人期望判定覆盖 dev 41/51=80.39%、holdout 25/34=73.53%（<95%），部分类别（dolls/sculptures、hard_true_wearing、face_shields 等）仍弱；未找到不依赖 holdout 调参的通用修复。
- 标签/口径：3 个 val 标签/边界候选待人工仲裁（`HY4-N-721`、`HY4-N-701`、`HY4-N-684`）；train 中透明护目镜/普通眼镜需人工复核队列 105 条；20 条 train 无单脸裁片未进入训练（19 wearing）；无全新独立盲测，S2 为 val 选择结果偏乐观。
- 未验证/限制：video 真实片段结果见 §3.6（部分 clips 因无脸/暗光覆盖率为 0，仅报告不调阈值）；跨设备 GPU 存在边界判定漂移 2/150；未做远程部署/SSH/多人/身份/实时监控；未验证 TensorRT/CUDA face 后端（依赖缺失，未安装新依赖）；缓存清理仅审计未删除。
- 下一最小步骤：先人工仲裁 3 个标签边界候选与复核 105 条 train 弱提示/修复 20 条裁片几何；在不使用历史 test/holdout 调参前提下，收集/冻结新的本地合规独立验收证据（需另行授权）；再评估 S2/S3 候选与 face 后端提速；默认 production 权重不变，任何升级须新预登记与独立验收。

## 9. 证据索引

- 协调板：`.cache/dataset_work/temporary/r6_coord/lead.md`、`engineering.md`；各 W01–W10 证据在 `.cache/dataset_work/temporary/r6_coord/lead/<R6-*>/`（REPORT.md、JSON/CSV、脚本、日志）。
- 协作组证据：`.cache/dataset_work/validation/r6/`（R6-02_assets、R6-02_loader、R6-08_pybackend、R6-08_server、R6-08_web、R6-08_docs_cache、R6-02_audit、manager、最终独立验证 verify）；`weights/README.md`、`weights/manifest.json`。
- 主经理：配置 `configs/experiments/round6/r6_s1_combo_hn_photosem_s123.yaml`；代码 `scripts/course1000_experiments.py`、`tests/test_r5_e07_runner.py`（R6ComboRecipeTests）；预登记与评估日志 `.cache/dataset_work/temporary/r6_coord/lead/manager/`、`results/course1000_r5_e12_r6_combo_hn_aug_s123/`、`results/course1000_r5_e07_augment_v1_s42/`；候选/对照证据 `.cache/dataset_work/temporary/r6_coord/lead/manager/{ens3_binary60_rev_on_val_final_code,final_prod_val_cpu,final_prod_val_gpu,challenge_prod_cpu,challenge_ens3_final_code}`。
- 本机日志：`docs/change_logs/2026-12-19-12-round6-delivery.md`；根 `AGENT_HANDOFF.md` 顶部条目。
