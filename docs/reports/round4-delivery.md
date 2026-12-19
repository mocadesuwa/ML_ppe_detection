# 护目镜识别 Round4 交付报告（2026-12-19）

> Round10 退役注记（2026-12-19 北京时间）：视频模块已按用户决定彻底下线并归档至 `.archive/video/round10/`；本文保留当时历史事实与数据，不再作为现行操作/入口。

本报告汇总 Round4 经理（OpenCode DeepSeek V4.1 Flash 1214 MAX）与工作组（`opencode` / `opencode-go/deepseek-v4.1-flash`，关键任务 `variant=max`）的执行结果。仅本机执行，未做远程部署/SSH；生产与回滚权重未替换。过程证据在本地忽略目录 `dataset/interim/codebuddy1/round4/`，逐图清单/原图/权重/日志不纳入 Git。详细阶段记录已追加到 [goggles-next-iteration-progress.md](goggles-next-iteration-progress.md)。

## 1. 里程碑结论

| 里程碑 | 状态 | 核心结果 |
|---|---|---|
| M3 真人有效性与误判治理（Round4 续作） | **负实验已回退，默认基线保持 M3b** | 训练 CPU 轻量 513 维逻辑回归真人有效性头（+COCO 人物辅助特征）。M2 dev 已纳入训练后非真人拒识 48/48，但 **M2 holdout 仅 28/32（87.50%）**，仍有 4/32 非真人给出 verdict（3 `not_wearing`、1 `wearing`）；course1000 test 的 7 张 `non_real_person` 误拒经独立探针证明仅 **2 张为 learned-only**，另 **5 张为 M3b 确定性规则既有**；回退后 HEAD M3b 在 M2 holdout 为 23/32 拒识、9/32 verdict，course1000 train 624 张有框真人中 21 张（3.37%）被确定性门控误拒；面屏/口罩 dev 4/9、holdout 4/6 误判 wearing 未根治。候选未采纳，代码恢复 HEAD，负实验证据归档。 |
| M4 训练与模型选择 E00–E06 | **验收完成；候选未达发布目标，不替换生产** | 7 次真实 CUDA 训练（RTX 3060 Laptop 6GB，显式名称前台 `--start`）：E01–E04 各 1 次、E06 三种子 42/123/777。最终选定 **E06 seed123**：val 136/150（90.67%，覆盖 148/150，佩戴 P 51/55=92.73%、R 51/61=83.61%、F1 0.8793，未佩戴误报 4/89=4.49%）；封存 test 仅最终预登记后评一次：**117/150=78.00%（错 33）**，覆盖 133/150，147 可解码分母 117/147=79.59%，佩戴 TP46/FP9/FN20，P 46/55=83.64%、R 46/66=69.70%、F1 76.03%，未佩戴误报 9/84=10.71%，3 张 >8MiB `input_rejected`（HY4-N-788/790/791，均期望佩戴）。权重 `results/course1000_e06_seed123/formal/weights/best.pt`，SHA-256 `d863fb2574ab3ebdc289196de4d6259e243afe058b1c02d7ac53b653ef593bff`，**未复制到 weights/、未发布**。provenance HOLD 已补跑净代码 `db7a...` val 并关闭为 PASS_WITH_DOCUMENTED_WARNINGS。 |
| M4 错误案例诊断 | **完成** | val 14 错 / test 33 错逐例归类；test 9 个未佩戴→wearing 误报（太阳镜 4、普通眼镜+口罩 2、透明/运动眼镜 2、姿态 1），20 个佩戴漏判（透明护目镜 14、着色/专用 4、复合 PPE 1、历史黑白 1）；5 条 test `non_real_person` 均为真实人物误拒。val→test 误差差约 10pp 来自拒识/覆盖率；3 张 >8MiB 仅诊断缩图（2 张变正确，不改官方上传契约与 117/150 口径）。 |
| M5 单人短视频引擎（合成回归） | **完成（仅合成 M5b 回归，不冒称真实验收）** | 修复视频层 fallback：clip14 丢失人脸恢复、clip20 启动短噪、clip28 近全画幅假脸门控降 unable；M5b 总体匹配 23/28→25/28，全部检查 23/30→26/30，时间线不变量 28/28，非真人不得判未佩戴 1/2→2/2。clip21（推理绝对 box_min 阈值）、clip24/25/26（模型/校准敏感）保留限制。独立 verify_M5 重算 0 差异，142 tests OK。 |
| M5 真实连续短视频采集与验收 | **完成并有明确缺口/限制** | 合规采集 30 个输入 = **28 段有效真实连续单人视频 + 2 个异常输入**（Pexels License，30 唯一组/源 ID，逐段许可证据 30/30；快照为 `r.jina.ai` Markdown，非原始 HTML，且单评审后由独立目视复核）。类别实际：wearing_throughout 5/5、not_wearing_throughout 5/5、put_on 5（多 1）、take_off 3（缺 1，真实缺口）、head_turn 3/3、ordinary_glasses 3/3、lighting 2/2（均无可靠人脸）、no_person/non_real 2/2、decode_anomaly 2/2。默认 5 FPS/hysteresis 全量 28 段（1902 帧）：原清单 acceptable **25/28（错 clip13/14/19）**、strict primary **24/28（另 clip20）**、异常拒绝 2/2、时间线不变量 28/28、明确未佩戴保真 18/18（严格区间 100%）、wearing-only 85.11%（96939/113899 ms）、unable-only 95.28%（64650/67850 ms）；clip25 有 3.2s 假 wearing（12 帧，2 帧由 fallback 采纳）、clip28 1/91 原始帧 not_wearing 被聚合抑制。独立审计建议修订 7 段期望（clip05/11/12/13/14/19/24），修订口径敏感性 acceptable 26/28（仅 clip14 因容忍 unable 转可接受，不是模型修复），primary 仍 24/28；clip20 原 acceptable 列表过宽仍暴露 4.76s 假 wearing。 |
| M5 真实视频 Web 与缺陷修复 | **验收通过（本机）** | 修复 `M5WEB-DEFECT-01`（队列满大上传 Chrome 收到 Connection Aborted）：`server/src/http.ts` 新增 rejectJson 排空/丢弃请求体并完整写出 503 JSON，超时/丢弃上限保留；独立复验关闭，Python 142 OK、Node server 31/31、web 7/7、主验收 10/10 场景 256/256 断言。真实片段 Web 验收 11 段（8 类）1119/1119 断言，与直接 GPU 引擎 11/11 语义严格一致；Web 清单口径 acceptable 8/11、primary 7/11，失败/风险如实展示。 |
| 独立复核与 provenance 整改 | **完成** | verify_M3、verify_M4_data、verify_M4_results、verify_M4_provenance、verify_M5、verify_M5_real、verify_M5_web_fix、M5_real_audit 均完成。M4 跨组 test 访问边界（M3 组于 09:04–09:05 评估过 course1000 test，早于 M4 预登记；M4 未引用其产物）及 E04/E05 临时推理 provenance 已更正：净代码 `db7a3d18...` 下 6 项 val 补跑与旧结果逐行/概率 0 差异；HOLD 关闭为 PASS_WITH_DOCUMENTED_WARNINGS。 |
| R5 数据整理只读准备 | **已登记并启动只读盘点/设计** | 扫描：`dataset/` 62,198 文件/11,710 目录，表观 10.805 GiB、硬链接去重估计 9.927 GiB；20 个 codebuddy 目录；course1000 前缀 672/28/300 核实；`dataset/dataset/interim/codebuddy18/work` 空树；`dataset/README.md` v3 过时；`.cache/course300` 28 张硬链接引用不可清；设计组完成映射 schema/风险/只读 dry-run（14/14）。本轮未移动/删除任何真实数据；正式迁移留 Round5 R5-01 分片完成、唯一负责人合并后执行。 |

## 2. 未达标、阻塞与风险

1. **M4 模型性能不足**：test 端到端 78.00%、佩戴精确率 83.64%、召回 69.70%、F1 76.03%、未佩戴误报 10.71% 均未达建议目标；val→test 域差明显，候选只保留结果目录，不替换发布权重。
2. **封存 test 边界**：M4 自身仅在预登记后评估一次，未用于选模/调参；但 M3 并发组早于 M4 预登记评估过同一 course1000 test，且 M3 回退决策部分依赖该结果。Round4 层面不可宣称 test 全局封存未用，须在下一轮保留独立新验收集。
3. **M3 确定性误拒与面屏/口罩**：HEAD M3b 对 course1000 test 5 例真实人物 `non_real_person` 误拒；train 624 中 21 例（3.37%）门控误拒；M2 holdout 非真人仍有 9/32 verdict；面屏/口罩 wearing 误判未解。本轮未据 test 调阈值；需新 train-only 数据与规则/模型重构。
4. **M5 真实视频**：采集缺口 `take_off 3/4`、光照 2/2 无可靠人脸；单评审标签由独立目视审计补充，12/28 有轻微/待修订条目（7 段建议修订已被敏感性重算，不改冻结采集清单）。真实视频失败 clip13/19（模型语义）、clip14（小脸/宽景检测与 2000ms 边界）、clip20（侧脸假 wearing 4.76s）、clip25（暗剪影假 wearing，fallback 可部分收紧但主需推理/模型）、clip28（单帧原始 not_wearing 被聚合抑制）、clip11（2 FPS 覆盖不足）；clip24/25/26 模型对低分辨率/亮度/编码敏感。默认 5 FPS 仍推荐，2 FPS 不等价。
5. **GPU/CPU 设备**：M4 7 次训练使用 CUDA:0；M5_real_fps GPU 实测 `cuda:0`（峰值分配约 41.7 MiB、整卡 1004–1639 MiB、util 均值 4.5%/峰值 53%）；M5_real_web 正式入口 GPU 610/790 帧、显存峰值 1536/6144 MiB；M5_real_diagnosis 分类探针 CUDA:0。OpenCV DNN 人脸检测、反向模型（源码固定 CPU）、解码/编码、Node/Chrome 与纯 JSON/静态/测试任务保持 CPU 并限线程；M5_real_fps 未跑全量 28 段 FPS/确定性，M5_real_web 仅 Web 覆盖 11/28 有效真实段，耗时受并发影响不作独立性能基线。
6. **归档与数据目录**：`.cache/course300` 被 28 条冻结记录引用且有 `previous17` 依赖，不能清空；同卷 `.archive` 移动不增加物理空闲，只减工作区逻辑字节；`codebuddy18/work/street_work/home` 107 条长路径异常；`dataset/README.md` 旧 v3 待 R5-01 更新。
7. **文档/流程 WARN**：test one-shot 仅流程与磁盘证据无代码锁；阈值 wearing 0.70/not_wearing 0.50 在源码未在 YAML；E01 vs E02+ workers 差异、E04 in-sample 困难样本仅 7 样本/8 副本；历史 commands 时间记录差异；既有受保护旧未提交改动与未跟踪 `docs/plans/`、`yolov8n.pt` 保持原样。

## 3. 本机资产索引（均在 Git 忽略/未跟踪区域，不提交）

- 数据：`dataset/processed/course1000_v1_20261219/`（冻结）、`dataset/processed/course1000_v1_20261219_yolo/`（派生训练视图：997 硬链接 + 3 TIF→PNG）、`dataset/processed/challenge200_m2_20261219/`、`dataset/processed/course300_20261216/`。
- 权重：发布/回滚 `weights/`（SHA 见下）；M4 候选 `results/course1000_e06_seed123/formal/weights/best.pt`（SHA `d863fb25...`，未发布）；E01–E06 全部结果在 `results/course1000_e0*/`。
  - face `weights/yolov8n-face.onnx` `fd27189bfe5750a017648445700473459a6d02e7c3b0a3bfd8a54af77dd3b046`
  - classifier `weights/goggles-yolo11n-cls-course300.pt` `23f84b58eb3cd3c6a9891d3d1984ccce5386f0c2bef9301c09a919a4581bdac3`
  - reverse `weights/goggles-reverse-type.pt` `18df0912d5d5037dec57cbb7f0d3f299c2b4741dc6f268f36928be3064e52626`
  - rollback `weights/goggles-yolo11n-cls-reverse-v1.pt` `2488feb304b0188dd86dff4216cb8c91b796bd2aff7353e8328df4fcb9843645`
- Round4 证据：`dataset/interim/codebuddy1/round4/{M4_train,M3_validity,M3_residual,M4_error_analysis,M5_engine,M5_web,M5_web_fix,M5_realvideo,M5_real_eval,M5_real_audit,M5_real_rescore,M5_real_diagnosis,M5_real_fps,M5_real_web,verify_*,docs,manager,dataset_prep_scan,dataset_prep_design,dataset_prep_staging,docs_draft}/`。
- 本机日志：`docs/change_logs/2026-12-19-07-round4-delivery.md`（北京时区，git 忽略）。

## 4. Git 分支、提交与推送

- 基线 `cd20678`，分支 `main`，远端 `origin`（https://github.com/mocadesuwa/ML_ppe_detection.git）；未强推、未提交数据/权重/证据/日志。按阶段选择性提交并 push，每次 `git ls-remote origin refs/heads/main` 与本地 HEAD 核对：
  - `614d596` Add course1000 training experiments and configs
  - `0a5a6f0` Harden video engine fallback and hysteresis startup
  - `370786f` Fix early JSON rejection for slow uploads
  - `ffec11c` Sync explicit experiment naming documentation
  - 本次文档提交：Document round4 training, video and misjudgment results（实际哈希以 `git log -1` 与最终回报为准）
- `README.md`/`configs/README.md` 仅暂存 Round4 命名同步 hunk，原有未提交清理改动仍保留在工作区未暂存；`docs/plans/`、`yolov8n.pt` 未跟踪保留未提交。
- 回滚：生产回滚沿用 `docs/releases/production-2026-12-16.md` 与 `production-2026-12-09.md`（未实际触发）；M4 候选不发布，回滚无需切换权重；代码可按上述提交回退；数据归档均后置 R5 可逆清单。

## 5. 验证命令与结果

- Python 回归 `.venv\\Scripts\\python.exe -X utf8 tests/run_regression.py`：当前滚回/合并后 **142 tests OK**（多处独立日志：M4 provenance、verify_M4_provenance、verify_M4_results、verify_M5_web_fix、M5_web_fix；`tests.test_course1000_experiments` 7 tests OK）。
- Node：`npm --prefix server test` **31/31**、`npm --prefix web test` **7/7**、`npm --prefix server run check` 与 `web run check` 通过；dist 构建一致。
- 浏览器：M5 Web 修复后正式入口 Chrome 主验收 **10/10 场景、256/256 断言、all_passed=true**；真实视频 Web 11 段 **1119/1119 断言** 与直接 GPU 11/11 语义一致；仅本机 Windows Chrome headless/CDP。
- 验证/复核状态：M4 训练与结果指标独立重算一致；provenance 整改 6 项 val 新旧 0 差异；M5 引擎/Web/真实视频独立复核均已完成；M3 负实验与回退指标独立重算 0 差异；未跑项（远程部署、其他浏览器、60s/100MiB 慢网、全量 28 段所有 FPS、模型发布替换）明确未算通过。

## 6. 下一轮（Round5）已登记

详见 `docs/plans/goggles_round5.md` 与 `AGENT_HANDOFF.md`：R5-01 数据整理（分片 A–D 只读暂存进行中，唯一负责人后续执行可逆迁移）、R5-02/03 分布与机制/E07–E12 设计、R5-04 分片 A/B/C 合规候选 ~250、R5-05/06 按证据串行训练且不自动替换生产权重、R5-07 真实视频优化与进度展示、R5-08 工程精简和版本管理。
