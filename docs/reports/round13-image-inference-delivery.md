# Round 13 图片推理评估、最小改动与冲突标签清洗交付报告

- 规范版本：`docs/agent_development_standard.md` v1.0（2026-12-19 北京时间）；基线 `main=fcd7d8f27bcf338bbfbdcb616ae33ca44f05a1ad`；当前代码提交 `2f9f661d8b01924bca47010af8e747bb4eb50ed1`（`feat(round13): rescue eye-occluded wearing and adjust reverse protection`，已 push，`origin/main` 与本地一致）。
- 唯一真实入口：`src/inference/goggles_yolo.py` 的 `create_inference_pipeline("cpu")`；默认权重未变：face `fd27189b…`、E06 seed123 `d863fb25…`、reverse `18df0912…`、manifest `0bead1ac…`；未训练、未换权重、未改冻结 dataset/originals/test、未读 challenge holdout；仅本机已有合规素材，无外采/下载/视频恢复/新常驻模型/远程部署。
- 最新用户优先约束：**仅保留二分类 `wearing` / `not_wearing`**；按 C 组 19 条冲突标签整条隔离并落地版本化工作集；后续统一使用过滤后 `val147` 作主比较、旧 `val150` 仅历史参考；不重训、不换权重、不新增重计算（除 C 补齐 val 的少量轻量推理）；所有增益以同分母比较，不把删样本算作提升。
- 本机临时证据根：`.cache/dataset_work/r13/`（Git 忽略；逐图/可视图/权重/日志均不入 Git）。

## 1. 执行摘要

- 本机真实 CPU 复验（提交 `2f9f661`，线程 2/1，单任务）：旧 `val150`（原冻结历史参考）正确 136→**139/150**、拒判 2→1、TP 51→54、未戴 FP 4/89=4.49% 不变；过滤后 `val147` 固定同图主比较正确 135→**138/147**、拒判 2→1、佩戴召回 51/59→**54/59（91.53%）**、未戴 FP 4/88=**4.55%**（仍超过 4% 换算门槛 ≤3/88=3.41%）；补齐后 `filtered_binary_v2` 的 `val150`（固定147 + 3张本地原候选池替代图）基线 138/150（TP53/61=86.89%、FP4/89=4.49%）→最终 **141/150（94.0%）**、拒判1、**TP56/61=91.80%**、P93.33%、F1 92.56%、未戴 FP 4/89=4.49%（换算门槛正确≥138 PASS、召回≥55/61 PASS、未戴FP≤3/89 FAIL）；3张新替代图基线与最终均正确（2 wearing/1 not_wearing），未参与选图/调参；固定147与补齐150的最终-基线增益均为+3正确/+3TP。
- PPT 主分母（真值来自既有审计目视归类，非独立外部金标准）：原照 12/20 拒判3→**13/20 拒判1**；显示版 13/20 拒判3→**14/20 拒判2**；同源 label 一致 17/20→**18/20=90%**（reason 一致 19/20=95%）。目标“正确≥17/20、显示版拒判≤1、同源一致≥19/20”均未达；M18 原照仅由拒判变为误判佩戴，未计入正确提升。
- challenge dev120：总正确 93→**95/120**，非真人 dev48 拒判 47/48 不变（唯一漏放非真人样本不变），真实组 hard_true_wearing 2→4/9，human reject 21 中 16 正确不变；未触发新的面屏误报（wearing 阈值采用 0.60 而非 0.55 的原因见 §5）。
- 仅改动 3 项最小运行时规则/阈值（§6）：反向排除强佩戴保护 0.995→0.75；眼遮挡门控仅在分类器明确判佩戴时放行、否则维持 `eye_occluded`；wearing 阈值 0.70→0.60（not_wearing 0.50 不变）。权重、默认设备、输出字段、门控其余逻辑、裁剪与重试几何不变。
- 门控/反向整体关闭、扩展裁剪、单次阈值/阈值窄窗拟合、焦点/CLAHE、历史分类器/历史补检等均无净收益或存在安全退化，未采用（§5、§7）；历史与旧版无收益记录如实保留。
- 完整 Python 回归 `tests/run_regression.py`：**Ran 286 tests，OK**（exit0，25.901s，`D/manage/python_regression_m4.log`）；`scripts.verify_r5_assets --root .`：**exit0，checks 9/9 pass，issues 0，warnings 0**，checksum 3419/3419，冻结/权重/归档均未变（`D/final/verify_r5_assets.log`）。规则/数据清洗/回补与真实加载核验见 §4、§8；百图成功 100/100（§7）。

## 2. 协调、CPU 约束与路径事件

- 全局并发：4 经理（A/B/C/D，同款 OpenCode Go DeepSeek V4.1 Flash 1214 Max）+ 最多 11 员工 ≤15；D 另派 2 名员工（W01 基线/M1、W02 候选），A/B/C 各 3 名员工，各组完成即释放；D 为唯一总交付与正式代码/文档/Git 写者。
- CPU 新约束落实：全项目同时最多 1 项本机 CPU 重计算，由 D 在 `D/CPU_SCHEDULE.md` 统一排期；发现旧并行后停止新增重活，已运行任务自然完成落盘（B 四方案 fallback 完成后不再重跑；W03 扰动仅完成 PPT 部分，val/dev 扰动标未验证/延后；A 历史/消融、W01 基线、W02 探针均在已落盘后停止）；后续仅 D 最终评测/回归/资产校验/补齐 val 的轻量推理串行短时执行。
- 路径事件如实披露：曾发现拼写错误外部根目录 `F:/ML_ppe_detection`（少 `at`）出现 B/A 临时空目录或失败尝试文件；A 误建空脚手架/空日志/空 tar 后自清（无数据/权重/代码/证据外流），B 旧失败尝试文件已核对无有效结果后清理，错误根无 A/B 文件/进程残留；所有正式产物与汇总只使用正确根 `F:/ML_ppe_detectation/.cache/dataset_work/r13/`，正式仓库/权重/数据集未受影响。

## 3. M0 基线对齐与 M1 诊断

- 统一口径：A `e06_current`、B 独立 `baseline_reference`、D-W02 轨迹、D-W01 独立基线在 316 个标注样本（PPT46+val150+dev120）上逐项一致；PPT 审计历史 23/23 原图与显示版、val150 150/150 与历史结果 label/reason/probability/face_box 0 mismatch。D-W01 真实入口基线百图（旧 val150 前 100）100/100 成功。
- 现役基线（旧口径）：PPT 主原照 12/20（拒判 3）、显示版 13/20（拒判 3）、同源 label 17/20；val150 136/150、覆盖 148、TP51/FP4/FN10/TN85、P 92.73%、R 83.61%、未戴 FP 4/89=4.49%；dev120 总 93/120、非真人 dev48 拒识 47/48、human verdict 30/51、human reject 16/21；input10 无标签仅逐图预测（2 wearing/5 not_wearing/3 unable）。
- M1 分析：38 条二元错判中 25 条分类器置信≥0.90，说明错误主要是高置信语义/裁片敏感而非单纯低置信；高置信错判与假阳/假阴详见 `D/W01_M0M1/REPORT.md` 与逐图 CSV（本机）。拒判审计：PPT 中一处 `eye_occluded` 为目视可判断佩戴的疑似误拒（触发 `dark_eye_profile` 规则），两处 `face_too_small` 属边界/保守合理拒判；旧 val150 两条低置信拒判均为期望佩戴。反事实分类显示：眼遮挡门控若整体删除会使 dev 侧脸/遮挡 expected-unable 集体漏放，因此采用“仅明确佩戴分类放行”的选择性保守方案。
- 概率校准（旧 val150 分析，不部署）：ECE10≈0.0589、MCE≈0.496、Brier≈0.0574、LogLoss≈0.254；分箱显示高置信尾部存在错判；5 折 out-of-fold Platt 可降 ECE 但 Brier/AUC 未同时改善，Isotonic 更差；不保存校准模型、不产品化、不据此改权重。
- 独立真人复审仅低优先可行性评估：本轮时间与授权下未实施新的独立外部真人金标准复审；PPT 既有审计目视与 C 辅助目视均是本地辅助依据、非独立盲测金标准，按原标签/既有审计口径报告，不将辅助目视当训练真值或删除依据（冲突标签仅按用户明确决定隔离）。

## 4. 冲突标签清洗与版本化二分类工作集

- 依据 C `hard_cases_label_conflicts.csv` 19 条（C 表与逐图表交叉一致）：train 16（wearing→普通镜/太阳镜/面屏/推额等 15 条 + not_wearing→透明护目镜 1 条）、val 3（wearing 2 条 + not_wearing 1 条）。逐条按 uid/key/split/label/SHA 与源 manifest 核对，并重算 19 张原始文件 SHA 与 C/源 manifest 全部匹配；整条隔离，不改标猜测、不留空标负例。
- 版本 `r13_filtered_binary_v1`（`.cache/dataset_work/r13/filtered_binary_v1/`）：
  - 保留 train **684**（wearing 308 / not_wearing 376）+ val **147**（wearing 59 / not_wearing 88）= **831** 行（train+val工作集）；连同封存未动 test150 的逻辑中间版为 981（test 未读取/未输出/未重分）。
  - 18 条 C uncertain 不因存疑额外剔除，全部保留（train16/val2）；原 uid/key/group/group_key/分区与其余标签保留；组分配不重分，剔除后保留组 train620/val142（单成员排除组整组移除17个，仅记录不重组）。
  - 产物：`manifest.csv`（SHA `37d3d732…70ade`）、`excluded_conflicts.csv`（SHA `dc7de362…538d22`）、`groups_filtered.json`、`working_set.json`（源 manifest SHA `8dab27f2…16f0eae`、C 冲突文件 SHA `b750314c…48c2e`）、`README.md`、受控 `loader.py`、`verification.json`。
  - 受控加载/防回退旧目录：`loader.py` 从 `working_set.json` 校验 manifest/排除清单 SHA、只允许 train/val 与二分类标签、拒绝任何 test 行、显式检查 19 条排除 UID/key/SHA 残留必须为0；实际加载校验：loaded_ids=831、unique uids=831、train684、val147、计数 train:308/376、val:59/88、所有加载行原图路径存在、excluded_rows=19、residue=0、test_split_rows=0；val147 ID 集合 SHA 已记录。后续训练/评估入口必须显式使用该工作集目录/loader 或校验通过的清单，不得静默回读旧冻结150当主比较。
  - 恢复方式：正式 dataset/originals/原图未修改、未删除；停用该工作集并显式指向原 `dataset/goggles/manifest.csv` 即可回到旧参考；未来如需恢复某排除样本须经新版本审核并重建，不原地改正式数据。
- 过滤后主比较（同分母，沿用缓存回算，无新增重算）：旧150仅历史参考；基线 E06 在过滤147为 135/147（较旧150少1张期望未戴正确、TP不变51）；最终 `2f9f661` 在过滤147为 138/147、拒判1、TP54/59=91.53%、FP4/88=4.55%、P93.10%、F1=92.31%。门槛按原百分比换算：正确≥ceil(147×92%)=136（PASS），佩戴召回≥ceil(59×90%)=54/59（PASS），未戴FP≤floor(88×4%)=3/88=3.41%（FAIL，4>3）。基线三轮门槛均为 FAIL。候选与门控的 val147 全表见 `D/FILTERED_VAL147_COMPARISON.md` / `filtered_val147_comparison.json`；与 C 冲突/uncertain 核对：被修复的候选样本与 val 冲突3条/uncertain2条无重合，删冲突后同分母基线135→最终138、TP51→54，结论稳健不依赖冲突样本。

## 5. M2 组间汇总与 M3 最小改动筛选

- B 裁剪稳定性：current 与源码还原254/254像素一致；四方案旧150 current136 vs ext_eye132/forehead131/upper129；过滤147 current135 vs 131/130/128；PPT/显示/dev均无净提升；PPT扰动 actual current 91/100、boxheld94/100，val/dev扰动因CPU约束未跑（标未验证）。结论保留 current 单次裁剪，不引入扩展裁剪/多TTA。
- C 样本与可行性：850张779组已复核（train634/val145，跨区0），类别计数与冲突/uncertain见 C/SUMMARY.md；二分类为唯一主目标，原三/四/六分类证据显示 val 太阳镜等细类样本少、仅作可行性记录，按最新决定不做多分类。
- A/W01/W02：历史 Course300 swap 与完整历史快照预测字段一致，val150 127/150、未戴FP 8/89=8.99%，无净收益；历史 E01/E04 均未同时达标（E01仅PPT原照正确数17/20但拒判2>1、val132/150、FP6.74%），不静默替换权重。门控/反向整体消融均显著安全退化（如 non_real 关闭使非真人拒识47→33/48；全关 dev120 68/120；eye_occluded 全关 dev120 93→87/profile_occlusion 7/12→1/12；size 关闭漏放 nonhuman 至46/48）；反向整体关闭 val147 TP+2但FP4→5，精度降且被保护阈值方案支配。W02 候选与门控全表见 `D/W02_OPTIONS/REPORT.md` 与 `D/FILTERED_VAL147_COMPARISON.md`。
- 采用的三项最小改动（均不训练、不改权重）：
  1. `goggles_reverse.py`：新增 `STRONG_WEARING_PROTECTION = 0.75`，仅将“清晰佩戴预测免辅助镜型否决”的保护阈值由0.995放宽到0.75；反向排除证据阈值0.70与两裁片规则保留，低置信 wearing（0.70–0.75）仍可被辅助镜型否决。
  2. `goggles_rotation.py`：当有效性门控原因为 `eye_occluded` 时，先用同一裁剪调用分类器；仅当分类器明确输出 `wearing`（达到当前阈值）才放行该分类并继续常规反向流程，否则保持原 `eye_occluded` 拒判（不删除门控，不改变 non_real/low_quality/face_too_small）。
  3. `yolo_labels.py`：`WEARING_CONFIDENCE` 0.70→0.60，`CLASSIFIER_CONFIDENCE` 0.50不变。采用0.60而非0.55：0.55虽使过滤147正确+1、TP+1，但会把 challenge dev120 面屏仅样本从拒判改成错误佩戴（两分数边界差值仅约0.001，脆弱且引入安全风险），0.60在dev保持95/120且不新增该误报。
- 明确不采用（含旧优化无收益）：扩展/上半脸裁剪（B）；反向整体关闭；反向证据阈值0.30窄窗（仅靠单样本边界激活且过滤147召回未达）；wearing 0.55；关闭/放宽 retry、rotation、dark_eye、low_quality、non_real 门控；关闭 focus 或 CLAHE（dev 真实/非真人退化）；历史分类器换权重/E01/E04/补检/头框/YuNet/旋转对齐/双裁反向/裁剪增强训练等（历史日志与 A 对照均无净收益或安全退化）。这些旧优化不纳入本轮最小实现。

## 6. M4 实施、测试与 Git

- 修改（提交 `2f9f661`，7 路径）：`src/inference/yolo_labels.py`、`src/inference/goggles_reverse.py`、`src/inference/goggles_rotation.py`、`tests/test_goggles_yolo.py`、`tests/test_validity_governance.py`、`weights/README.md`、`docs/round7-demo-guide.md`。未改权重、有效门控其他分支、裁剪几何、重训数据、服务/前端接口；更新当前阈值/保护/眼遮挡行为的测试（阈值边界、反向保护边界与低置信仍否决、眼遮挡拒判保留与明确佩戴放行）及当前文档说明；历史记录未改写。
- 定向测试与完整回归：`unittest` 定向通过；`tests/run_regression.py` **286 tests OK**（exit0，25.901s，`D/manage/python_regression_m4.log`）；代码在提交前后一致。无训练、无 `--start`、无 GPU 任务。
- 资产校验：`scripts.verify_r5_assets --root .` exit0，9/9 pass，issues0/warnings0，dataset 3420 files/44 dirs、checksum3419/3419、冻结快照8/8、weights 4者SHA一致、归档校验通过；默认权重未变。Git 提交已推送并核对远端与本地一致，historical/weights/data 均未入库。

## 7. M5 真实 CPU 最终验证（提交 `2f9f661`）

- 评测命令：`D` 复用 A 统一样本索引，真实 `create_inference_pipeline("cpu")` 串行 **322 唯一文件**（PPT46+val150+dev120+input10；`GOGGLES_CV_THREADS=2`、`GOGGLES_TORCH_THREADS=1`，wall 65.423s，exit0，权重前后SHA一致，runtime `course1000-e06-seed123-demo / course1000_v1_20261219 / cpu`），结果 `D/final/run/{summary.json,per_image.json,per_image.csv,build.log}`。
- 目标与结果（过滤后主比较 + 旧历史参考）：

| 指标 | 最终结果 | 目标/换算 | 状态 |
|---|---:|---|---|
| 过滤后 val147 正确 | **138/147=93.88%**（基线135/147，+3） | 原92%→≥136/147 | PASS |
| 过滤后 val147 佩戴召回 | **54/59=91.53%**（基线51/59=86.44%） | ≥90%→≥54/59 | PASS |
| 过滤后 val147 未戴FP | **4/88=4.55%**（基线同4/88） | ≤4%→≤3/88=3.41% | FAIL |
| 旧 val150（历史参考） | 正确139/150、拒判1、TP54/61=88.52%、FP4/89=4.49% | 原≥138/150、R≥90%、FP≤4% | 正确PASS；R/FP FAIL |
| PPT 主原照 | **13/20**，拒判1（基线12/20、拒判3） | 正确≥17/20且拒判≤1 | 正确FAIL/拒判PASS |
| PPT 主显示版 | **14/20**，拒判2（基线13/20、拒判3） | 正确≥17/20且拒判≤1 | FAIL |
| PPT 原图↔显示同源 | label **18/20=90.0%**；reason 19/20=95%；label+reason 18/20 | ≥19/20（95%） | FAIL（label） |
| challenge dev120 | 总正确**95/120**；非真人 dev48 拒识47/48；human reject 16/21；human verdict 32/51 | 披露/不作新盲测 | 不适用 |
| input/ 现有10张 | 10/10成功；2 wearing/5 not_wearing/3 unable（无标签） | 如实披露 | — |
| 补齐后 val150（v2，固定147+3新替代；补齐后对照） | 基线138/150（TP53/61、R86.89%、FP4/89=4.49%）→最终**141/150（94.0%）**、拒判1、TP56/61=91.80%、FP4/89=4.49% | 原口径：正确≥138/150、R≥90%（需≥55/61）、FP≤4%（允许≤3/89） | 正确PASS / R PASS / FP FAIL |
| 百图成功（v2 val按uid前100，真实CPU入口） | **100/100成功（exit0）**，0异常，source SHA全匹配，与缓存final 100/100一致，CPU，墙钟16.936s | 100/100（100%） | PASS |

- 逐图可视化：self-contained HTML `D/final/visual_report.html` 含 PPT 20 对原图/显示裁剪/眼部裁片/基线↔最终结果与错误转移、B四方案逐图结果、过滤 val147 最终9例错误图、旧优化无收益表、冲突清洗与补齐版本记录；仅本机证据，不入 Git。
- 旧150/过滤147差异来源已拆清：过滤删除3条冲突中1条原基线正确样本使同分母基线136→135，模型规则在同147上带来真实+3正确/+3TP；未将删除计作提升。补齐后 val150（v2）同集基线与最终差同为+3正确/+3TP；旧150、固定147、补齐150三个口径已分列，不以母集更换计作提升。val147未戴FP仍4例（4.55%>4%）及补齐150未戴FP4/89=4.49%（允许≤3/89）为目标未达主因；PPT高置信普通镜误报/透明镜漏判/额头误判仍未解，诚实保留失败。
- 补齐后新 val150 对照与固定147同图对照见 §8；不根据模型表现挑图/改标。

## 8. 冲突剔除后的原候选图补齐（r13_filtered_binary_v2）

- C 组从本机原候选池交付 19 张替代（`C/replacements/`，manifest/per_item_evidence/SUMMARY/license_evidence/audit/build.log）：**train 15 wearing + 1 not_wearing、val 2 wearing + 1 not_wearing**，与缺额完全一致，无正类缺口/无近似比例偏差；其中 train 负例来自原 backup45 train 池，其余来自原 R5-04 候选池（未新增下载、未使用冻结 course1000 任何图、19条排除、18条uncertain、挑战/PPT/派生增强或被拒隔离池；backup45 的 test-split 备份未打开图片，仅用既有元数据做去重比对）。
- D 独立复核（`D/manage/integrate_replacements_v2.py`，exit0）：19/19 源/交付副本 SHA-256 实算匹配；独立重算 dHash64 与 C 一致且与冻结 1000 最小距离 11–21（全部>6）、选定之间最小 18（>6），精确重复0；19 个 group_key 与保留 train620/val142、排除19、冻结1000（含test只读元数据）、challenge 及彼此均冲突0，无跨分区；许可/来源/作者/署名/证据路径字段完整（12 项不需署名、7 项需署名保留 author/credit/source/license；少数历史 Public domain 源站作者为空按原样保留并标注未编造）；目视审核 PASS；val 3 张训练/选模暴露审计（扫描 21690 文本文件）为 `PASS_VERIFIED_NO_TRAINING_SELECTION_EXPOSURE`，未用于 E06/E01/E04/course300/R11/R12；D 复核脚本断言通过。
- 版本 `r13_filtered_binary_v2`（`.cache/dataset_work/r13/filtered_binary_v2/`）：manifest 850 行（train **700**=323 wearing/377 not_wearing；val **150**=61/89）；19 条排除清单从 v1 继承且 SHA 不变；补入19条记录与许可/去重证据见 `replacements.csv`/`working_set.json`；补入原字节副本位于 `v2/assets/`（原候选/冻结原图未改未删）；封存 test150 未读取/未输出/未重分，逻辑总数恢复 **1000**=450 wearing/550 not_wearing（test150未变，仅逻辑计数；工作集只含train/val 850行）。
- 真实加载校验（`filtered_binary_v2/loader.py --verify`，exit0）：`ok=true`；loaded_ids=850、unique uids=850、train700/val150；计数 train:wearing323/train:not_wearing377/val:wearing61/val:not_wearing89；excluded_rows=19、excluded_hits_in_loaded_ids=[]、excluded_hits_in_loaded_shas=[]、residue=0；replacements_expected=19、present=19、missing=[]、overlap_excluded=[]；target_complete=true、deficits_remaining={}；fixed_old_val_ids_n=147 且 ID 集合 SHA 与 v1 相同（固定同图比较不变）；new_val_replacement_ids=3；所有加载行原图/资产路径存在、test_split_rows=0；manifest SHA `8744e8c7…84f224`、excluded SHA `dc7de362…538d22`、replacements SHA `94e7780f…540be`、groups SHA `b441d351…35615`。受控加载/防回退旧目录用法同 v1 loader（SHA/排除/补入/二分类/分区分母全断言），后续训练/评估必须显式使用该工作集目录/loader或校验清单。
- 评测（复用固定147缓存 + 仅3张新 val 替代图做轻量推理，单进程线程2/1，`D/final/backfill_eval.json`；基线策略通过进程内恢复旧阈值/反向保护/关闭眼遮挡放行分支得到，权重/数据未改；不训练/不重压/不按模型表现选图）：
  - 固定147同图比较：基线135/147、TP51/59、FP4/88 → 最终138/147、TP54/59=91.53%、FP4/88=4.55%；与 §4/§7 一致。
  - 补齐后 val150：基线138/150（TP53/61=86.89%、FP4/89=4.49%）→最终 **141/150=94.0%**、拒判1、覆盖149、TP56/61=91.80%、P93.33%、F1 92.56%、未戴FP4/89=4.49%；3张新替代图基线与最终均正确（2 wearing/1 not_wearing）。目标换算（原百分比）：正确≥ceil(150×92%)=138 PASS；召回≥ceil(61×90%)=55/61 PASS；未戴FP≤floor(89×4%)=3/89 FAIL（4>3）。基线本身在新 val150 正确数达138，故正确增益必须与同集基线比较（+3正确/+3TP），未把补入更清晰候选或删样本当作模型提升。
- 限制披露：单审核人目视；train 正例含8张历史 B&W 护目/飞行/赛车防目镜与1张激光反光护目镜（属防护护目镜但改变来源/时代分布）；3张 val 替代为原 R5-04 新原候选，与旧历史val150分布不同，故同时保留固定147同图对照；E06 训练历史曾见16条 train 冲突，本次仅数据隔离，不声称权重影响已清除；test150 仅逻辑计数保留，未打开/未重分。

## 9. 失败、限制、样本偏置与未验证项

- PPT 目标未达：正确数13/20、14/20远低于17/20；显示版拒判2>1；同源一致18/20<19/20。PPT 为诊断/展示审计集，非独立盲测；第16页与17–19页含同一组员多角度/手工裁片派生，真值来自既有审计目视归类，边界样本可能有人眼分歧。
- val未戴FP 4/88=4.55%>4%换算门槛；阈值/反向保护/眼遮挡放行是在本机val/dev证据上选择，未用test/holdout验证，存在小样本阈值边界敏感风险；0.55因dev面屏误报被拒绝，未为凑PPT/val目标采用窄窗阈值或样本特判。
- challenge dev120 非真人仅47/48，历史训练/访问相关非独立盲测；human verdict整体仍弱；未运行新的服务端100图压测/浏览器测试；仅真实Python入口批处理与旧基线百图证据。
- E06 权重训练历史曾包含16条train冲突样本，本次仅做数据隔离，未重训/未换权重，**不能声称权重影响已清除**；清洗版工作集仅用于后续明确加载/对照，不回溯宣称现役模型已重新训练。
- C辅助目视/18条uncertain不作为真值外推；用户决定仅保留二分类，原多分类可行性仅留证据；C补齐19条全部来自本机已有合规原候选池（R5-04+原backup45 train池），来源/许可/署名/组/SHA/dHash/val未训练暴露已核对，无缺口；但单审核人目视、8张历史B&W正例+1张激光反光改变训练来源/时代分布、少数历史PD源站作者为空已原样保留，均作为限制披露。
- 无独立外部盲测；未读取/未改写 `dataset/goggles/test` 150或 challenge holdout；旧历史指标不追溯改写。

## 10. 证据索引（均本机 Git 忽略）

- 协调/CPU排期/状态：`.cache/dataset_work/r13/{COORDINATION.md,STATUS.md,D/CPU_SCHEDULE.md}`。
- 过滤工作集 v1/补齐 v2：`.cache/dataset_work/r13/filtered_binary_v1/`、`.cache/dataset_work/r13/filtered_binary_v2/`（见各自 `README.md`/`working_set.json`/`verification.json`/`excluded_conflicts.csv`/`manifest.csv`/`loader.py`）；C补图需求 `.cache/dataset_work/r13/D/replacement_needs.json`；C候选 `.cache/dataset_work/r13/C/replacements/`（本机）。
- 最终评测/对比/可视化：`.cache/dataset_work/r13/D/final/{run/,backfill_eval.json,top100_final.json,verify_r5_assets.log,visual_report.html}`、`D/filtered_val147_comparison.json`、`D/FILTERED_VAL147_COMPARISON.md`、`D/M2_GROUP_SUMMARY.md`、`D/M0_BASELINE_ALIGNMENT.md`、`D/manage/{python_regression_m4.log,integrate_replacements_v2.log,verify_filtered_binary_v2.log}`；补齐来源包 `.cache/dataset_work/r13/C/replacements/`。
- 组证据：`.cache/dataset_work/r13/A/SUMMARY.md`、`B/SUMMARY.md`、`C/SUMMARY.md`、`D/W01_M0M1/REPORT.md`、`D/W02_OPTIONS/REPORT.md` 及各目录 build.log/逐图本机证据。
- 本机日志与交接：`docs/change_logs/2026-12-19-19-round13-image-inference-delivery.md`（本机忽略并更新索引）与根 `AGENT_HANDOFF.md`（本机忽略）。

## 11. 回滚与恢复

- 代码回滚：`git revert 2f9f661`（保留后续报告/本机工作集证据），恢复旧阈值0.70/强保护0.995/眼遮挡直接拒判；权重/默认设备/数据未变，无需回滚权重。
- 工作集恢复：正式 dataset/originals 未改；过滤工作集仅位于 `.cache/dataset_work/r13/`；旧参考显式指向原 `dataset/goggles/manifest.csv`；v2补齐版本与v1中间版保留各自排除/替换清单，不原地覆盖；所有逐图数据仅本机，不入 Git。
