# 护目镜识别下一轮迭代进展（M0–M7）

北京时间 2026-12-19。经理：OpenCode DeepSeek V4.1 Flash 1214（`opencode` / `opencode-go/deepseek-v4.1-flash`，variant=max）。工作组：`opencode` / `opencode-go/deepseek-v4.1-flash` 默认参数；原指定的 Zcode GLM 5.4（`acpRegistry_glm_agent` / `glm-5.4`）因缺少 Z.AI API key 不可用，已上报并在用户明确授权后切换工作模型。本机数据、逐图评审与运行产物保留在忽略目录 `dataset/` 与 `.cache/`，不纳入 Git。

## M0 工程与性能基线（2026-12-19 01:10 验收通过）

- 环境：分支 `main`，基线 HEAD `cb086bb`；既有未提交旧清理变更原样保留。项目主环境为 `.venv`（Python 3.14.0、torch 2.11.0+cu128 可识别 RTX 3060 Laptop 6GB、ultralytics 8.4.174）；未激活的 PATH Python 缺少 ultralytics，回归 4 项 import error，结果只采用激活 `.venv` 的主回归。
- 发布权重校验（SHA-256 与 `docs/releases/production-2026-12-16.md`、`production-2026-12-09.md` 逐项一致）：
  - 人脸定位 `weights/yolov8n-face.onnx`：`fd27189bfe5750a017648445700473459a6d02e7c3b0a3bfd8a54af77dd3b046`
  - 佩戴分类 `weights/goggles-yolo11n-cls-course300.pt`：`23f84b58eb3cd3c6a9891d3d1984ccce5386f0c2bef9301c09a919a4581bdac3`（与 `results/debug_007/formal/weights/best.pt` 相同）
  - 普通眼镜反向排除 `weights/goggles-reverse-type.pt`：`18df0912d5d5037dec57cbb7f0d3f299c2b4741dc6f268f36928be3064e52626`
  - 回滚分类权重 `weights/goggles-yolo11n-cls-reverse-v1.pt` 存在且匹配 2026-12-09 记录。`weights/yolo11n.pt`、`weights/yolo26n.pt`、根目录 `yolov8n.pt` 非当前发布推理权重；`results/goggles-release-candidate-20261209/` 两个副本与发布哈希不符且不被默认入口选择。
- 调用路径：统一入口 `src/inference/goggles_yolo.py` 的 `create_inference_pipeline()`，OpenCV DNN 运行 YOLOv8n-face ONNX（阈值 0.45、NMS IoU 0.45、24px 最小边，含 0 脸补检/旋转兜底），YOLO11n-cls 做 224 眼区裁剪分类（top1 < 0.70 拒判），双裁片反向排除（两裁片均落入 0.70–1.0 才否决为普通眼镜未佩戴）。默认设备为 CPU。
- 回归：激活 `.venv` 后 `python tests/run_regression.py` 90/90 通过（经理复跑一致）；编译产物 `node --test` 17/17 通过（未重跑会重写跟踪产物的 `npm run build` 包装器）。
- 发布默认三权重 CPU 复跑（原图上传口径、无调参、无人工头框故“定位”仅计返回单脸框）：
  - val 45 张（佩戴 22 / 未佩戴 23）：单脸框 45/45，定位后判定与端到端均 42/45（93.33%），宏平均 F1 94.34%，拒判 1/45（2.22%）。
  - 冻结 test 45 张（佩戴 23 / 未佩戴 22）：单脸框 45/45，定位后判定与端到端均 39/45（86.67%），宏平均 F1 88.63%，佩戴召回 20/23（86.96%），未佩戴误报 2/22（9.09%），拒判 2/45（4.44%），已判错误 4/43（9.30%）；与发布记录及参考矩阵逐项一致。
  - 资源：CPU 稳态内部推理均值 val 484.54 ms/张、test 408.78 ms/张，进程采样峰值 RSS 约 756 MiB；GPU 推理未测，不声称 GPU 性能。
- 证据（本机忽略目录）：`dataset/interim/codebuddy1/round3/E_baseline/REPORT.md`、`weights_manifest.json`、`baseline_metrics.json`、`run_regression.log`、`node_test.log`、`commands.txt`。
- 未通过/未验证与风险：未激活 PATH Python 回归失败（环境差异）；未运行完整 `npm test` build、GPU 推理、训练/`--start`、网页/SSH；val/test 无人工头框不计算 IoU 定位精度；`server/README.md` 默认权重描述与当前 `course300` 默认不一致；候选目录副本哈希不符；test 仅 45 张不可外推泛化。冻结 test 后续不用于调参。
- 下一步：M1 千张数据定稿（A 补样复核与补缺口、B 备用负样本、C 冗余、D 完整性修复 → F 汇总 → G 独立复核）。

## M1 千张数据定稿（2026-12-19 02:15 验收通过）

- 定稿位置（本机忽略目录）：`dataset/processed/course1000_v1_20261219/`，含 `manifest.json`、`index.csv`、`face_boxes.json`、`groups.json`、`sources.json`、`backup.json`、`excluded.json`、`verification.json`、`independent_review/`、`freeze_record.json`、`README.md`；原图未复制/未移动，按 `manifest.json` 相对仓库根的 `path` 显式选图。冻结时间 2026-12-19（北京），`manifest.json` 的 `records` 体与 F 候选清单逐字节等价，仅更新 meta 冻结标记。
- 规模：**1000 张 = 佩戴 450 / 未佩戴 550**；**train 700 / val 150 / test 150**；分区×类别 train 323 佩戴/377 未佩戴、val 61/89、test 66/84（与建议 315/67/68 不同；建议非硬约束，未拆组）。922 组（单成员 867、多成员 55 组/133 条），跨分区组 0。
- 构建账目：D 合格池 1037（443/594，train733/val149/test155）+ 已到采纳补样 4（`hy4gap:01` val、`hy4gap:03` train、USGS train、PNNL train）+ A 新采纳 3（`hy4sup:01_navy_milling` train、`hy4sup:02_nzdf_soldering` train、`hy4sup:03_navy_reagan_grinding` test）= 1044 候选（450/594，738/150/156）− B 备用未佩戴 44（train 38 / test 6，全部 `codebuddy1_new` 单成员组）= 1000。
- 补样复核与缺口修正：A 组按统一口径独立复核既有 3 张补样，`hy4gap:01`（透明环绕护目镜、PD-USGov，high）与 `hy4gap:03`（1973 黑白图，独立双杯透明化学防护眼镜 + 半面罩呼吸器，medium）通过；`hy4gap:02_navy_shooting` 严格侧面仅见近侧镜片、远侧眼被鼻梁/面部遮挡且存在普通矫视镜歧义，**不计入合格**（列入 `excluded.json` 的 `arrived_not_qualified`，保留原记录不删不补）。净缺口由 2 变为 3，由 A 新增 3 张补齐（`hy4sup:01` PD-USGov-Military-Navy high dHash最小18；`hy4sup:02` CC BY 2.0 需署名 medium-high dHash最小15；`hy4sup:03` PD-USGov-Military-Navy high dHash最小19，DVIDS-origin 1782659 经 Commons，非待核 5504079，caveat 保留）。备用 `hy4sup:04`（PD-USGov，medium，深色滤光镜片不透明）留 backup；G 独立目视同意上述判定。
- 备用与排除：`backup.json` 45 条（B 44 未佩戴 + `hy4sup:04` 1 佩戴），与主清单零交集；`excluded.json` 51 条（excluded_held 5[`pending`4/`held`1] + quarantine 45[37 基线 + 4 跨批冲突 + 4 SA19] + `arrived_not_qualified` 1），均未混入主清单/备用。B 44 原图仍在原路径，仅从主清单逻辑移出。
- 完整性与独立复核：D 组修复 `hy4_review_completion/integrate.py` 补样路径字段解析（`path`/`source_path`/`file`，相对仓库根优先并兼容 codebuddy1），重跑后 5 张补样 `exists/sha_match` 由 false 改 true；全池 1047 条 uid/key 唯一、1047/1047 存在可解码与 SHA 一致、无精确重复、dHash≤6=0、分组跨区 0；冻结 course300 300 条/272 组差异 0。F 汇总自检 32/32 PASS；G 独立复核 25/25 PASS、与 F 66 项关键数字匹配 0 差异：main 1000 张磁盘 SHA 1000/1000 一致、dHash64 重算一致且 499,500 对最小汉明 9（≤6 对数 0）、main×备用最小汉明 10、冻结集 300 图磁盘 SHA 300/300 一致、A 4 条证据文件 12/12 存在可解码。输入/冻结集/权重未改。
- 字段完整率（旧池缺失如实保留 null/未知，未编造）：`license` 1000/1000；`license_class` 211/1000；`source_url` 700/1000；`author` 657/1000；`credit` 699/1000；`face_box` 488/1000。`hy4sup:02`（CC BY 2.0）再分发须保留 New Zealand Defence Force 署名、标题、来源与许可链接、注明改动、不暗示背书；证据在 `dataset/interim/codebuddy1/round3/A_supplement/evidence/`。
- 工程冗余（C 组，M1/M7 交接）：盘点 198 项（keep 137 / candidate-review 42 / clean 19）；19 项 1,611 文件 122,580,998 B（116.90 MiB）可逆移动到 `.archive/2026-12-19-round3-redundancy/`（同卷逻辑移出不减少物理磁盘占用，逐文件 SHA 与回滚命令见 `cleanup_manifest.json`）；核查 145 通过/0 失败/6 警告（并发重建 `__pycache__` 与本地日志新增）；`results/debug_007`、权重、冻结集、`docs/releases|data_sources|change_logs`、既有 `.archive/` 保护基线一致。42 项 candidate-review（含 `results/debug_004/005/006/008/009/010`、重复裁片、旧发布候选、旧缓存）与 `debug_autoname_disable.patch` 留待 M7 统一处理，未改共享配置/跟踪文件。
- 证据（本机忽略目录）：`dataset/interim/codebuddy1/round3/{A_supplement,B_spare,C_redundancy,D_integrity,F_consolidation,G_verify}/` 及 `manager/`；冻结定稿 `dataset/processed/course1000_v1_20261219/`。
- 风险与边界：B 44 未佩戴备用缺少显式困难类别视觉标签（`category_tags` 40/44 空、困难类别标签 0/44），作困难样本前须独立目视复核/补标签；旧池历史缺失（许可类别、来源 URL、作者、人脸框）未回填；历史 `source_id` 存在重复值，唯一标识必须用 `uid`/`key`；`hy4sup:03` 若口径收紧可换备用 `hy4sup:04`；`hy4sup:04` 仅备用且镜片不透明（medium）。未训练、未改生产权重、未远程部署。
