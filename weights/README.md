# weights 单一演示权重说明（演示选择：course1000 E06 seed123）

本目录保存本机单一演示推理管线的必要资产与说明清单。**当前演示默认佩戴分类器为 course1000 训练的最佳单模型 E06 seed123（`course1000-e06-seed123-demo`，训练集 `course1000_v1_20261219`）**，这是按用户 2026-12-19 明确要求的**演示配置选择，不是正式生产发布升级**；正式生产记录仍为 [production-2026-12-16.md](../docs/releases/production-2026-12-16.md)（`course300-20261216`），未改写。演示选择记录、训练来源、指标与生产门槛差异见 [demo-2026-12-19-course1000-e06-seed123.md](../docs/releases/demo-2026-12-19-course1000-e06-seed123.md)。

`manifest.json`、`README.md`、`.gitkeep` 可纳入 Git；真实权重文件（`*.pt`、`*.onnx`）仍由仓库根 `.gitignore` 忽略，不提交、不入库。本目录仅允许保留：

- `weights/face.onnx`、`weights/goggles.pt`、`weights/reverse.pt`：三条活跃标准权重（`role` 均为 `demo`）；
- `weights/manifest.json`：单一演示清单（schema v1）；
- `weights/README.md` 与 `.gitkeep`：说明与占位文件。

## 活跃演示权重

所有路径相对仓库根目录；标准名是唯一活跃文件路径。旧别名只在对应条目 `legacy_paths` 中作说明，旧文件已离线归档到 `.archive/weights/offline/`，不在 `weights/` 中。

| 角色 | 标准名 `path` | 文档别名 `legacy_paths` | SHA-256 | 字节 | 格式 | release / version | training_dataset |
| --- | --- | --- | --- | ---: | --- | --- | --- |
| 人脸定位 `face_detection` | `weights/face.onnx` | `weights/yolov8n-face.onnx` | `fd27189bfe5750a017648445700473459a6d02e7c3b0a3bfd8a54af77dd3b046` | 12139175 | onnx | `course300-20261216` | `course300_20261216` |
| **演示佩戴分类 `classifier`（默认）** | `weights/goggles.pt` | 无（旧 course300 别名不再映射，见下） | `d863fb2574ab3ebdc289196de4d6259e243afe058b1c02d7ac53b653ef593bff` | 3189378 | pt | `course1000-e06-seed123-demo` | `course1000_v1_20261219` |
| 普通眼镜反向排除 `reverse_exclusion` | `weights/reverse.pt` | `weights/goggles-reverse-type.pt` | `18df0912d5d5037dec57cbb7f0d3f299c2b4741dc6f268f36928be3064e52626` | 3202337 | pt | `course300-20261216` | `course300_20261216` |

- 演示分类权重与 `results/course1000_e06_seed123/formal/weights/best.pt` 同字节（SHA-256 一致），来源保留在 `results/` 原位不移动。训练配方：`configs/experiments/course1000/e04_hard_negative.yaml` + `configs/experiments/course1000/e06_seed123.yaml`，数据冻结 `course1000_v1_20261219`（manifest SHA `fc0593b7…`），`crop_geometry=production`、train-only hard-negative 过采样、`augment.mode=none`、`seed=123`、`epochs=50`；初始权重 `results/ppe-yolo-two-stage-20261208/yolo11n-cls.pt`（SHA `c62d41bf…`）。
- face/reverse 沿用现役 `course300-20261216` 权重，SHA/字节未变；Round 13 后当前图片推理阈值为 wearing 0.60 / not_wearing 0.50，保留有效性门控（眼遮挡门控仅在分类器明确判佩戴时放行，否则仍拒判）、反向排除规则（双裁片证据 0.70 / 强佩戴保护 0.75），输出字段、默认 CPU 与线程配置保持原实现；历史发布记录中的旧阈值指标不追溯改写。
- 只对同字节的 face/reverse 旧名保留兼容映射（`weights/yolov8n-face.onnx`→`weights/face.onnx`、`weights/goggles-reverse-type.pt`→`weights/reverse.pt`）；**旧分类器名 `weights/goggles-yolo11n-cls-course300.pt` 已从别名表移除**，它属于离线 course300 回滚，不再静默映射到新 E06，也不得用于宣称 E06 为发布权重。

## manifest.json 字段

`weights/manifest.json`（`schema_version: 1`）只描述单一演示管线：

- `release`：演示标识 `course1000-e06-seed123-demo`、状态 `demo_selection_not_production`（明确演示选择、非生产门槛达标）、发布日期 `2026-12-19`、模型名称/架构、训练集 `course1000_v1_20261219`、正式生产记录与演示选择记录指针及说明。
- `weights`：恰好三条 `role: "demo"` 条目，字段含 `component`、`id`、`path`（标准名）、`legacy_paths`（仅同字节 face/reverse 文档别名；分类器为空）、`sha256`、`bytes`、`format`、`release`、`version`、`training_dataset` 与来源说明。
- `offline_evidence`：仅离线记录（`loaded_as_active_weights: false`），包含 `archive_root`、`checksums_path`、`rollback`（2026-12-09 回滚分类权重）、`previous_default_classifier`（上一演示默认/正式生产 course300 分类权重，离线回滚）、`legacy_alias_copies`（face/reverse 同字节别名）、`unused_base_weights`、`historical_candidates`（已取消 S2 与其他未选历史候选）及 `demo_selection_provenance`（E06 训练来源/指标/历史 test 披露/生产门槛未达项）；加载器不把其中任何文件当作活跃权重校验或加载。
- `compatibility`：单一演示管线、演示选择、正式生产记录保留、旧名归档、`legacy_classifier_alias_resolves_to_demo: false`、`silent_fallback_to_course300: false`、回滚不自动加载等说明。

清单不包含顶层 `candidates`、`initialization`、`rollback` 等活跃/多模型字段，也不实现 S2/ensemble 执行分支；历史候选与 S2 证据仅保留在 `results/` 与既有报告中。

## 生产门槛区分与披露（仅演示选择）

- E06 seed123 既有 val 150（选型集，非新盲测，CPU/原图/reverse ON）：正确 136/150=90.67%、覆盖 148/150=98.67%、佩戴精确率 51/55=92.73%、佩戴召回 51/61=83.61%、佩戴 F1 0.8793、未佩戴误报 4/89=4.49%（`ordinary_eyewear_veto` 3、`yolo_classified` 145、`yolo_low_confidence` 2）。
- **不满足正式生产门槛**：佩戴精确率 92.73%<95%、佩戴召回 83.61%<90%、非真人拒识未达 95%、无新独立盲测；历史已访问 test 150 仅正确 117/150=78.00%（覆盖 133/150，P 46/55=83.64%，R 46/66=69.70%，未佩戴 FP 9/84=10.71%，3 张 >8MiB `input_rejected` 仍计分母），只作披露，不是新盲测或发布依据。本轮未调参、未重训、未新采集。
- 正式生产记录 `docs/releases/production-2026-12-16.md` 保持原样（正式版本仍为 `course300-20261216`）；严禁把演示选择表述为生产达标或自动升级生产。

## 离线归档、回滚与恢复

`.archive/weights/offline/` 保留 6 个离线文件（原文件名，未删除；清单 `.archive/weights/offline/CHECKSUMS.json`）：

| 原路径（`original_path`） | 归档路径（`archived_path`） | SHA-256 | 字节 | 用途 |
| --- | --- | --- | ---: | --- |
| `weights/goggles-yolo11n-cls-course300.pt` | `.archive/weights/offline/goggles-yolo11n-cls-course300.pt` | `23f84b58eb3cd3c6a9891d3d1984ccce5386f0c2bef9301c09a919a4581bdac3` | 3189378 | **上一演示默认 / 正式生产 course300-20261216 分类权重（离线演示回滚，不自动加载）**；切换前 `weights/goggles.pt` 与其同字节 |
| `weights/goggles-yolo11n-cls-reverse-v1.pt` | `.archive/weights/offline/goggles-yolo11n-cls-reverse-v1.pt` | `2488feb304b0188dd86dff4216cb8c91b796bd2aff7353e8328df4fcb9843645` | 3199713 | 2026-12-09 回滚分类权重（`f067beb27e23-reverse-v1`，不自动加载） |
| `weights/yolov8n-face.onnx` | `.archive/weights/offline/yolov8n-face.onnx` | `fd27189bfe5750a017648445700473459a6d02e7c3b0a3bfd8a54af77dd3b046` | 12139175 | face 同字节别名副本（历史复现用） |
| `weights/goggles-reverse-type.pt` | `.archive/weights/offline/goggles-reverse-type.pt` | `18df0912d5d5037dec57cbb7f0d3f299c2b4741dc6f268f36928be3064e52626` | 3202337 | reverse 同字节别名副本（历史复现用） |
| `weights/yolo11n.pt` | `.archive/weights/offline/yolo11n.pt` | `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1` | 5613764 | 无引用基础权重（历史负实验辅助） |
| `weights/yolo26n.pt` | `.archive/weights/offline/yolo26n.pt` | `9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef` | 5544453 | 无引用非生产基础权重 |

- **禁止静默回退/静默替换**：默认入口 `create_inference_pipeline("cpu")` 通过 manifest 与 `src/inference/weights_manifest.py` 固定校验 E06 SHA `d863fb25…`；`weights/goggles.pt` 缺失/字节不符/SHA 漂移立即 `ValueError`，不会改用 `.archive` 中的 course300 或 2026-12-09 权重；`runtime_info()` 对离线/回滚/未知摘要返回 `unregistered`。`--local-config` 的演示 worker 仍以 `require_release=True` 拒绝 experiment/自定义权重。

- **校验命令**：

```powershell
Get-FileHash .\weights\face.onnx, .\weights\goggles.pt, .\weights\reverse.pt -Algorithm SHA256
Get-ChildItem .\weights -File | Select-Object Name, Length
Get-ChildItem .\.archive\weights\offline -File | Select-Object Name, Length
.venv\Scripts\python.exe -B -X utf8 -m scripts.verify_r5_assets --root .
```

`scripts/verify_r5_assets.py` 会校验：三条活跃权重 SHA/字节与 manifest 一致（E06 为唯一活跃分类器，candidate 源文件与 `weights/goggles.pt` 一致且 `weights/` 无重复副本）；`weights/` 允许列表；正式生产记录 `production-2026-12-16.md` 仍含 face/reverse/course300 分类 SHA；离线归档 CHECKSUMS、归档文件字节/SHA、course300 回滚文件与 2026-12-09 回滚文件存在且匹配；旧名/回滚不在 `weights/`。

- **演示回退到 course300（显式授权/操作，不自动）**：停止本机服务/worker → 备份 `weights/goggles.pt` 与 `weights/manifest.json` → 将 `.archive/weights/offline/goggles-yolo11n-cls-course300.pt` 复制为 `weights/goggles.pt` 并核对 SHA-256 `23f84b58…`/3,189,378 B → 将 manifest 分类条目与 `src/inference/weights_manifest.py` 的 `CLASSIFIER_SHA`/版本信息回退为 `course300-20261216`（或 `git revert` Round 8 演示切换提交后仅恢复分类权重文件）→ 运行 `verify_r5_assets`、回归与真实入口校验（`/api/models` 应显示 `course300-20261216`）。
- **回退到 2026-12-09 分类权重**：先停止服务/worker，按授权将 `.archive/weights/offline/goggles-yolo11n-cls-reverse-v1.pt` 复制到显式路径并核对 SHA-256 `2488feb3…645`/3,199,713 B，按 `docs/releases/production-2026-12-09.md` 与授权流程切换并回归；不自动触发。
- **历史复现**：旧 face/reverse 别名参数仍映射标准名；复现历史 E00 等引用 `weights/goggles-yolo11n-cls-course300.pt` 的配置时，显式从 `.archive/weights/offline/` 恢复该文件（`Copy-Item -LiteralPath '.archive\weights\offline\goggles-yolo11n-cls-course300.pt' -Destination 'weights\goggles-yolo11n-cls-course300.pt'`）并核对 SHA 后使用显式路径，不能依赖旧名自动映射到 E06。

## 单常驻管线与线程配置

- 全服务只维护一套固定佩戴主分类器（当前为演示选择 `weights/goggles.pt` E06）、一套人脸定位（`weights/face.onnx`）和反向排除（`weights/reverse.pt`）；网页、图片、CLI、验证共用 `src/inference/goggles_yolo.py` 的 `create_inference_pipeline()`，仅一个常驻管线实例，无模型选择/切换 UI、无 S2/多模型加载。视频模块已按 Round10（2026-12-19）决定彻底下线并归档至 `.archive/video/round10/`，不再属于活动入口。
- 推理加载默认使用 OpenCV 线程 `8`（`GOGGLES_CV_THREADS` 覆盖）与 PyTorch 线程 `2`（`GOGGLES_TORCH_THREADS` 覆盖），覆盖值整数按 `1..64` clamp；阈值/门控/反向规则/输出字段不变。
- `runtime_info()` 当前演示默认返回 `model_version=course1000-e06-seed123-demo`、`training_dataset=course1000_v1_20261219`、`device=cpu`、`status=standby→loaded`；未登记/离线/回滚摘要返回 `unregistered`，不含本机路径。

确认真实权重仍被忽略、清单/说明不被忽略，并运行完整回归：

```powershell
git check-ignore -v weights/face.onnx weights/goggles.pt weights/reverse.pt weights/manifest.json weights/README.md
python tests/run_regression.py
```
