# weights 单一演示权重说明

本目录仅保存单一演示推理管线（`course300-20261216`）的必要资产与发布清单，不再保存多模型候选、旧别名副本、回滚或未用基础权重。`manifest.json`、`README.md`、`.gitkeep` 可纳入 Git；真实权重文件（`*.pt`、`*.onnx`）仍由仓库根 `.gitignore` 忽略，不提交、不入库。

当前目录只允许保留：

- `weights/face.onnx`、`weights/goggles.pt`、`weights/reverse.pt`：三条标准生产权重；
- `weights/manifest.json`：单一演示发布清单（schema v1）；
- `weights/README.md` 与 `.gitkeep`：说明与占位文件。

发布记录见 `docs/releases/production-2026-12-16.md`；上一版回滚记录见 `docs/releases/production-2026-12-09.md`。

## 三条生产权重

所有路径均相对仓库根目录。标准名是唯一活跃文件路径；`legacy_paths` 只是文档别名，对应旧文件已离线归档到 `.archive/weights/offline/`，不在 `weights/` 中。

| 角色 | 标准名 `path` | 文档别名 `legacy_paths` | SHA-256 | 字节 | 格式 | release / version | training_dataset |
| --- | --- | --- | --- | ---: | --- | --- | --- |
| 人脸定位 `face_detection` | `weights/face.onnx` | `weights/yolov8n-face.onnx` | `fd27189bfe5750a017648445700473459a6d02e7c3b0a3bfd8a54af77dd3b046` | 12139175 | onnx | `course300-20261216` | `course300_20261216` |
| 护目镜佩戴分类 `classifier` | `weights/goggles.pt` | `weights/goggles-yolo11n-cls-course300.pt` | `23f84b58eb3cd3c6a9891d3d1984ccce5386f0c2bef9301c09a919a4581bdac3` | 3189378 | pt | `course300-20261216` | `course300_20261216` |
| 普通眼镜反向排除 `reverse_exclusion` | `weights/reverse.pt` | `weights/goggles-reverse-type.pt` | `18df0912d5d5037dec57cbb7f0d3f299c2b4741dc6f268f36928be3064e52626` | 3202337 | pt | `course300-20261216` | `course300_20261216` |

- 生产分类权重内容与 `results/debug_007/formal/weights/best.pt` 相同；来源保留在 `results/` 原位。
- 旧的文档别名副本与标准名权重移动前字节一致，现仅作为离线历史证据保留；默认推理不再读取旧文件。
- `create_inference_pipeline()` 与 `classify_weight_path()` / `is_release_weight_path()` 会把旧别名参数解析到标准名后执行发布 SHA 校验；旧文件不在 `weights/` 时仍可调用，不会自动加载回滚或候选权重。

## manifest.json 字段

`weights/manifest.json`（`schema_version: 1`）只描述单一演示管线：

- `release`：发布标识 `course300-20261216`、状态 `production`、发布日期、模型名称/架构与训练数据说明。
- `weights`：恰好三条 `role: "production"` 条目，字段为 `component`、`id`、`path`（标准名）、`legacy_paths`（仅文档别名）、`sha256`、`bytes`、`format`、`release`、`version`、`training_dataset`。
- `offline_evidence`：仅作离线记录（`loaded_as_active_weights: false`），包含 `archive_root`、`checksums_path`、`rollback`、`legacy_alias_copies`、`unused_base_weights`、`historical_candidates` 的 SHA-256/字节/说明；加载器不把其中任何文件当作活跃权重校验或加载。
- `compatibility`：单一演示管线、旧名离线归档与别名解析、冻结实验不变、回滚不自动加载、候选不自动升级等兼容说明。

清单不再包含顶层 `candidates`、`initialization`、`rollback` 等活跃/多模型登记字段，也不实现 S2/ensemble 执行分支。历史候选与 S2 证据仅保留在 `results/` 与既有报告中，不在默认入口加载、不自动升级、不替换生产或回滚权重。

## 离线归档、校验与恢复

非管线文件已同盘移动到 `.archive/weights/offline/`，保留原文件名、不删除，移动前后 SHA-256 与字节一致：

| 原路径（`original_path`） | 归档路径（`archived_path`） | SHA-256 | 字节 | 用途 |
| --- | --- | --- | ---: | --- |
| `weights/yolov8n-face.onnx` | `.archive/weights/offline/yolov8n-face.onnx` | `fd27189bfe5750a017648445700473459a6d02e7c3b0a3bfd8a54af77dd3b046` | 12139175 | 旧名兼容别名副本（历史复现用） |
| `weights/goggles-yolo11n-cls-course300.pt` | `.archive/weights/offline/goggles-yolo11n-cls-course300.pt` | `23f84b58eb3cd3c6a9891d3d1984ccce5386f0c2bef9301c09a919a4581bdac3` | 3189378 | 旧名兼容别名副本（历史复现用） |
| `weights/goggles-reverse-type.pt` | `.archive/weights/offline/goggles-reverse-type.pt` | `18df0912d5d5037dec57cbb7f0d3f299c2b4741dc6f268f36928be3064e52626` | 3202337 | 旧名兼容别名副本（历史复现用） |
| `weights/goggles-yolo11n-cls-reverse-v1.pt` | `.archive/weights/offline/goggles-yolo11n-cls-reverse-v1.pt` | `2488feb304b0188dd86dff4216cb8c91b796bd2aff7353e8328df4fcb9843645` | 3199713 | 回滚分类权重（`f067beb27e23-reverse-v1`，不自动加载） |
| `weights/yolo11n.pt` | `.archive/weights/offline/yolo11n.pt` | `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1` | 5613764 | 无引用基础权重（历史负实验辅助） |
| `weights/yolo26n.pt` | `.archive/weights/offline/yolo26n.pt` | `9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef` | 5544453 | 无引用非生产基础权重 |

校验与恢复清单为 `.archive/weights/offline/CHECKSUMS.json`，逐条记录 `original_path`、`archived_path`、`bytes`、`sha256`、`reason`、`restore_method`。归档存在时，`scripts/verify_r5_assets.py` 会校验 CHECKSUMS、归档文件字节/SHA、原路径不在 `weights/`，并检查 `weights/` 只有允许的演示资产与说明文件。

- **校验**：在项目根 PowerShell 核对标准权重与归档文件：

```powershell
Get-FileHash .\weights\face.onnx, .\weights\goggles.pt, .\weights\reverse.pt -Algorithm SHA256
Get-ChildItem .\weights -File | Select-Object Name, Length
Get-ChildItem .\.archive\weights\offline -File | Select-Object Name, Length
.venv\Scripts\python.exe -B -X utf8 -m scripts.verify_r5_assets --root .
```

- **恢复旧别名副本（仅历史复现/兼容排查）**：按需从归档复制回 `weights/`（例如 `Copy-Item -LiteralPath '.archive\weights\offline\goggles-yolo11n-cls-course300.pt' -Destination 'weights\goggles-yolo11n-cls-course300.pt'`），恢复后核对 SHA-256/字节；正常情况下不需要恢复，默认入口会直接把旧名映射到标准名。
- **回滚步骤（需显式授权，不自动触发）**：先停止本机推理服务/worker，按发布记录与授权流程将 `.archive/weights/offline/goggles-yolo11n-cls-reverse-v1.pt` 复制回显式路径并核对 SHA-256 `2488feb304b0188dd86dff4216cb8c91b796bd2aff7353e8328df4fcb9843645`、3,199,713 字节，再按 `docs/releases/production-2026-12-09.md` 与授权配置切换分类权重、重启并运行回归和关键样本核对。回滚权重不参与默认加载，不自动替换 `weights/goggles.pt`；候选权重不参与回滚。
- **禁止**：不删除归档文件、不由默认入口加载回滚/候选、不在 `weights/` 保留旧名别名副本或额外权重、不自动升级候选。

## 单常驻管线与线程配置

- 全服务只维护一套固定佩戴主分类器（`weights/goggles.pt`）、一套人脸定位（`weights/face.onnx`）和反向排除（`weights/reverse.pt`），网页、预测、验证共用 `src/inference/goggles_yolo.py` 的 `create_inference_pipeline()`，仅一个常驻管线实例，不提供模型选择或切换 UI。
- 推理加载默认使用 OpenCV 线程 `8`（可用环境变量 `GOGGLES_CV_THREADS` 覆盖，整数按 `1..64` clamp）与 PyTorch 线程 `2`（可用 `GOGGLES_TORCH_THREADS` 覆盖，同样按 `1..64` clamp）；其余推理语义、阈值、输出字段保持不变。
- `runtime_info()` 对未登记/离线/回滚摘要返回 `unregistered`，不暴露本机路径。权重文件本体不入 Git。

确认真实权重仍被忽略、清单/说明不被忽略：

```powershell
git check-ignore -v weights/face.onnx weights/goggles.pt weights/reverse.pt weights/manifest.json weights/README.md
```

在已激活项目虚拟环境（`.venv`）后运行完整回归：

```powershell
python tests/run_regression.py
```
