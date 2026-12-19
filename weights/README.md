# weights 权重说明

本目录保存本机推理权重与发布清单。`manifest.json`、`README.md`、`.gitkeep` 可纳入 Git；真实权重文件（`*.pt`、`*.onnx`）仍由仓库根 `.gitignore` 忽略，不提交、不入库。

当前生产发布为 `course300-20261216`（2026-12-16 发布）：双阶段 YOLO，`YOLOv8n-face` 人脸定位 + `YOLO11n-cls` 护目镜佩戴分类 + 普通眼镜反向排除。发布记录见 `docs/releases/production-2026-12-16.md`，上一版回滚记录见 `docs/releases/production-2026-12-09.md`。

标准名 `weights/face.onnx`、`weights/goggles.pt`、`weights/reverse.pt` 是由旧文件常规复制（非硬链接）得到的同字节副本；旧文件名全部原位保留，作为兼容别名。所有路径均相对仓库根目录。

## 角色与标准名/旧名映射

| 角色 | 标准名（manifest `path`） | 兼容旧名（`legacy_paths`） | SHA-256 | 字节 | 格式 | release / version | training_dataset |
| --- | --- | --- | --- | ---: | --- | --- | --- |
| 生产 · 人脸定位（`face_detection`） | `weights/face.onnx` | `weights/yolov8n-face.onnx` | `fd27189bfe5750a017648445700473459a6d02e7c3b0a3bfd8a54af77dd3b046` | 12139175 | onnx | `course300-20261216` | `course300_20261216` |
| 生产 · 护目镜佩戴分类（`classifier`） | `weights/goggles.pt` | `weights/goggles-yolo11n-cls-course300.pt` | `23f84b58eb3cd3c6a9891d3d1984ccce5386f0c2bef9301c09a919a4581bdac3` | 3189378 | pt | `course300-20261216` | `course300_20261216` |
| 生产 · 普通眼镜反向排除（`reverse_exclusion`） | `weights/reverse.pt` | `weights/goggles-reverse-type.pt` | `18df0912d5d5037dec57cbb7f0d3f299c2b4741dc6f268f36928be3064e52626` | 3202337 | pt | `course300-20261216` | `course300_20261216` |
| 回滚 · 佩戴分类（`classifier`） | 无标准名，沿用旧名 `weights/goggles-yolo11n-cls-reverse-v1.pt` | 同 `path` | `2488feb304b0188dd86dff4216cb8c91b796bd2aff7353e8328df4fcb9843645` | 3199713 | pt | `f067beb27e23-reverse-v1` | `unknown`（发布记录未明示训练数据集，未核实） |

- 生产分类权重内容与 `results/debug_007/formal/weights/best.pt` 相同（发布来源保留在 `results/`，不改名、不移动）。
- 旧名对应冻结实验配置、预登记、脚本校验与历史报告中的固定路径，必须继续可用；冻结实验不改名、不改权重、不改预登记。
- `weights/face.onnx` 与 `weights/yolov8n-face.onnx` 字节数与 SHA-256 完全一致；`weights/goggles.pt` 与 `weights/goggles-yolo11n-cls-course300.pt`、`weights/reverse.pt` 与 `weights/goggles-reverse-type.pt` 同理。

## 候选与初始化权重（不进生产）

候选权重只在 `results/` 登记，`eligible_default: false`，不复制进 `weights/`，不自动升级为默认或生产权重，也不替换回滚权重。

| 对象 | 路径 | SHA-256 | 字节 | 状态 |
| --- | --- | --- | ---: | --- |
| M4 / E06 seed123 最终候选 | `results/course1000_e06_seed123/formal/weights/best.pt` | `d863fb2574ab3ebdc289196de4d6259e243afe058b1c02d7ac53b653ef593bff` | 3189378 | 未发布：val 136/150（90.67%），封存 test 117/150（78.00%）未达发布目标，不替换生产 |
| R5 E07 seed42 增强筛选负结果 | `results/course1000_r5_e07_augment_v1_s42/formal/weights/best.pt` | `a2310ceff667bdcb671c803c03282d144b503e3bec576fdc5b55d7b425e0f543` | 3189378 | 拒绝/只读保留：val 133/150（88.67%），按 `FAIL_STOP_NO_SEED_EXPANSION` 停止，未扩种子、未消费封存 test 选模 |
| R6 S2 三模型概率平均集成候选（只读登记，不启用） | 成员：`results/course1000_e06_seed123/formal/weights/best.pt`（`d863fb25…`）、`results/course1000_r5_e07_augment_v1_s42/formal/weights/best.pt`（`a2310cef…`）、`weights/goggles-yolo11n-cls-course300.pt`（`23f84b58…`，完整 SHA 见 manifest） | 见 manifest `members` | 3 × 3189378/3189378/3189378 | 未发布：val 150 端到端 142/150=94.67%（选型），历史 test 访问已记录不作为新盲测；非真人拒识 holdout 23/32=71.88%、总 70/80=87.50% 未达 ≥95% 门槛；不默认加载、不复制、不替换生产或回滚权重 |

- `manifest.json` 的 `candidates` 中 `round6-s2-ens3-binary60`（`kind: "ensemble"`、`eligible_default: false`）仅为只读候选描述：记录 3 个成员的相对路径与 SHA-256、`mean_probabilities` 聚合、binary 佩戴阈值 0.60 与 reverse `existing_veto`；默认入口不实现/不启用 ensemble 执行分支，不加载任何候选成员，也不把候选元数据冒充生产发布版本。

历史发布候选副本 `results/goggles-release-candidate-20261209/goggles-reverse-type.pt`（`89ee73e55636936f3314353ac701d9cb58dce90a2f9505541be7f4efd26502bf`）与 `results/goggles-release-candidate-20261209/goggles-yolo11n-cls-reverse-v1.pt`（`923f36030368140c17042e1e64997643329752e5208f73acb149b8a85e8d3791`）与发布/回滚哈希不符，不被默认入口选择，属历史拒绝候选，仅原位保留；其余 `results/**` 实验权重为历史实验产物，不在生产清单内，不复制、不改写。

初始化 / 非发布基础权重仅登记用途，不用于现役推理默认：

| 路径 | SHA-256 | 字节 | 用途 |
| --- | --- | ---: | --- |
| `results/ppe-yolo-two-stage-20261208/yolo11n-cls.pt` | `c62d41bf9625777760018bf914d2e6cd472420ccd01706d97a61cb6c82502bd7` | 5790624 | 分类器训练初始权重（默认配置及 E01–E07 实验 `initial_weights`），非推理发布权重 |
| `weights/yolo11n.pt` | `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1` | 5613764 | 非发布基础权重；Round4 M3 负实验曾作为辅助人物特征并已回退，现役无引用 |
| `weights/yolo26n.pt` | `9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef` | 5544453 | 非生产基础权重；仓库内未发现引用，用途未核实，原位保留 |

## 回滚方式

- 回滚目标为 2026-12-09 发布记录中的佩戴分类权重 `weights/goggles-yolo11n-cls-reverse-v1.pt`（SHA-256 `2488feb304b0188dd86dff4216cb8c91b796bd2aff7353e8328df4fcb9843645`，3,199,713 字节，version `f067beb27e23-reverse-v1`；发布记录未明确写出训练数据集，`training_dataset` 记为 `unknown`，未猜测）；人脸定位与反向排除权重保持不变。
- 该回滚文件始终原位保留，不被标准名副本替换或删除。回滚属于显式发布操作：先停止本机推理服务/worker，按发布记录与本机授权流程将分类权重显式切回回滚路径（或按 `docs/releases/production-2026-12-16.md` 保留的上一版服务配置恢复），再校验 SHA-256、运行回归并核对关键样本一致性。
- 未获授权不自动触发回滚，也不自动替换生产或回滚权重；候选权重不参与回滚。

## 校验命令

在项目根目录的 PowerShell 中核对 SHA-256 与字节数：

```powershell
Get-FileHash .\weights\face.onnx, .\weights\goggles.pt, .\weights\reverse.pt, .\weights\goggles-yolo11n-cls-reverse-v1.pt -Algorithm SHA256
Get-ChildItem .\weights -File | Select-Object Name, Length
```

旧名同字节副本可一并核对，期望值见上表与 `weights/manifest.json`。确认真实权重仍被忽略、清单/说明不被忽略：

```powershell
git check-ignore -v weights/face.onnx weights/goggles.pt weights/reverse.pt weights/manifest.json weights/README.md
```

在已激活项目虚拟环境（`.venv`）后运行回归：

```powershell
python tests/run_regression.py
```

清单文件为 `weights/manifest.json`（schema v1）：生产/回滚/候选/初始化/兼容说明均以该清单为准；权重文件本体不入 Git，本机需按上表准备并核对哈希。
