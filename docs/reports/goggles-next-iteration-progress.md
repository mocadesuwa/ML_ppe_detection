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
