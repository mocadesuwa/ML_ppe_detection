# 项目工作指引

## 必读执行规范（v1.0）
- 所有经理、在途/新派及接续 Agent 执行前必须阅读 [docs/agent_development_standard.md](docs/agent_development_standard.md) v1.0（2026-12-19 北京时间；共享主目录只读路径 `F:/ML_ppe_detectation/docs/agent_development_standard.md`，独立工作树无文件时以主目录为准），并遵守其优先级：P0 DS-REF-01 数据集物理整理及加载适配；P0 仅用现有本地合规数据，停止外部搜图/下载/扩量；P0 已授权本机实验按证据执行、GPU 单卡串行、不自动替换生产/回滚权重；P1 应用限本机静态单人图片与前后端，视频模块已按 Round10（2026-12-19）决定彻底下线并归档至 `.archive/video/round10/`，禁止恢复活动视频功能。
- 并发含经理最多 15 线程（经理 1 + 工作线程最多 14）；新临时输出统一在 `.cache/dataset_work/`，正式 dataset 仅由 DS-REF-01 唯一正式切换人写；任务单须带规范版本、可访问路径及适用要求，工作者在首次正常回报确认版本、写入边界与验收条件（不单独签收/重启任务）；数据/权重/逐图证据/日志/本机配置不入 Git，保留原有未提交修改，阶段验证后选择性提交推送并核对远端。

## Karpathy 启发的编码原则（项目适配）

来源：[andrej-karpathy-skills / CLAUDE.md](https://github.com/multica-ai/andrej-karpathy-skills/blob/main/CLAUDE.md)，2026-10-14 查阅。[上游说明](https://github.com/multica-ai/andrej-karpathy-skills/blob/main/README.md)将其标为根据 Andrej Karpathy 的公开观点整理的社区指引；本节为中文项目适配，不标称 Karpathy 本人撰写或“自我蒸馏”原文。

- 先想清楚再编码：说明会影响方案的假设与取舍。关键歧义先澄清，同时推进不依赖答案的工作。
- 简单优先：以满足本次需求的最小实现为准，不增加未要求的功能或抽象。
- 聚焦修改：仅调整与本轮目标有关的内容，沿用现有风格；仅清理由本轮改动造成的无用代码。
- 用结果验证：先给出可检查的完成条件，逐步修改和验证，以实际输出判断完成情况。

## 当前任务与推理路径

- 只做静态单人图片中的护目镜佩戴识别，输出佩戴、未佩戴或无法判断。普通眼镜、太阳镜和推到额头上的护目镜均不算佩戴；背脸、多人或无可靠脸时不当成未佩戴。视频模块已按 Round10 决定彻底下线，素材/代码/标注/许可归档至 `.archive/video/round10/`，不再作为活动入口，不恢复活动视频功能。
- 网页、预测、验证统一走 `src/inference/goggles_yolo.py` 的 `create_inference_pipeline()`。当前是 YOLOv8n-face 定位、YOLO11n-cls 佩戴分类、普通眼镜反向排除；权重校验和值以发布记录为准，不恢复旧推理分支。
- 训练、验证、预测命令见 [configs/README.md](configs/README.md)，发布记录见 [生产版本](docs/releases/production-2026-12-16.md)。旧 MobileNet、单阶段 YOLO 等历史内容已清理，不恢复旧推理分支。

## 数据、验证与 Git

- 保留原图、来源、标注及冻结数据集；视频资产已退役移出活动 dataset 并只读归档至 `.archive/video/round10/`，冻结快照引用保留，不再作为活动入口；不把封存样本用于调参。未经明确要求，不使用 `--start` 启动训练；按需求只跑回归或无训练预检。
- 代码变更运行 `python tests/run_regression.py`。报告真实结果，模型评估分开说明定位、定位后判定和端到端，保留样本数与百分比；未运行的检查不算通过。
- 提交前检查现有变更并保留无关修改；不提交原图、逐图评审、权重或运行产物，不强推。远端同步和上线按最新用户指示处理。
- 独立本机日志用北京时区，写入 [docs/change_logs/](docs/change_logs/) 并更新索引；本机日志忽略于 Git。旧指引另行归档，只供追溯。
