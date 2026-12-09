# 历史实验

以下是已退役路线的记录，不是当前安装、训练或部署步骤。现行项目使用带普通眼镜反向排除的双阶段 YOLO：[项目首页](../../README.md) · [训练、验证和预测](../../configs/README.md) · [发布权重与开关](../releases/production-2026-12-09.md) · [现行双阶段实验报告](../reports/goggles_two_stage_benchmarks.md)。

- [MobileNetV3 头像基线](mobilenet/goggles_improvement_report.md)：基线、来源组抽样、微调、历史验证和独立测试结果。协议、选模、初始权重来源、结果 JSON 和对照图随报告保留。
- [YuNet 与护目镜框位置实验](goggles_position_demo.md)：旧位置判定和 MobileNet 联合方案。命令只适用于文内标明的旧版本。
- 早期单阶段 YOLO 整图检测：[第一轮](../goggles_head_detection.md) · [第二轮](../goggles_head_detection_v2.md)。两篇使用的是旧训练入口；不要在当前版本照抄命令。

历史 JSON 中的路径与摘要按实验当时原样保存，不能作为现行配置。仓库不含历史样本和模型权重。
