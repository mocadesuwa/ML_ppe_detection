# 双阶段 YOLO 训练与数据格式

[双阶段训练脚本](../scripts/ppe_two_stage_yolo.py)定义训练参数。复跑需要本机的 v5 整图、标注清单、已封存的对照记录和两份初始权重。使用 `--start` 会生成裁剪、执行两轮短跑和二十轮正式训练，再用最佳分类权重核对整图结果。[实验版本与结果](../docs/goggles_two_stage_benchmarks.md)

[head_crops.example.json](head_crops.example.json) 是通用头像数据工具的显式框格式示例。实际框、审核记录和划分清单保存在本机。[头像裁剪说明](../docs/head_crops.md)
