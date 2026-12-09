# 历史头像基线实验结果

> 历史对照，不是现行模型。训练协议和结果 JSON 保留当时的项目相对路径及指纹；这些记录不用于当前训练。

当时的头像识别网页默认使用 `v2_control`。模型为 MobileNetV3 Small，输入为等比例填充到 224×224 的单人头像。v3 数据共 272 张，按来源组划分为训练 201 张、验证 47 张、新测试 24 张。前一版本的 29 张测试头像单独封存。[来源与划分](../../data_sources/README.md)

## 为什么选择 control

只用验证集选模。冻结骨干、随机抽样并按训练类别频次加权的 control 获得验证 macro-F1 0.8494。两种来源组均衡候选分别为 0.7134、0.5524。后续联合类别与来源组均衡得到 0.8321，解冻末尾两个、四个特征模块分别得到 0.8017、0.8494，均未超过 control。详细运行数据见[基线对照](goggles_improvement_status.json)、[联合抽样](goggles_joint_sampling_status.json)和[尾部微调](goggles_finetuning_status.json)。

## 在相同 24 张保留头像上的表现

| 模型 | 正确数 | 准确率 | macro-F1 | 认出的佩戴者 | 未佩戴误报为佩戴 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 第一版 | 14/24 | 58.33% | 0.5556 | 4/6 | 8/18 |
| 当时选定的 control | 19/24 | 79.17% | 0.7052 | 3/6 | 2/18 |

当时的 control 减少了六次未佩戴误报，也多漏判了一名佩戴者。只有六张佩戴样本，单张判错就会让佩戴召回率变化约 16.7 个百分点。数据来自公开工业场景，尚缺独立复标、分数校准和真实实验室验证。旧、新两组测试均已封存，后续候选只做了验证集比较。[选模记录](goggles_improvement_selection.json) · [第一轮独立结果](training_status.json)

![验证集对照与保留集混淆矩阵](assets/goggles_v2_comparison.png)

## 核查与复现

原图、训练权重和完整运行记录保存在本地。复核本次实验可查阅[历史训练配置](https://github.com/mocadesuwa/ML_ppe_detection/tree/f4df72b/configs)和[训练前协议](goggles_improvement_protocol.json)。当时发布的模型 ZIP 的 SHA256 为 `6dc8b0376e0bed242c1ed9a2d208f53b66c5c0b4cb46b98a5dedfc4c6caa3265`。
