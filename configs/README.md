# 护目镜任务配置

[goggles_head_detection_v1.yaml](goggles_head_detection_v1.yaml) 用于单人整图 YOLO11n 离线实验。标签和验收见[头部检测报告](../docs/goggles_head_detection.md)。

[goggles_head_detection_v2.yaml](goggles_head_detection_v2.yaml) 使用补充原图与新的保留验收组。[第二轮对照](../docs/goggles_head_detection_v2.md)

用户已确认头像二分类，只输出佩戴状态、不输出框。当前选定配置是[goggles_classification_v2_control.yaml](goggles_classification_v2_control.yaml)，绑定272张v3数据、ImageNet初始权重及匹配预检；实际结果见[改进报告](../docs/goggles_improvement_report.md)。配置中的v2指第二轮模型方案，数据版本为v3。

| 配置 | 用途 | 数据版本 |
| --- | --- | --- |
| [v2_control](goggles_classification_v2_control.yaml) | 当前选定方案：随机抽样、按训练类别频次加权 | v3，272张 |
| [v2_groups](goggles_classification_v2_groups.yaml) | 已完成的来源组均衡抽样对照，未选中 | v3，272张 |
| [v2_uniform](goggles_classification_v2_uniform.yaml) | 已完成的来源组均衡抽样、不加类别权重对照，未选中 | v3，272张 |
| [v2_smoke](goggles_classification_v2_smoke.yaml) | 第二轮两轮短跑，验证更新、冻结与重载 | v3，272张 |
| [v1](goggles_classification_v1.yaml) | 第一轮基线，保留模型来源和旧评价绑定 | v2，191张 |
| [smoke_v1](goggles_classification_smoke_v1.yaml) | 第一轮短跑历史记录 | v2，191张 |
| [v3_joint](goggles_classification_v3_joint.yaml) | 第三轮联合均衡对照已完成，验证未入选，当前仍选control | 原v3，272张 |
| [v3_joint_smoke](goggles_classification_v3_joint_smoke.yaml) | 第三轮两轮短跑已通过26次更新及冻结/重载检查 | 原v3，272张 |
| [v4_tail2](goggles_classification_v4_tail2.yaml)、[v4_tail4](goggles_classification_v4_tail4.yaml) | 第四轮从control检查点微调最后2/4个特征模块，验证完成，均未替换 control | 原v3，272张 |
| [v4_smoke](goggles_classification_v4_smoke.yaml) | 第四轮最深解冻范围的两轮短跑 | 原v3，272张 |

```powershell
python -m src.data.classification_data check --data dataset/goggles/classification_v3_20261022
python -m src.training.train_classification --config configs/goggles_classification_v2_control.yaml --dry-run
```

分类训练入口默认与`--dry-run`均只检查和打印计划。真实训练必须显式提供`--start`并通过匹配预检；四轮实验均已完成，继续保留 control，详见[实际结果](../docs/goggles_improvement_report.md)。输出目录不能覆盖，新实验需新配置、新预检和新的独立保留评价。

[head_crops.example.json](head_crops.example.json)是显式头像框格式示例，中性标签仅供演示。实际头像框、逐图审核记录和划分清单保存在本机。数据来源、适用许可与样本数量见[来源说明](../docs/data_sources/README.md)。
