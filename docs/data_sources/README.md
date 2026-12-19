# 数据来源与划分

训练数据与逐图记录保存在本机。仓库提供来源信息、样本数量、处理代码和合成格式示例。复现实验时，请向相应发布方获取数据，并核对使用、署名、再分发及商业用途的条件。

| 来源 | 本项目中的用途 | 发布方及许可信息 |
| --- | --- | --- |
| PPEs v7 | 首轮训练数据来源之一 | 取样时记录的许可为 CC BY 4.0。[Roboflow 发布页](https://universe.roboflow.com/personal-protective-equipment/ppes-kaxsi/dataset/7) · [使用的镜像](https://huggingface.co/datasets/keremberke/protective-equipment-detection) |
| SH17 | 首轮和扩充训练数据来源 | 取样时记录的作者声明为 CC BY-NC-SA 4.0，包含署名、非商业和相同方式共享条件。[作者仓库](https://github.com/ahmadmughees/SH17dataset) · [数据发布页](https://www.kaggle.com/datasets/mugheesahmad/sh17-dataset-for-ppe-detection) |
| Construction-PPE | 仅做候选筛查，未进入训练或测试 | [Ultralytics 数据说明](https://docs.ultralytics.com/datasets/detect/construction-ppe/) |

双阶段 YOLO 使用人脸定位器从带头框的整图中提取训练和验证裁剪。其数据量和整图结果见[双阶段实验记录](../reports/goggles_two_stage_benchmarks.md)。
