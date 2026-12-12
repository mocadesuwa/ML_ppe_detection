# 单人整图护目镜检测基线

> 历史记录。文中的目录与命令对应[旧版本源码](https://github.com/mocadesuwa/ML_ppe_detection/tree/f4df72b)。当前双阶段 YOLO 的运行方式见[项目首页](../../README.md)。

本文记录第一轮基线。当前命令的同类重复框处理和新样本对照见[第二轮报告](goggles_head_detection_v2.md)。

## 原图标注核查

| 本机资料 | 核查结果 |
| --- | --- |
| SH17 原图和 VOC 标注 | 60、20、140 张三个取样目录分别包含 104、27、251 个 `head` 对象。佩戴相关对象统一标为 `glasses`，缺少盖眼、普通眼镜和额头状态。 |
| PPEs v7 原图和 COCO 标注 | 100 张原图的 COCO 文件含 `goggles` 与 `no_goggles`。镜具和眼部范围不符合统一头框。 |
| Construction-PPE 本机归档 | 100 个 YOLO 标签文件包含 `goggles`、`no_goggle` 与 `Person` 等对象，没有两种佩戴状态的统一头框。 |
| 既有头像数据和裁剪计划 | v3 有 272 条人工复核记录，包含原图路径、头框、状态和分组。训练、验证 248 条记录涉及 218 张原图候选，其中部分整图有第二人。训练与验证记录中有 20 个头顶或额头反例。 |

采用已复核的原图坐标和状态作为候选，整图逐张复核可见人数与框范围。两类共用同一头框规范，覆盖可见头部、额头和眼区。正确覆盖眼区的护目镜标为 `wearing_goggles`，没戴、普通眼镜或推到额头标为 `not_wearing_goggles`。单独记录额头反例。无人原图使用空标签，眼部状态不清的图只用于拒判检查。

本轮限定为静态图、小型 YOLO 和一次前向。旧头像封存测试及其同组数据排除。先冻结训练、验证、验收样本，再启动基线。验收逐组报告正确佩戴的头框检出、额头误放行和无人误检。

## 数据与训练

| 分区 | 戴镜 | 推到额头或头顶 | 其他未戴 | 无人 |
| --- | ---: | ---: | ---: | ---: |
| 训练 | 12 | 3 | 56 | 2 |
| 验证 | 6 | 0 | 19 | 0 |
| 保留验收 | 6 | 2 | 4 | 2 |

保留验收含已用于旧路线诊断的六张照片，以及新基线训练和验证均未使用的源组。另有四张眼部不可辨的诊断照。按已知人物或场景组隔离分区，检查原图 SHA-256 和整图感知哈希。它是小样本功能验收，旧诊断素材的结果已知，身份隔离以现有记录和目视复核为限。

新增无人图仅在本机使用。训练图来自 [DJSparky，CC BY-SA 4.0](https://commons.wikimedia.org/wiki/File:Safety_Goggles.jpg) 和 [Atlantic Training LLC，CC BY-SA 3.0](https://commons.wikimedia.org/wiki/File:Occupational_Safety_Equipment.jpg)，验收图来自 [Srini297，CC BY-SA 4.0](https://commons.wikimedia.org/wiki/File:Safety_Glass.jpg) 和 [Martin Schaier，CC BY 4.0](https://commons.wikimedia.org/wiki/File:Working_in_analytical_chemistry_2.jpg)。其余公开数据见[来源与划分](../data_sources/README.md)。原图、标注和权重均保存在本机。

用已有 `yolo11n.pt` 初始化，输入 640 像素，CUDA 批量大小为 8。单个基线运行 24 轮，使用验证集选出的 `best.pt`。关闭拼图和多图混合增强，保留单图增强和默认的类别损失设置。

```powershell
.venv/Scripts/python.exe scripts/preflight_training.py --config configs/goggles_head_detection_v1.yaml
.venv/Scripts/python.exe -m src.training.train --config configs/goggles_head_detection_v1.yaml --start
.venv/Scripts/python.exe -m src.inference.predict --head-state --source path/to/photo.jpg --weights results/detection/goggles_head_yolo11n_v1/weights/best.pt --name my_head_check
```

推理结果写入 `results/predictions/my_head_check/predictions.jsonl`。每张静态图一次 YOLO 前向，`decision.status` 为两种佩戴状态或 `unknown`（无法判断）。接受时的 `decision.head.xyxy_pixels` 是原图中的头框。默认在 0.50 置信度下要求恰好一个候选，并要求头框的短边在模型输入里至少 32 像素，放大原图时按实际像素数判断。拒判时 `decision.head` 为空，诊断候选仍可在 `detections` 查看。分数和头框大小只是可靠性门槛，眼部可辨性以模型在实际样本上的表现为准。

## 保留验收结果

预先固定 0.50 置信度门槛。判断人头定位是否正确时，要求预测框和人工头框的交并比（IoU）至少 0.50。正确佩戴要求定位和状态同时判对。先用验证集选模，再对保留图逐张推断一次。第 23 轮权重的验证 mAP50 为 0.6868，mAP50–95 为 0.4776。

| 场景 | 样本数 | 实际结果 |
| --- | ---: | --- |
| 正确佩戴 | 6 | **0 张定位且判对佩戴**。3 张有匹配的人头候选，其中 2 张最终误判为未戴、1 张因重复候选拒判。另 3 张没有达到置信度门槛的候选。 |
| 推到额头或头顶 | 2 | **0 张误放行**。1 张正确输出未戴。旧诊断 05 在同一个人头上出现 3 个候选，返回无法判断。 |
| 无人，图中只有护目镜 | 2 | **2 张均返回无法判断**，置信度门槛上零候选。 |
| 其他未戴 | 4 | 4 张均正确定位并判为未戴。 |
| 眼部不可辨（额外诊断） | 4 | 2 张拒判。另 2 张仍输出未戴，分数分别为 0.611 和 0.719。 |

**基线未通过佩戴检出与眼部不可辨拒判验收。** 两张正面佩戴图即使定位正确，也分别以 0.968 和 0.976 的分数被判为未戴。当前置信度和头框大小门槛挡不住这类错误。只在本机交付实验入口和权重。

两轮短跑及 24 轮基线均完成，损失有限，核对了主干参数更新、最佳权重重载、数据指纹与预检一致。252 项 Python 回归通过。逐图结果在本机 `results/predictions/goggles_head_v1_test/` 和 `results/predictions/goggles_head_v1_unclear/`。审核、冻结协议及汇总保存在 `.cache/goggles-head-yolo-20261208/`，训练与测试日志在 `build.log`。

本机归档位置为 `.archive/2026-12-09-ppe-local-archive-batch-01/`。上面两份逐图结果和历史 `build.log` 在该目录中保留原相对路径。
