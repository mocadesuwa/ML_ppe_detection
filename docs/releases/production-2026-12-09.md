# 生产发布记录：双阶段护目镜识别

- 发布标识：`f067beb27e23-reverse-v1`，发布于 2026-12-09。
- 回滚版本：`f067beb27e23-rotation-v1`。此记录不改变现有部署。
- 来源：保留的生产发布包；`f067beb27e23` 是基础提交，不是完整线上源码的提交号。
- 运行方式：CPU，旋转补检和普通眼镜反向排除均开启（`GOGGLES_ROTATION_ALIGNMENT=1`、`GOGGLES_REVERSE_EXCLUSION=1`）。

## 运行权重

| 用途 | 发布文件 | SHA-256 |
| --- | --- | --- |
| 人脸定位 | `yolov8n-face.onnx` | `fd27189bfe5750a017648445700473459a6d02e7c3b0a3bfd8a54af77dd3b046` |
| 佩戴分类 | `goggles-yolo11n-cls.pt` | `2488feb304b0188dd86dff4216cb8c91b796bd2aff7353e8328df4fcb9843645` |
| 普通眼镜反向排除 | `goggles-reverse-type.pt` | `18df0912d5d5037dec57cbb7f0d3f299c2b4741dc6f268f36928be3064e52626` |

反向排除只负责阻止普通眼镜被算作护目镜，不会把未佩戴提升为佩戴。

## 与当前仓库的区别

当前仓库本机默认分类权重的 SHA-256 为 `bfe419da8b943a689a87a64d531e5daab2cc14e547b0b00626112ea400d68dc5`，而且本机推理没有生产包的反向排除分支。仅替换权重或直接运行本机 `scripts/predict.py` 都不能复现生产结果。比较生产表现时，应使用同一个发布包的代码、开关与三份权重。发布文件不纳入 Git。

`scripts/train.py` 在已审核的数据上生成裁剪并训练分类器；`scripts/val.py` 评估当前实验检测和分类链路，并不调用生产发布包。实验验证、端到端生产比较、独立测试集应单独报告。
