# 护目镜与眼区位置对照

这个本机命令处理一张静态单人照片。YuNet 在原图上定位脸和双眼，PPE 检测器在保留额头的裁剪内定位护目镜和未佩戴区域。结果为一行 JSON，坐标均以 EXIF 方向校正后的原图为准。检测结果包含框、眼点和判定原因，便于逐图核对。

- 一个护目镜框覆盖两眼，且检测结果没有冲突，输出 `wearing_goggles`。
- 护目镜框横跨双眼所在的范围并完全位于眼线以上，或明确检测到覆盖两眼的 `NO-Goggles` 区域，输出 `not_wearing_goggles`。
- 无可靠单脸、眼点不可用、只覆盖一眼、两类检测冲突或没有足够检测证据时，输出 `unable_to_determine`。

框的位置是对真实镜片轮廓的近似。YuNet 的脸部置信度与眼点几何检查无法直接证明眼睛在深色镜片或遮挡后可见。PPE 检测器来自公开的工业样本，普通眼镜、侧脸、透明与深色护目镜仍需用独立实验室照片核验。当前入口仅用于离线对照，现有网页继续使用原基线。

## 本机运行

在仓库根目录使用已安装 OpenCV 5.0.0 和 Ultralytics 8.4.174 的项目 `.venv`。这两个版本见项目依赖锁。将下列公开 ONNX 放进本机 `weights/`，从表中核对 SHA-256。

| 本机文件名 | 发布来源 | SHA-256 |
| --- | --- | --- |
| `face_detection_yunet_2023mar.onnx` | [OpenCV Zoo 公开权重](https://media.githubusercontent.com/media/opencv/opencv_zoo/47534e27c9851bb1128ccc0102f1145e27f23f98/models/face_detection_yunet/face_detection_yunet_2023mar.onnx)，MIT | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` |
| `safetyvision-v2-640.onnx` | [SafetyVision v2 公开权重](https://huggingface.co/ayushgupta7777/safetyvision-yolov8/resolve/56a71758b55f0e9f2b4b2d6b51a779a1f882da10/v2/best_640.onnx?download=true)，AGPL-3.0 | `ea18ae903a566e8fa76f3ee1c503075522dca269269315e9c862efa170430b35` |

```powershell
.\.venv\Scripts\python.exe -m src.inference.predict_goggles_position `
  --source 'photo.jpg' `
  --face-weights weights/face_detection_yunet_2023mar.onnx `
  --ppe-weights weights/safetyvision-v2-640.onnx
```

命令在 CPU 上执行，固定使用 640 像素的检测输入以及 0.90 和 0.25 的人脸与护具检测门槛。权重和原图只在本机读取。图中没有可靠单脸时，命令直接返回拒判原因。发布模型的类别和使用边界见模型卡。 [YuNet 模型说明](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) · [SafetyVision 模型卡](https://huggingface.co/ayushgupta7777/safetyvision-yolov8)

## 本机诊断结果

在相同的 6 张原图上运行新命令，对照冻结 MobileNetV3 Small 基线的已有结果。规则和检测门槛在对照前确定。图片只用作诊断。

| 样例 | 人工判定 | 原基线 | 位置对照 | 自动检测证据 |
| --- | --- | --- | --- | --- |
| 01 正面戴镜 | 佩戴 | 未佩戴 | 佩戴 | 护目镜框覆盖双眼 |
| 02 侧面戴镜 | 佩戴 | 未佩戴 | 无法判断 | 有眼点，缺少有效的护具检测框 |
| 03 戴透明镜 | 佩戴 | 未佩戴 | 佩戴 | 护目镜框覆盖双眼 |
| 04 完全未戴 | 未佩戴 | 未佩戴 | 无法判断 | 有眼点，缺少有效的未佩戴检测框 |
| 05 推到额头 | 未佩戴 | 佩戴 | 无法判断 | 有眼点，缺少有效的护具检测框 |
| 06 无人 | 无法判断 | 佩戴 | 无法判断 | 无可靠人脸 |

佩戴样例中，原基线漏报 3/3。位置对照判对 2/3、漏报 0/3、拒判 1/3。未佩戴样例中，原基线误报 1/2。位置对照误报 0/2、拒判 2/2。无人图拒判 1/1。拒判单独计数。这批图无法估计总体准确率，尤其是 04 和 05 还没有获得明确的自动判定。

另对 05 做了一次分段核验。人工框出的额头护目镜位于自动裁剪内，输入该框和自动眼点后，位置规则返回 `goggles_box_above_eye_line` 和 `not_wearing_goggles`。05 的自动流程缺少护目镜框，仍应计为拒判。
