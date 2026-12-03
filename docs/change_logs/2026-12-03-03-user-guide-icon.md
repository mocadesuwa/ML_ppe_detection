# 使用指南与独立图标

北京时间 2026-12-03 22:47。README 面向第一次体验课设的用户，给出 Windows CPU 环境、模型下载解压、启动、选图、识别、下载判断和排错步骤。本机启动器和 API 细节集中在 [local_demo.md](../local_demo.md)。

删除两份已交付的网页与启动器实施计划，以及仍将训练列为待办的空白实验记录模板。历史日志、CHANGELOG 和框架说明中的计划链接改为删除前的固定提交。已记录的实验规则、模型评估和数据来源仍可追溯。

使用 Invoke-WebRequest 重新下载公开模型，Get-FileHash 与发布摘要一致，Expand-Archive 后核对模型和相邻的推理记录。用项目现有虚拟环境和发布包模型对合成头像完成 CPU 判断。核对 PyTorch CPU 官方索引中两个 Python 3.12 Windows x64 wheel 均存在。本机未从零安装 Python 3.12 环境。用脚本检查修改文档中的相对链接与 Git 归档目标。未运行训练、封存评价或应用代码回归。

新下载模型通过现有服务的主页、模型列表和真实 CPU 识别请求，三个 HTTP 响应均为 200。CodeBuddy 的 DeepSeek V4.1 Flash 设计了[独立护目镜图标](../../assets/goggles.ico)。用 Pillow 解码 16、24、32、48、64、128、256 像素七种尺寸，逐一验证透明通道，并查看最大尺寸预览。`git diff --exit-code HEAD -- web` 确认网页与修改前一致。

定稿时再次检查图标。Windows 的 System.Drawing.Icon 按 256 像素打开时返回了其他尺寸，未将该项记为通过。Pillow 可逐帧解码全部七种原生尺寸，Windows LoadImageW 以七个目标尺寸分别加载均返回有效图标句柄。
