# 2 核 2 GB 推理评估

北京时间 2026-12-03 22:25。为评估小机部署，只更新本日志、索引和交接手册。

本机 Windows i7-12700H，绑定逻辑处理器 0、2，OMP_NUM_THREADS 和 MKL_NUM_THREADS 均为 2。用项目虚拟环境运行 python -u -m src.serve_demo --weights results/classification/goggles_v2_control/best.pt --device cpu --port 0。向 /api/predict 串行提交合成灰色 JPEG，检查设备为 cpu，HTTP 往返计时。输出见本机 build.log。

首次 224×224 请求 21518 ms，随后 20 次中位数 19.75 ms，范围 16.4–38.2 ms。主进程工作集 607.1 MiB，私有提交 1145.6 MiB。再提交 4000×4000 图片耗时 257.6 ms，累计工作集峰值 790.2 MiB，私有提交峰值 1329.2 MiB。另有启动进程工作集 4.2 MiB。22 次请求均 HTTP 200，测试退出码 0。

低频单进程小图推理可在精简系统试部署。未硬限整机内存，未测目标服务器、并发或浏览器占用。未改代码，未运行回归、训练或准确率测试。无剩余实施。
