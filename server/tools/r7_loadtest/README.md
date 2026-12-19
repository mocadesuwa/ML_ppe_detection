# Round 7 本机压测工具（loadtest_r7.py）

真实模型、真实服务入口、真实本地数据；不模拟模型吞吐。

## 用途

在单机（建议 8795–8798 测试端口，不占用演示端口 8765）启动 `node server/dist/src/main.js --server-preview --device cpu` 与常驻 Python worker，按场景压测并输出 JSON/Markdown 证据到本机 `.cache` 目录（不提交 Git）：

- `watch`：100 人现场观看等效（1 个演示会话：页面 10 个资源 + 1 张真实图 + 1 段真实短视频）。
- `sessions`：100 个并发浏览会话（每个 `/` + 9 个静态资源 + `/api/models`，默认 1100 请求）。
- `images`：1/10/25/50/75/100 张不同真实本地 `dataset/goggles/val` 原图近同时提交；默认每级新服务 + 预热，100 级每请求带唯一 `X-Queue-Id` 并模拟页面每 750 ms 轮询 `/api/queue`。
- `mixed`：6 个短视频请求（最多 1 活动 + 2 排队，其余 503）+ 25 张真实图片并发。
- `cancel`：排队中/处理中 DELETE 取消、名额释放、临时目录清理。

## 复现

在仓库根目录：

```powershell
.venv\Scripts\python.exe server\tools\r7_loadtest\loadtest_r7.py --scenario all --port 8796 --out-dir .cache\dataset_work\temporary\r7_coord\engineering\E09\run_repro
```

单独场景示例：

```powershell
.venv\Scripts\python.exe server\tools\r7_loadtest\loadtest_r7.py --scenario images --levels 1,10,25,50,75,100 --port 8796
.venv\Scripts\python.exe server\tools\r7_loadtest\loadtest_r7.py --scenario mixed --mixed-videos 6 --mixed-images 25 --port 8796
```

依赖项目 `.venv` 中的 `psutil`、`requests`；工具只清理自己启动的 Node 进程树（`taskkill /PID <pid> /T /F`）并确认端口/PID 残留，不触碰其他进程。工具把每个测试实例的 `TEMP/TMP` 指向本次运行目录，便于核对视频临时目录清理（其中 `torchinductor_*` 为 PyTorch 运行时缓存，不是视频任务临时目录）。

## 安全停止与口径

- 严格区分：HTTP 200 且返回有效预测才算成功；503（队列满/字节满/排队超时）、超时、断连、其他错误单列，排队不计成功。
- 记录 Node+worker 内存峰值/可用内存、worker 子进程 PID 集合、ready/worker 退出日志行、`standby→loaded`、每成功响应 `source_sha256` 与上传 SHA-256 是否一致、恢复探针、端口/进程/临时目录清理。
- 安全阈值：Node+worker RSS > 3 GB 或系统可用内存 < 1.5 GB 时记录并停止后续图片等级；请求/场景超时默认 120 s；不会同时解码 100 路视频。
- 实测结果见 `.cache/dataset_work/temporary/r7_coord/engineering/E09/REPORT.md`（本机证据，不提交）。
