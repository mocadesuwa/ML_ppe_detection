# Round 7 交付报告（2026-12-19 北京时间）

> Round10 退役注记（2026-12-19 北京时间）：视频模块已按用户决定彻底下线并归档至 `.archive/video/round10/`；本文保留当时历史事实与数据，不再作为现行操作/入口。

- 任务范围：Round 7 单一演示模型冻结、演示权重目录清理与离线归档、单模型性能/线程优化、单套常驻管线与约 100 人演示服务加固及本机真实模型压测、非真人/透明镜风险与本地数据分片处理、统一验收与 Git 交付。
- 规范：`docs/agent_development_standard.md` v1.0（2026-12-19）、`AGENTS.md`、根 `AGENT_HANDOFF.md`；基线 `main` `01b324f4fcc937f2ecdfc07ed58f2b86b6b8c57b`。
- 资源与并发：全局上限 20 含两经理（主经理方最多 10 = 经理+9 工作者，协作经理方最多 10）；OpenCode Go DeepSeek V4.1 Flash 1214（默认参数/MAX 按稳定性调整）。本轮未训练、未占用 GPU、未外采/下载/联网、未远程部署、未原地改冻结数据集、未删除任何数据/权重/回滚资产，未提交数据/权重/逐图证据/日志。
- 交付结论：**唯一演示模型保持 `course300-20261216`（`course300_20261216` / CPU），不升级、不启用 S2、不集成 M2/M3、无多模型/切换 UI；全服务 1 Node + 1 Python worker + 单套常驻管线；`weights/` 仅保留演示三权重与清单说明；约 100 人真实图片近同时提交实测 100/100 成功（排空 9.70s、P95 8.77s、吞吐 10.31 张/s、RSS 峰值 <1 GB）；100 会话只读页面 1100/1100 成功；真实 Chrome 最终 121/121 PASS；真实视频维持 1 活动+2 排队硬上限。**

## 1. 唯一模型版本、冻结 SHA 与模型决定

| 组件 | 标准路径（`weights/`） | 字节 | SHA-256 | 说明 |
| --- | --- | ---: | --- | --- |
| 人脸定位 | `weights/face.onnx` | 12139175 | `fd27189bfe5750a017648445700473459a6d02e7c3b0a3bfd8a54af77dd3b046` | 现役，未变；旧名别名已离线归档，参数仍解析标准名 |
| 佩戴主分类 | `weights/goggles.pt` | 3189378 | `23f84b58eb3cd3c6a9891d3d1984ccce5386f0c2bef9301c09a919a4581bdac3` | 唯一固定佩戴分类器，未变；无候选/ensemble 加载 |
| 普通眼镜反向排除 | `weights/reverse.pt` | 3202337 | `18df0912d5d5037dec57cbb7f0d3f299c2b4741dc6f268f36928be3064e52626` | 现役，未变 |
| 回滚分类（离线保留，不加载） | 原 `weights/goggles-yolo11n-cls-reverse-v1.pt` → `.archive/weights/offline/goggles-yolo11n-cls-reverse-v1.pt`（原文件名保留） | 3199713 | `2488feb304b0188dd86dff4216cb8c91b796bd2aff7353e8328df4fcb9843645` | 2026-12-09 `f067beb27e23-reverse-v1`；不自动加载/替换 |

- 演示运行时契约：`runtime_info() -> {model_version: "course300-20261216", training_dataset: "course300_20261216", device: "cpu", status: "standby"→"loaded"}`；`weights/manifest.json` 简化版 10,870 B，SHA-256 `f6108623db15d61787e1cd1c7f41013d499fa26406e2abc5bbec7873f10529e5`（schema v1：`release` + 3 条 `weights` + `offline_evidence` + `compatibility`，无 `candidates`/`initialization`/`rollback` 活跃项，无 S2/ensemble 执行分支）。
- **决定依据（已有同口径证据复核，R7-A01，`lead/R7-W01/REPORT.md`）**：Round 6 同口径 course1000 val 150（历史开发/选择集，非新盲测）中：
  - course300/现役 CPU：端到端 127/150=84.67%、覆盖 144/150=96.00%、佩戴 P 51/59=86.44%、R 51/61=83.61%、未佩戴 FP 8/89=8.99%；非真人拒识 dev 47/48=97.92%、holdout 23/32=71.88%、总 70/80=87.50%；真实视频干净重跑 acceptable 25/28=89.29%、primary 24/28=85.71%。
  - E06 seed123（最优单模型候选）：136/150=90.67%、覆盖 98.67%、P 51/55=92.73%、R 51/61=83.61%、FP 4/89=4.49% → 精确率 <95%、召回 <90%，不达标；E01/E04/E06 s42/s777/E07 s42/R6-S1 同理均未同时满足精确率 95%、召回 90%、真人准确率 90%、未佩戴 FP ≤5%、覆盖 ≥95%、非真人拒识 ≥95%、真实视频不退化。
  - R6-S2 三模型集成 val 142/150 达标但非真人 holdout 22/32=68.75%、总 69/80=86.25% <95%，且需要多模型同时加载/聚合，按用户“取消 S2 运行、多模型同时加载、用户切换/模型选择 UI，未达标保留现役 course300 切勿强换”要求取消并仅离线保留证据（`results/` 原样，不复制进 `weights/`、不加载）。
- 本轮不训练新模型（既有单模型均未达门槛，无新证据，避免无收益训练）；GPU 未使用。模型侧残余风险：非真人 holdout 71.88%（dolls 7/8 漏放）、透明/浅色护目镜、深色焊接镜、推额、面屏/太阳镜、3 个 val 标签边界样本（`HY4-N-721/701/684`）；无新独立盲测。

## 2. 单一演示配置与权重目录清理（A08，`lead/R7-A08/REPORT.md`）

- `weights/` 最终仅保留：`face.onnx`、`goggles.pt`、`reverse.pt`、`manifest.json`、`README.md`、`.gitkeep`（移动前 12 文件 → 移动后 6 文件）。真实权重仍 `.gitignore` 忽略，未入库。
- 6 个非管线文件同盘移动（不删除、移动前后 SHA/字节一致）到 `.archive/weights/offline/`：旧名同字节别名 `yolov8n-face.onnx`、`goggles-yolo11n-cls-course300.pt`、`goggles-reverse-type.pt`；回滚分类 `goggles-yolo11n-cls-reverse-v1.pt`；未用基础权重 `yolo11n.pt`、`yolo26n.pt`。校验/恢复清单 `.archive/weights/offline/CHECKSUMS.json`（6,287 B，SHA `b24ec5f413ed66daab4ac6823605a33879e0d620fa55d87f2c9ee05ad3ae06bb`，含原/新路径、字节、SHA、原因、恢复方法）。
- `src/inference/weights_manifest.py` 删除 ensemble/candidates/rollback/initialization 活跃校验死代码；fail-closed 只校验三生产权重存在/SHA/字节与发布 SHA 常量；未知/回滚摘要返回 `unregistered`/`None`，安全元数据不含路径；`runtime_info()` 在管线初始化时缓存发布元数据，不随每次 `/api/models` 重读 manifest（A09 F5 模型侧）。
- 旧别名兼容：`create_inference_pipeline()`/`classify_weight_path()` 在旧别名文件已离线时仍解析到标准名并做发布 SHA 校验（冻结 `configs/experiments/**` 原样未改且可复现；活跃配置 `configs/goggles_yolo.yaml`、`configs/local.example.yaml`、本机 `configs/local.yaml`（先备份 `lead/R7-A08/backup/configs_local.yaml.bak`）已改标准名；`scripts/{course1000_experiments,r5_interfaces,face_stage,local_config,verify_r5_assets}.py` 同步）。`scripts.verify_r5_assets --root .` 校验 `weights/` 允许列表、三标准权重/manifest 一致、旧名/回滚不在 `weights/`、归档 CHECKSUMS 自洽：**exit 0，overall_status=pass，9/9 checks，issues=0，warnings=0**。
- 演示入口 fail-closed（F2）：`inference_worker --local-config` 调 `inference_pipeline(..., require_release=True)`，`configs/local.yaml` 若含 `experiment` 或非发布/自定义权重会拒绝启动；演示服务只能加载标准三权重，无法通过本机配置静默切换模型/候选/回滚。`scripts/train` 无 `--start` 预检 exit 0，`face_weights=weights/face.onnx`。
- **回滚方式**：默认生产权重未替换，无需权重回滚；如未来显式授权回退到 2026-12-09 分类器：先停止本机服务/worker，核对 `.archive/weights/offline/CHECKSUMS.json`，将 `.archive/weights/offline/goggles-yolo11n-cls-reverse-v1.pt` 复制回指定显式路径并核对 SHA `2488feb3…645`（3,199,713 B），按 `docs/releases/production-2026-12-09.md` 与授权流程切换并回归；不自动加载/替换 `weights/goggles.pt`。代码回退使用 Git 提交历史，不强推。离线历史候选与 S2 证据保留 `results/` 原位不加载。

## 3. 单模型性能、线程与容量（R7-W02，`lead/R7-W02/REPORT.md`；最终代码复验 `lead/R7-lead/final_val_verify.json`）

- 环境：i7-12700H（20 逻辑核）、RAM 15.6 GB、Windows 11、Python 3.14.0、torch 2.11.0（CPU 推理，CUDA 未初始化）、OpenCV 5.0.0（无 CUDA）、onnxruntime 1.32.0（CPU/Azure）、ultralytics 8.4.174；device 全程 `cpu`。
- 冷启动：`create_inference_pipeline("cpu")` standby ~78–100 ms；首次推理懒加载 face/classifier/reverse 2.47–3.31 s；RSS standby ~541 MB → loaded ~746 MB，常驻/峰值约 762–800 MB（单 worker）。
- 现役 2/2 线程基线：24 张真实 val 图 mean 141.7–144.9 ms、P50 135.0–137.6 ms、P95 199.8–225.2 ms、吞吐 6.90–7.05 img/s；分阶段均值 162.0 ms/张：解码 7.1 ms(4.4%)、人脸检测/重试/几何 131.7 ms(**81.3%**)、佩戴分类 11.4 ms(7.1%)、反向 9.3 ms(5.7%)、其他 2.5 ms(1.5%)。瓶颈仍为人脸阶段。
- **优化并已合入**：`src/inference/goggles_yolo.py` 设 OpenCV 线程默认 **8**（环境变量 `GOGGLES_CV_THREADS` 可覆盖，1..64 clamp；在 `_load_classifier` 重新应用以防 Ultralytics 重置）、torch 线程默认 **2**（`GOGGLES_TORCH_THREADS` 可覆盖）。24 张基准 cv8/torch2 mean 95.4 ms/P50 87.4 ms，较 2/2 快 ~1.47×；全量 val150 输出逐位一致（label/reason/face_box 0 差异、概率最大差 0.0；8/8 配置最大概率差 ≤1e-6 且标签/框一致未选）。
- **最终代码 production CPU val150 复验**（含简化 manifest/元数据缓存/线程默认）：**127/150=84.67%**、覆盖 144/150=96.00%、P 51/59=86.44%、R 51/61=83.61%、未佩戴 FP 8/89=8.99%、reasons `yolo_classified` 142/`yolo_low_confidence` 6/`ordinary_eyewear_veto` 2，与 Round 6 E00 基线逐项一致（label/reason/face_box 0 差异，概率最大差 1e-6；`lead/R7-lead/final_val_verify.json`）；墙钟 mean 104.6 ms/P50 84.0 ms（共享主机），device 全 `cpu`，权重 SHA 全匹配。
- 容量估算（单 worker FIFO，实测驱动）：100 张图按 ~10 ms×100/实测吞吐外推排空 ~10–15 s（真实服务实测 9.70 s）；队列准入 100、字节预算 128 MiB、排队超时 60 s（协作方 E02 实现，见下）；未为并发增开多 worker/多进程（保持单套常驻管线，显存/内存/CPU 约束）。

## 4. 服务端/Web 单一常驻管线与约 100 人实测（协作经理 E01–E09；`r7_coord/engineering.md`、`engineering/E09/REPORT.md`、`E06/REPORT.md`）

### 4.1 常驻单管线与加固（A09 审计 + 协作修复）

- 确认实现为 **1 Node HTTP 服务 + 1 常驻 Python worker + 1 套常驻管线（`SerializedPipeline` 单锁，图片 `DemoApplication` 与视频 `VideoApplication` 共用）**；`create_inference_pipeline`/`_load_face`/`_load_classifier`/`load_reverse` 各仅 1 次（E01 实测），无每请求/会话/进程重载；`/api/models` 单模型四项且无路径；无模型切换/选择 UI/参数（非法模型如 `s2_ensemble` 返回 HTTP 422 不触发加载）；旧权重/回滚/候选不加载。
- 演示服务加固：`main.ts`/`inference_worker.py` 默认设备统一为 **cpu**（F1；`--device 0` 仍可显式指定但演示默认/文档固定 CPU）；图片准入 100、字节预算 128 MiB、排队超时 60 s、上传 8 MiB/15 s、超限/超时明确 503 + 可读 JSON、拒绝时 drain 上限、`Connection: close`；`readBody` 上界改为 `min(maxUploadBytes, declared)`（F6）；视频严格 1 活动+2 排队（含上传预约 3），取消/断连/关闭清理、动态终态记录 16 条；Web 去除 30s 硬编码，增加排队前方人数/繁忙/超时/错误恢复/视频队列满提示，无模型选择/无空闲轮询放大（E06 测得 `/api/models` 仅 4 次且 idle 增量 0）；压测工具 `server/tools/r7_loadtest/`（真实入口、真实模型/数据、安全停止、PID/内存采样、结果 SHA 隔离核对）。
- 未改/保留项：F3 worker 意外退出整服务停止（人工重启+预热，当前不增开多 worker）；F4 执行阶段未加超时（排队/上传有超时）；F7 API `sample_fps` 上限保持，文档强调勿并发视频；F8 视频满队早拒 drain 保持；F10 服务仅 `127.0.0.1` 回环 + Host/Origin 白名单（100 个独立设备直连不在本轮授权范围，需另案代理/部署）。`/api/models` 100 会话 P95 112ms 实测未构成阻断，未加缓存以保持运行状态实时性。

### 4.2 E09 本机真实模型压测（17:44:43–17:48:49，端口 8796，`server/dist` 冻结、真实 val 100 张与真实 clip05；clean watch 重跑 17:51:21–17:52:20）

| 情景 | 实测结果（严格区分成功/503/超时） | 延迟/吞吐/资源 |
| --- | --- | --- |
| ① 100 人现场观看等效 `watch`（单演示会话） | 10 静态+`/api/models` 全 200；1 张真实图 `wearing_goggles`（`standby→loaded`）；真实 clip05（9.88s/50 帧, 5 FPS）`succeeded`、`wearing_throughout`；首轮总墙钟 42.78s；clean 重跑 17:51 首图 6.011s、视频 51.47s、总 58.18s；重跑 2 17:57 首图 5.435s、视频 45.51s（共享机负载/片段差异如实并列 3 次） | 首轮冷图 2.994s/视频 39.07s；clean 6.011s/51.47s；重跑 2 5.435s/45.51s；页面 129.7–146.4 ms；Node+worker RSS 峰值 1239.1–1274.8 MB；ready 1 次、worker 退出 0 |
| ② 100 浏览会话 `sessions`（100×11=1100 请求） | **1100/1100 HTTP 200，0 失败**；未触发推理（保持 standby） | 1.109 s、约 991.9 req/s；全请求 P50 93.9 ms/P95 151.2 ms；`/api/models` P50 53.0/P95 112.2 ms；RSS 峰值 94.6 MB |
| ③ 100 张不同真实 val 图近同时提交 `images_1/10/25/50/75/100`（每级新服务+预热+750ms 队列轮询+恢复探针） | **1/1、10/10、25/25、50/50、75/75、100/100 全 HTTP 200 有效结果**；0 个 503/超时/断连/错误；结果隔离 0 错配（100/100 `source_sha256` 对应各自上传）；恢复探针全成功 | 排空 0.137/0.898/2.036/4.526/7.269/**9.702 s**；吞吐 7.3/11.1/12.3/11.0/10.3/**10.31 成功/s**；100 级暖态端到端 P50 **4.798 s**/P95 **8.765 s**/max 9.677 s；推理 elapsed P50 78.35/P95 101.18 ms；RSS 峰值 798.6→**956.7 MB**；可用内存≥4143 MB；worker 子进程集合恒定 1 套、ready 1 次、无重启/无重载 |
| ④ 混合 `mixed`（6 路真实视频+25 图） | 视频 **3 个 202 接收（1 活动+2 排队）**、**3 个 503「视频分析队列已满」**（5–23 ms JSON）；3 接收视频全部 `succeeded`（`wearing_throughout`，processing 39.45/36.75/33.92 s，总 111.21 s）；25 图 **25/25 成功**、0 超时 | 视频占管线时 25 图排空 11.412 s，端到端 P50 5.934/P95 10.058 s（无视频 25 图 P50 1.087/P95 1.939 s）；RSS 峰值 1287.7 MB；视频任务临时目录无残留 |
| ⑤ 取消 `cancel` | 排队 DELETE 18.3 ms → 200 cancelled；处理中 DELETE 942.8 ms → 200 cancelled（worker 取消生效）；取消后名额释放、新视频 202 accepted、再取消 200；停止后端口关闭、0 残留 PID、0 临时目录 | READY 1 次、无 worker 退出 |
| 真实 Chrome 浏览器 `E06 run_final_20261219`（17:55:40–17:56:50，源码/构建稳定） | **121/121 PASS / 0 FAIL**（图片、真实视频、取消、排队/繁忙 UI、运行信息四项、无路径泄露、console/network 0 错、cleanup 后端口 0/自有进程 0/临时根清理） | `codeStability runtimeStable/sourceStable=true`；RSS 峰值约 1.2 GB；`clip01` 视频分析 18.11 s（片段内容相关） |

- 口径与限制：100 张 val 图约 25 MB 未触发 128 MiB 字节预算（大量近 8 MiB 大图/慢盘/混合长视频时保护会触发 503，不得计为成功）；未做 100 路视频并发（1+2 硬上限，禁止同时解码 100 路）；watch 两次耗时差异（冷图 2.99 vs 6.01 s、clip05 39.07 vs 51.47 s）如实披露，共享机负载/片段旋转补检影响大，演示前须以实际素材预热实测；首轮 watch 开头与主经理 val150 复验重叠约 23 s，故已另做 clean 重跑并把两次数据并列；其它场景在重任务结束后执行无争用。
- **容量边界结论**：单模型单管线 CPU 可承担 100 个只读会话与 100 张常规尺寸图片近同时提交（P95 8.77 s、RSS <1 GB）；视频处理重（10 s clip05 单段 38–39 s CPU），混合时 3 接收视频需 ~111 s 且图片 P50 升至 ~5.9 s；**不承诺 100 人实时提交或视频并发**。稳妥演示：现场单会话/集中代提交分批 + 预热门控；100 人主要作为观看端或只读会话；短视频单独演示并预热。

## 5. 非真人拒识/透明镜分析与本地数据分片（只读，不改冻结集）

- **非真人拒识与透明镜（R7-W03，`lead/R7-W03/REPORT.md`）**：复核现役基线（非真人 dev 47/48=97.92%、holdout 23/32=71.88%、总 70/80=87.50%；val 127/150、覆盖 144、P 51/59、R 51/61、FP 8/89），逐图复核 R6 351 行证据与 1050 阈值网格 0 差异。六组错误并集 38 例现役 17 错/21 对：透明/浅色 14 例现役 4 错、深色焊接 8 例 5 错（`HY4-N-719` 高置信漏判、`HY4-N-730` veto 改判）、推额 3 例 2 错、普通眼镜 4 例 1 错。C1/C2 门控候选（C1 val 覆盖 144→143、C2 仅 dev 单例且 holdout 0 变化）、分类阈值（有效安全候选 0；tw=0.60 还令 holdout 非真人 23→22 变差）、反向规则（P0 失救回、P2–P5 伤 `HY4-N-676`、P14 降覆盖等）**均不合入；保持现役权重/阈值/门控/反向规则/CPU 不变**；演示仅用单人真实清晰正面/近正面图片、避开玩偶/插画/面屏/侧脸遮挡/高压困难例，显式展示“无法判断”与人工复核兜底，禁止硬编码/模拟/伪造输出。
- **疑难标签 105+3 本地分片（R7-W04A/B，`lead/R7-W04A/REPORT.md`、`lead/R7-W04B/REPORT.md`）**：从 R6-05A 193 行候选中按 `needs_visual_review=true` 筛出 105 条（wearing 82/not_wearing 23），按 uid 字典序分片 A 前 53（HY4-C-cb16__6605..HY4-F-69）、B 后 52（HY4-F-7..HY4-N-578），A∩B=0；原图/显示图/哈希核对通过。A 建议保留原标签 34（全 wearing，仍需人工目视透明性）、未来人工复核 19、改标候选 0、证据不足 0；B 建议保留 50、未来人工复核 2（HY4-F-88、HY4-N-575）、改标候选 0；全部标“需人工目视复核”不臆断。3 个 val 边界候选单列：`HY4-N-721`（推额双眼暴露现 wearing）建议人工仲裁考虑 not_wearing；`HY4-N-701`、`HY4-N-684`（透明侧翼防护镜现 not_wearing）建议人工仲裁考虑 wearing 并统一口径；**冻结标签/原图/checksums 未改，不用于调参**。
- **无单脸裁片 20 项（R7-W05，`lead/R7-W05/REPORT.md`）**：20 条 train（19 wearing/1 not_wearing）复现 matched_faces 20/20（18 条 0 脸、2 条 2 脸）；互斥根因：`input_rejected` 2（>8 MiB 1、>1600 万像素 1）、`multiple_faces` 2、`no_reliable_face` 2、`yolo_low_confidence` 14、`face_too_small`/decode/other 0；生产入口真实输出与裁片导出侧（单次 640 前向阈值 0.45 且要求单脸）解释一致。建议 `future_rebuild_crop` 11（10 wearing+1 not_wearing，含 5 严格透明正例）、`manual_review` 6、`label_boundary_review` 2、`not_recommended_fix` 1；当前 train 无裁片 20/700=2.86%，wearing 缺 19/323=5.88%、严格透明缺 7/53=13.21%（未来新版本规划口径；本轮未写 dataset/未生成裁片）。
- **26 条许可空值本地核查（R7-W06，`lead/R7-W06/REPORT.md`）**：仅本地证据复核（无外网），26 条全部 `course1000/train`（22 wearing/4 not_wearing），`sources.csv` 空值、`licenses.json` primary.license=null、manifest 占位一致；**19 条本地线索（D1 当前 public 复核引用 9 = NASA 3+DVIDS 6；D2 旧 SH17 probe photo_id 5；D3 旧 review/cache 来源页 5）+ 7 条未解（NASA 3/Commons 2/Prelinger 2）与既有记录一致**；66/66 evidence_refs 文件存在且 bytes/SHA 匹配、26/26 原图定向 SHA 匹配；19 条均未构成可直接确认的正式许可值（D2 通用声明冲突、D3 无许可文本/近似候选），**保持 26 条 null 不猜、不建议自动补值、不改冻结记录/checksums**；后续由人工按 REPORT §7 顺序核验后再走新版本流程。

## 6. 验证、CI 与本机证据

- **最终集成快照验证（2026-12-19 17:58–18:00，冻结工作树，日志 `.cache/dataset_work/temporary/r7_coord/lead/R7-lead/final/`）**：
  - `.venv\Scripts\python.exe -B -X utf8 tests/run_regression.py` → **exit 0，Ran 305 tests in 53.025s，OK**（`python_regression.log`；含 R7 新测试、F2/F5 新测试与 24 个既有测试文件）。
  - `server npm test` → **exit 0，47 tests / 47 pass / 0 fail**（含真实 Python worker 合成 MP4、元数据等；`server_test.log`）；`server npm run check`、`web npm run check` 协作方已跑 exit 0，E01/E06 复核。
  - `web npm test` → **exit 0，24 tests / 24 pass / 0 fail**（`web_test.log`；含 `web/test/app-behavior.test.js` 繁忙/排队/超时/取消/无模型选择/无轮询放大）。
  - `.venv\Scripts\python.exe -B -X utf8 -m scripts.verify_r5_assets --root .` → **exit 0，overall_status=pass，9/9 checks，issues=0，warnings=0**（`verify_r5_assets.json`）；`git diff --check` exit 0（仅 LF/CRLF 提示）。
  - production final-code CPU val150：127/150 等与 R6 E00 基线一致（§3）；真实入口权重/SHA/线程/元数据：`lead/R7-A08/REPORT.md`、`lead/R7-A08/after/inference_checks.json`、`E01/REPORT.md`。
  - 真实 Chrome 最终验收：E06 `run_final_20261219` **121/121 PASS**（`engineering/E06/REPORT.md`、`engineering/E06/run_final_20261219/{checks.json,browser_report.json}`）；此前 `run_final_integrated` 115/121 的 6 项失败已定位为 CDP 响应体缓存 eviction（UI 实际正确）及并发重建 dist，冻结后修复采集方式重跑全通过，旧运行保留为诊断证据不计最终通过。
- 证据索引：主经理 `.cache/dataset_work/temporary/r7_coord/lead/{R7-W01,R7-W02,R7-W03,R7-W04A,R7-W04B,R7-W05,R7-W06,R7-A08,R7-A09,R7-lead}/`；协作经理 `.cache/dataset_work/temporary/r7_coord/engineering.md`、`engineering/FINAL_REPORT.md`（文件清单/限制）、`engineering/E01..E09/`（含 E03 38/38、E06 121/121、E08 4/4、E09 压测）、`.cache/dataset_work/validation/r7/`；协调板 `r7_coord/lead.md`；本机变更日志 `docs/change_logs/2026-12-19-13-round7-delivery.md`（Git 忽略）。

## 7. 风险、运行指南与回滚摘要

- **运行指南**：见 [docs/round7-demo-guide.md](../round7-demo-guide.md)（固定单模型/单管线、启动 `python -m scripts.serve --device cpu --port 8765`、只读 `/api/models` 核对四项信息、预热门控、停止与残留检查、三种“100 人”情景实测边界与错误解释、故障恢复、安全停止条件、已知模型局限与演示话术）。真实模型能力边界：手动核对 SHA、演示前用真实素材试跑并记录输出、不硬编码 clip/样本、不伪造/模拟结果。
- **演示建议**：①推荐大屏单会话观看/集中代提交，开始前预热 1 张真实图，视频选择已实测的 5–15 s 清晰单人片段并预热；②100 个浏览会话仅看状态/结果页很轻（实测 P95 151 ms、不加载模型）；③100 人近同时提交常规照片实测 100/100 成功但视频混合会明显降速且不承诺实时，请分批/限流并显示排队/503 提示，勿把 503/排队计为成功；④严格禁止多开 Python worker/多进程各载一套模型、禁止 100 路视频同时解码、禁止修改权重/阈值绕过保护；⑤故障恢复：worker 意外退出服务停止且不自动重启，需人工重启服务并预热；队列满/超时/字节满返回明确 503/可在恢复后重新提交；⑥仅本机 `127.0.0.1` 回环演示，100 个独立设备直连需另行授权代理/部署方案。
- **模型残余风险**：非真人（尤 dolls/sculptures）holdout 拒识 23/32=71.88%，透明/浅色与深色镜、推额、面屏、遮挡/侧脸可能误判或拒判；3 个标签边界候选与 105 条 train 弱提示需人工仲裁/复核后再立新版本流程；本轮无新增盲测。
- **回滚**：默认权重未替换；分类回滚目标离线在 `.archive/weights/offline/goggles-yolo11n-cls-reverse-v1.pt`（SHA `2488feb3…645`），按 §2 显式复制核 SHA + 2026-12-09 发布记录与授权流程切换并回归；旧别名/历史证据按 `weights/README.md` 恢复说明显式恢复；代码回退用 `e097d76`/`0ce1abd` 等 Git 历史，不强推。

## 8. Git 提交与远端

- 基线：`main` `01b324f4fcc937f2ecdfc07ed58f2b86b6b8c57b`（工作树开工 clean）。
- 阶段提交（按阶段选择性 `git add` 指定路径、`git diff --cached --check`、未强推，保留并提交全部本轮代码/测试/文档；不提交数据/权重/日志/逐图证据/本地配置）：
  - `e097d76` — `feat: freeze single demo weights and tune CPU inference threads`（18 文件：单一演示 manifest/权重说明/离线 alias 解析/线程默认与配置、活跃脚本标准名、F2 require_release、相关测试）。
  - `0ce1abd` — `feat: harden single-worker demo concurrency and add demo guide`（19 文件：默认 CPU、图片准入 100/128MiB/60s/readBody 边界、Web 繁忙/排队/超时提示、视频/取消清理相关测试与工具、R7 demo guide、README/部署/服务/前端文档、R7 服务测试）。
  - 本报告 `docs/reports/round7-delivery.md` 作为后续文档提交推送；最终 `origin/main` HEAD 以收尾 `git ls-remote` 与 `AGENT_HANDOFF.md`/本地日志记录为准。未提交真实权重、原图、逐图证据、results/、日志、`.archive`、`.cache`、`configs/local.yaml`。
- 回滚代码：按提交历史回退本轮提交并按 `weights/README.md` 恢复旧名/回滚权重；不重写历史、不强推、不覆盖他人修改。
