# 护目镜识别下一轮迭代交付报告（Round3，2026-12-19）

> Round10 退役注记（2026-12-19 北京时间）：视频模块已按用户决定彻底下线并归档至 `.archive/video/round10/`；本文保留当时历史事实与数据，不再作为现行操作/入口。

本报告为 Round3 经理（OpenCode DeepSeek V4.1 Flash 1214 MAX；工作组经用户授权使用 `opencode` / `opencode-go/deepseek-v4.1-flash` 默认参数）在 M0–M7 规划下的本机交付汇总。原指定工作模型 `acpRegistry_glm_agent` / `glm-5.4` 因缺少 Z.AI API key 不可用，已立即上报、未自行替换，用户明确授权后切换并保持默认参数。详细过程与逐项证据在进展文档 [goggles-next-iteration-progress.md](goggles-next-iteration-progress.md) 及本机忽略目录 `dataset/interim/codebuddy1/round3/`。仅本机执行，未做远程部署/SSH 验证。

## 1. 里程碑结论

| 里程碑 | 状态 | 结论摘要 |
|---|---|---|
| M0 工程与性能基线 | **验收通过** | `.venv` 回归原 90/90、Node 17/17；发布三权重与 debug_007 来源 SHA 全匹配；默认三权重 CPU：course300 val 42/45（93.33%）、test 39/45（86.67%，宏 F1 88.63%，拒判 2/45），CPU 稳态 408–485 ms/张，峰值 RSS 756 MiB；GPU 未测。 |
| M1 千张数据定稿 | **验收通过** | `course1000_v1_20261219`：**1000 张 = 佩戴 450 / 未佩戴 550；train 700 / val 150 / test 150**（分区×类别 323/377、61/89、66/84）；922 组跨区 0；冻结 course300 300 条差异 0；G 独立复核 25/25 PASS、与 F 66 项数字 0 差异；1000 张 SHA 全一致、dHash 最小 9（≤6=0）；备用 45、排除/隔离 51。A 复核发现 `hy4gap:02` 不合格（净缺口 3），以 `hy4sup:01/02/03` 补齐（`hy4sup:02` CC BY 2.0 须署名）。 |
| M2 独立评估与困难样本 | **验收通过（基线未达建议目标）** | `challenge200_m2_20261219`：200 张挑战样本 dev 120 / holdout 80，11 类，Commons 200/200 开放许可与逐图证据，跨区组 0、与 course1000 无重复/近重复≤6=0；固定向日葵原始误判图未找到（证据缺口），以明确标注 CC0 自制替代项固定回归；M2b 独立复核 51/51 PASS、目视 111/111 同意；基线端到端 119/200（59.50%）、非真人拒识 55/80（68.75%）、佩戴 P/R/F1 15.00/20.00/17.14%、未佩戴误报 9/70、向日葵 PASS。 |
| M3 真效性与误判治理 | **部分达标** | 实现确定性有效性/质量门控与互斥原因体系，权重未改、未训练；正常真人开发集达标（course300 val 43/45=95.56%、覆盖 45/45；course1000 val 127/150=84.67%、覆盖 144/150=96.00%、误拒 4.00%、未佩戴误报 8/89=基线）；M2 dev 78.33%、holdout 62.50%、总 72.00%，非真人拒识 dev 97.92%/holdout 71.88%/总 87.50%，holdout 仍 7/32 非真人判 not_wearing；course300 test 40/45=88.89%、覆盖 42/45（较基线 43/45 低 1 例）；面屏/口罩误判未解；轻量判别器/困难负样本训练受授权阻塞。 |
| M4 训练与模型选择 | **未启动（授权阻塞）** | 未获 `--start` 训练明确授权，E00–E06 未执行；未产生/替换权重。 |
| M5 单人短视频引擎 | **首版验收（仅合成视频）** | 新建 `src/video/` 引擎（MP4 校验、真实时间戳 2/5/10 FPS 流式抽帧、复用统一推理入口、投票/置信度加权/连续确认/迟滞、四类总体+连续时间线、任务进度/取消）；单测 14/14；M5b 30 段合成视频：28/28 有效完成、2/2 异常正确、总体匹配 23/28（82.14%），5 项不匹配与 2 项部分偏差已列；真实连续人物视频未验证。 |
| M6 本机 Web 集成 | **验收通过（仅本机）** | 保留图片入口，新增视频上传/预览/进度/取消/总体判定/时间线点击跳转；后端 1 活动+2 排队、临时目录清理、复用常驻 worker 模型；Node 29/29、Python 后端 8/8、Web 7/7；真实本机 Chrome 8/8 场景、143/143 断言通过；经理修复 `main.ts` `video: worker` 并经正式 `scripts.serve` 冒烟复验。 |
| M7 工程整理与交付 | **验收通过** | 停用第二阶段 debug 与第一阶段 face 自动编号（9 个干净跟踪文件），无训练预检符合预期、回归 131/131；C 组 19 项 116.90 MiB 可逆归档与保护基线复检 145/0，42 项待核仅给建议（10 保留/32 后续归档）；受保护旧脏改动未提交；交付文档与链接检查完成。 |

## 2. 未达标、阻塞与风险

1. **训练授权阻塞（M3 泛化与 M4）**：M3 确定性规则对 M2 holdout 假脸（dolls_sculptures 等）泛化不足，非真人拒识 71.88% < 95%、7/32 非真人判 not_wearing；面屏/口罩与护目镜难区分；需要获授权后训练轻量真人有效性判别器或对人脸检测器做困难负样本微调，并补充面屏/口罩/侧脸遮挡/历史黑白护目镜数据；正式训练 E00–E06 亦需明确授权。禁止用 holdout/test 调参的纪律已遵守（M3b 仅用 dev/val 修复）。
2. **M3 阈值口径**：类别阈值 wearing 0.70 / not_wearing 0.50 与旧文档单阈值 0.70 描述不同，发布评审需确认并同步文档/前端说明；冻结 test 覆盖 42/45 较基线 43/45 低 1 例，需在下一验证集评估残余极小重试框/eye_occluded 误拒。
3. **M5 真实视频缺口**：30 段验证为静态帧拼接/黑帧/亮度变化合成视频，不冒充真实连续视频；真实戴上/摘下、遮挡、普通眼镜、光照变化、真实手机 H.264/HEVC、60s 1080p/100MiB 压力、多人视频未验证；M5b 5 项不匹配（缩放编码后无脸、普通眼镜反向排除未触发、亮度翻转、拟人非真人判 not_wearing）已作为下一轮输入。
4. **M6 本机边界**：仅 Windows Chrome 159 headless 验证，未验证远程/SSH 部署、其他浏览器/移动端、真实手机编码与真实人物视频；视频/图片共享模型按帧串行，长视频期间图片请求等待当前帧；Node 被异常硬杀可能遗留系统临时根目录（正常关闭/取消已清理）。
5. **文档/本机配置同步**：受保护未提交旧改动文件 `README.md`、`configs/README.md` 仍含 `name: auto` 旧描述，需维护者同步；本机 git 忽略的 `configs/local.yaml` 仍为 auto，训练/验证前须改固定实验名或传 `--name`。
6. **旧池元数据与备用**：`challenge200`/`course1000_v1` 旧池许可类别、来源 URL、作者、人脸框等历史缺失按 null 保留未编造；B 44 张未佩戴备用缺显式困难类别视觉标签（困难标签 0/44），作困难样本前需目视复核；`hy4sup:03` 为 DVIDS-origin 经 Commons PD 采纳并保留 caveat，可用 `hy4sup:04` 替补但仅 medium。
7. **未验证项**：GPU 推理/训练性能未测（基线 CPU）；M6 未做远程部署；M4 未训练；M5 真实视频未测。

## 3. 本机资产索引（均在 .gitignore 覆盖的 `dataset/`、`.archive/`、`docs/change_logs/` 下，不提交）

- 定稿数据：`dataset/processed/course1000_v1_20261219/`（manifest/index/face_boxes/groups/sources/backup/excluded/verification/independent_review/README/freeze_record；原图按 manifest 相对路径引用未复制）、`dataset/processed/challenge200_m2_20261219/`（manifest/index/groups/sources/excluded/verification/SUNFLOWER_REGRESSION/independent_review/README/freeze_record）。
- 原图与来源许可：`dataset/processed/course300_20261216/`（冻结集）、`dataset/interim/codebuddy1/...`（含 M2 挑战原图与 evidence/licenses、A_supplement 证据、D/B/F/G 产物）；未改动原图。
- 发布与回滚：`docs/releases/production-2026-12-16.md`、`production-2026-12-09.md`；权重 `weights/yolov8n-face.onnx`、`weights/goggles-yolo11n-cls-course300.pt`、`weights/goggles-reverse-type.pt`（均未改，SHA 与发布一致）；回滚分类权重 `weights/goggles-yolo11n-cls-reverse-v1.pt`（SHA 与 `production-2026-12-09.md` 一致）；发布依据 `results/debug_007/` 原样保留。
- 工程整理归档：`.archive/2026-12-19-round3-redundancy/`（19 项/1,611 文件，逐项哈希与回滚命令见 `dataset/interim/codebuddy1/round3/C_redundancy/cleanup_manifest.json`）；汇报材料归档 `.archive/2026-12-18-course-report/` 未动。
- 过程证据：`dataset/interim/codebuddy1/round3/{manager,A_supplement,B_spare,C_redundancy,D_integrity,E_baseline,F_consolidation,G_verify,M2_challenge,M2b_eval,M3_governance,M3b_remediation,M5_video,M5b_30clip,M6_web,M7_cleanup}/`；本机变更日志 `docs/change_logs/2026-12-19-0*.md`（git 忽略）及索引。

## 4. Git 分支、提交与推送

- 分支 `main`，既有远端 `origin`（https://github.com/mocadesuwa/ML_ppe_detection.git）。本轮按阶段仅提交阶段相关变更，不提交原图/逐图记录/权重/日志/密钥/运行产物，未强推，原有 28 行旧清理变更与未跟踪 `docs/plans/`、`yolov8n.pt` 原样保留未暂存。
- 阶段提交（均经 `git diff --check`/staged check 并 push，`git ls-remote origin refs/heads/main` 与本地 HEAD 核对一致）：
  - `057a7f7` Document next iteration M0 baseline
  - `2adc6f0` Record next iteration M1 course1000 freeze
  - `b83c2a1` Record next iteration M2 challenge baseline
  - `a68572e` Add inference validity gates and misjudgment reasons
  - `5577249` Add single-person short video analysis engine（M5）
  - `c63a5a0` Integrate local video tasks into web service and UI（M6）
  - 本次 M7 提交：Disable automatic debug numbering and document round3 delivery（M7 自动编号停用、进展/交付文档与 42 项建议；提交哈希以最终汇报及 `git log` 为准）。
- 回滚：各阶段提交可在对应分支回退；发布生产回滚目标沿用 `docs/releases/production-2026-12-16.md` 与 `production-2026-12-09.md`（未实际触发回滚）；数据冻结集后续变更须走新版本目录与差异记录，不原地改写。

## 5. 验证命令与结果

- 回归：`.venv\\Scripts\\python.exe tests/run_regression.py` → **131/131 OK**（含既有 90、M5 14、M6a 8、M3 15、M7a 净增 4）。
- Node：`npm --prefix server test` → **29/29**；`npm --prefix web test` → **7/7**；`npm --prefix server run check/build`、`npm --prefix web run check/build` 通过。
- 真实浏览器：M6b Chrome headless 8/8 场景、143/143 断言（证据 `round3/M6_web/frontend/acceptance_results.json`）；正式 `scripts.serve` 冒烟（`round3/M6_web/official_entry_smoke.json`）。
- 无训练预检：`.venv\\Scripts\\python.exe -m scripts.train` 退出 2 报自动编号停用错误、无目录创建；`--name course1000_e01_cls_20261219` 退出 0 仅计划、无训练（证据 `round3/M7_cleanup/`）。
- 未运行检查不算通过：远程部署/SSH、真实人物视频、GPU 性能与训练、其他浏览器未验证，按要求标注。

## 6. 建议下一步（需用户决策/授权）

1. 明确授权 M4 正式训练（`--start`）或先授权轻量真人有效性判别器/困难负样本人脸检测器训练，并先把本机 `configs/local.yaml` 改为固定实验名；按 `course1000_v1` train/val/test 划分执行 E00–E06，test 仅最终验收。
2. 收集 30 段按人物场次隔离的真实连续短视频（覆盖戴上/摘下/遮挡/普通眼镜/光照/无人非真人/异常编码）复跑 M5 并修复 5 项不匹配。
3. 评审确认 M3 类别阈值口径（wearing 0.70 / not_wearing 0.50）并同步受保护文档 `README.md`/`configs/README.md` 的 auto 旧描述。
4. 按 M7 建议处理 32 项后续归档（先处理 `.cache` 外部 Junction 与 PPT 归档核对），并考虑为 course1000 训练生成配置快照 `course1000_e0x_*`。
