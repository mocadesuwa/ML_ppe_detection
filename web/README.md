# 本机识别前端

`src/` 保存 TypeScript 源码，`dist/` 保存由 Node 服务提供的页面与编译后的普通脚本。脚本是独立 IIFE（`theme.js`、`video-logic.js`、`model-status.js`、`app.js`、`training.js`），由 `index.html` 以普通 `<script>` / `<script defer>` 加载，不引入打包器、模块加载或外部 CDN；浏览器运行时不依赖 Node。

## 编译与测试脚本

需要 Node.js 与 npm（本机以 Node v24.16.0、npm 11.13.0 验证）。项目本地开发依赖只有精确版本的 TypeScript，装在 `web/node_modules`（不入 Git），不使用全局安装。

```bash
cd web
npm ci          # 按 package-lock.json 安装
npm run build   # 生成 dist/*.js（含 video-logic.js、model-status.js）
npm run check   # 只做类型检查
npm test        # 先构建，再运行 node:test 测试（video-logic、model-status、app-behavior）
npm run watch   # 修改源码时持续编译
```

`dist/*.js` 是构建产物，随源码一起提交；修改前端逻辑时编辑 `src/` 下的 TypeScript，再运行 `npm run build`，不要直接改产物。构建只依赖 `src/`、`tsconfig.json`、`package.json` 与锁文件，`node_modules` 缺席时用 `npm ci` 重建即可。

## 页面组成

- `dist/index.html`：合并为单一识别窗口 `#workspace`，默认只显示一个空上传区 `#dropzone`，同一个文件输入和拖放区同时接受 JPG / PNG / BMP / WebP 图片与 MP4 短视频，页面上不再有并列或可切换的两套图片/视频工作区。首屏展示 4 项运行信息：模型版本、训练集、运行设备、状态（数据来自 `/api/models` 中 `id` 为 `yolo_two_stage` 的模型项，并在连接、图片识别完成和视频分析完成后静默刷新，具体见 `model-status.ts` 与 `app.ts`）。页面只展示单一固定演示模型，不提供模型切换入口。选中或拖入文件后按文件类型自动进入图片识别或短视频分析：只显示当前类型对应的预览、参数、操作与结果；启动识别后展开共享结果卡 `#result-card` 内的对应结果面板，桌面并排显示预览与结果，窄屏改为上下排列。下方模型资料常驻展示人脸定位、佩戴判断和普通眼镜复核流程，训练曲线、模型评估和数据与规则可分别展开。
- `dist/style.css`：页首参考 [Codex 产品页](https://openai.com/codex/) 的简短标题和操作入口，识别区延续 Penpot Hub / ApeWTF《Dashboard UI Starter Kit》的深色画板、细描边和薄荷绿重点。窄屏改用单列，并保留键盘焦点及减少动态效果支持。视频分析沿用同一主题，时间线色块按佩戴（薄荷绿）、未佩戴（琥珀）、无法判断（中性）配色。
- `src/app.ts` → `dist/app.js`：统一窗口的拖放/选文件自动分流、图片预览与异步推理、视频本地预览与分析、重连、队列、错误处理与 JSON 下载：
  - 启动时读取 `GET /api/models`，从 `models` 中 `id` 为 `yolo_two_stage` 的项渲染首屏 4 项运行信息（模型版本、训练集、运行设备、状态；字段缺失或格式不符时用安全占位文案，不崩溃、不展示本机路径），并在连接、图片识别完成、视频分析完成后静默刷新 `/api/models`。同一响应中的 `video` 能力用于渲染视频入口；若 `video` 为 `null` 隐藏视频提示并只保留图片格式说明，否则用其限制渲染上传提示、采样帧率/时序方法选项与并发说明。
  - `selectInputFile()` 先释放旧预览/结果与在途任务，再用 `VideoLogic.classifyInputFile()` 按 MIME 与扩展名判定为图片或视频；仅显式点击“开始识别”或“开始视频分析”才会发送 `POST /api/predict` 或 `POST /api/video`，选择、更换、拖入、清空和类型切换都不会自动提交。无扩展名或文件类型不符时在空状态显示可恢复错误，随后重新选择合法文件即可清除错误继续。每次更换/清空只保留当前一个文件，旧类型的预览、结果、错误和下载链接不会带到另一类型。
  - 图片识别排队时每 750 ms 用随机的 `X-Queue-Id` 请求 `GET /api/queue`，显示前方任务数与“前方 N 个任务 · 取消排队”（仅排队中可取消，取消后保留原图）。503 原样展示服务端中文错误：队列满、图片字节过多时标题为“识别服务繁忙”，排队超时（错误含“超时/已超过”）时标题为“排队超时”，并统一追加“当前图片已保留，可稍后点击‘重新识别’。”；429 显示“请求过于频繁”；断连或上传超时提示检查网络并重新连接。
  - 选择或拖入 MP4 后仅用本地 ObjectURL 在 `<video>` 预览并显示文件名、大小、时长与分辨率，不上传；点击“开始视频分析”才用 `POST /api/video?sample_fps=...&method=...` 上传原始 MP4 字节。视频预览探测失败时清除预览与该文件，回到空上传状态并显示可恢复错误。
  - 轮询 `GET /api/video/:id` 显示排队序号、阶段、百分比、已采样帧数与当前时间戳；点击取消调用 `DELETE /api/video/:id`，等待服务端确认后保留当前视频预览并显示取消状态；分析/取消期间禁用提交按钮与参数选择，但“更换”“清空”和拖入始终可用：选择新文件或切换类型时中止图片请求、停止轮询定时器、对仍活动的视频任务发送 `DELETE /api/video/:id`、等待清理完成后再提交新的视频任务，并撤销旧 ObjectURL、暂停并卸载旧 `<video>` 预览、隐藏旧结果，不隐式重提。提交失败为 503/429 时保留服务端错误并追加“当前视频已保留，可稍后点击‘再次分析’。”，标题为“视频分析服务繁忙”；上传超时/断连提示检查服务是否运行，状态查询连续失败 3 次后提示“视频任务状态查询中断”并显示连接中断。
  - 成功后严格按后端 `result` 渲染总体判定（`wearing_throughout` → 全程佩戴、`not_wearing_segment` → 存在未佩戴时段、`not_wearing_throughout` → 全程未佩戴、`unable_to_determine` → 无法判断）与原因、各状态时长、有效覆盖率、有效时段佩戴率、连续无重叠时间线与片段原因、采样帧列表。点击时间线色块、片段列表项或采样帧会设置预览 `video.currentTime` 到对应 `timestamp_s`，高亮片段/帧并显示该帧 `label/status`、原因、`confidence`、`probabilities`、`face_box`（在预览上叠加人脸框）与 `timestamp_s`；支持下载与后端 `result` 完全一致的 JSON。
  - 更换/清空文件、切换类型、重新分析以及 `pagehide` 时撤销预览/结果/下载 ObjectURL、清空下载链接、暂停并移除视频 `src`、取消定时器与在途请求/活动视频任务（`pagehide` 使用 keepalive `DELETE` 作为尽力清理）；新文件会重置旧结果。回环地址显示本机文案，经代理访问时提示文件在服务器中处理。
- `src/video-logic.ts` → `dist/video-logic.js`：统一的纯展示/交互逻辑（总体与帧状态中文映射、时长/百分比/时钟格式化、时间线宽度、点击命中片段与证据帧跳转目标、基础文件类型/大小校验与限制提示、`classifyInputFile` 按文件名/类型判定图片、视频或不受支持），不直接操作 DOM，由 `web/test/video-logic.test.js` 在 Node 中测试，同时通过全局 `GogglesVideoLogic` 供 `app.js` 使用；需在 `server/src/http.ts` 静态资源表与 CSP 中登记（`media-src 'self' blob:`）。
- `src/model-status.ts` → `dist/model-status.js`：首屏运行信息的纯展示逻辑，不直接操作 DOM，不依赖 Node；把 `/api/models` 中 `id` 为 `yolo_two_stage` 的模型项字段映射为中文标签：当前演示版本 `course1000-e06-seed123-demo`（安全 token 原样展示，非硬编码版本白名单）、未登记权重 `unregistered` → 未登记（自定义权重）；`training_dataset` 演示集 `course1000_v1_20261219`、未登记 → 未登记/未提供；`device` 的 `cpu` → CPU、`cuda:N` → GPU N（CUDA）；`status` 的 `standby` → 待加载、`loaded` → 已加载、`error` → 加载失败。缺失或不符合安全 token 正则（`[A-Za-z0-9._-]{1,64}`，包括任何路径样式字符串）的值回退为“未知”（版本、状态）或“未提供”（训练集、设备），不展示本机路径；通过全局 `GogglesModelStatus` 供 `app.js` 使用，由 `web/test/model-status.test.js` 在 Node 中测试，并登记为静态路径 `/model-status.js`。
- `src/training.ts` → `dist/training.js`：根据 `dist/training-summary.json` 展示分类器的首轮、最佳轮和末轮验证指标，以及历史三组和 course300 新训练实验的 50 轮曲线。模型评估面板展示三人组 300 张数据集在 45 张测试整图上的基线、改进版与新训练模型逐张实测：整图判对、定位、Macro F1、佩戴召回、误报、拒判指标表，以及三版混淆矩阵和两类 F1。数据与规则面板展示三种判定和 300 张数据集的训练 210 / 验证 45 / 测试 45 划分、来源分组说明。新训练实验使用训练集和验证集，测试集仅用于最终评估；线上推理仍使用当前发布权重。详见[数据集说明](../dataset/README.md)、[course300 复现与实测](../docs/reports/course300-reproduction.md)、[历史实验记录](../docs/reports/goggles_two_stage_benchmarks.md)和[生产发布记录](../docs/releases/production-2026-12-16.md)。
- `dist/favicon.svg`：与页首一致的护目镜标记；在 `server/src/http.ts` 的静态资源表中登记。

## 静态资源路径

`server/src/http.ts` 把 `web/dist` 下的文件映射为十个静态路径（未登记路径返回 404）：`/` → `index.html`、`/favicon.svg`、`/theme.js`、`/model-status.js`、`/wenkai-ui.woff2`、`/video-logic.js`、`/app.js`、`/style.css`、`/training.js`、`/training-summary.json`。`/model-status.js` 由 `src/model-status.ts` 构建生成，`index.html` 在 `video-logic.js` 之后、`app.js` 之前以普通 `<script defer>` 引入。响应统一带 `Cache-Control: no-store`、`X-Content-Type-Options: nosniff`、`X-Frame-Options: DENY` 与 CSP；视频分析入口需 `media-src 'self' blob:`。

## 图标与状态

- 页首使用原创 SVG 极光背景，上传区显示护目镜和取景框。空白上传区整体可点击，键盘可聚焦选图按钮。识别时显示旋转弧线，佩戴、未佩戴、无法判断和故障分别用对勾、斜杠、信息图标和警告三角区分。
- 薄荷绿表示佩戴，琥珀色表示未佩戴，中性灰表示无法判断，粉色表示故障。每种状态都保留文字说明，装饰图标统一使用 `aria-hidden`。视频时间线相同配色，点击跳转的控件在 `aria-label` 中说明状态、时间段与原因。
- 仅在响应包含分类分数时显示两类分数与圆环。分类分数未经概率校准，不能当作正确率。
- 全部图标与图形为内联 SVG 或 CSS，适配 `style-src 'self'`，离线可用；视频本地预览使用 `blob:` ObjectURL，需要服务端 CSP 的 `media-src 'self' blob:`。

页面由 Node 服务提供：启动命令与部署方式见[网页服务部署](../deploy/README.md)；固定单模型演示、排队/繁忙/超时/取消提示与 100 人情景见 [Round 7 演示操作指南](../docs/round7-demo-guide.md)。项目不再提供 Windows 桌面启动器或应用启动 CMD。不在该目录保存真实头像或模型。
