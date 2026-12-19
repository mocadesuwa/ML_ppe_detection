# 本机识别前端

`src/` 保存 TypeScript 源码，`dist/` 保存由 Node 服务提供的页面与编译后的普通脚本。脚本是独立 IIFE（`theme.js`、`model-status.js`、`app.js`、`training.js`），由 `index.html` 以普通 `<script>` / `<script defer>` 加载，不引入打包器、模块加载或外部 CDN；浏览器运行时不依赖 Node。

## 编译与测试脚本

需要 Node.js 与 npm（本机以 Node v24.16.0、npm 11.13.0 验证）。项目本地开发依赖只有精确版本的 TypeScript，装在 `web/node_modules`（不入 Git），不使用全局安装。

```bash
cd web
npm ci          # 按 package-lock.json 安装
npm run build   # 生成 dist/*.js（含 model-status.js）
npm run check   # 只做类型检查
npm test        # 先构建，再运行 node:test 测试（model-status、app-behavior）
npm run watch   # 修改源码时持续编译
```

`dist/*.js` 是构建产物，随源码一起提交；修改前端逻辑时编辑 `src/` 下的 TypeScript，再运行 `npm run build`，不要直接改产物。构建只依赖 `src/`、`tsconfig.json`、`package.json` 与锁文件，`node_modules` 缺席时用 `npm ci` 重建即可。

## 页面组成

- `dist/index.html`：单一照片识别窗口 `#workspace`，默认只显示一个空上传区 `#dropzone`，文件输入和拖放区接受 JPG / PNG / BMP / WebP 静态照片；选图后显示本地预览、文件信息和识别按钮。首屏展示 4 项运行信息：模型版本、训练集、运行设备、状态（数据来自 `/api/models` 中 `id` 为 `yolo_two_stage` 的模型项，并在连接和图片识别完成后静默刷新，具体见 `model-status.ts` 与 `app.ts`）。页面只展示单一固定演示模型，不提供模型切换入口。启动识别后在共享结果卡 `#result-card` 中显示结论、分类分数与下载入口，桌面并排显示照片与结果，窄屏改为上下排列。下方模型资料常驻展示人脸定位、佩戴判断和普通眼镜复核流程，训练曲线、模型评估和数据与规则可分别展开。
- `dist/style.css`：页首参考 [Codex 产品页](https://openai.com/codex/) 的简短标题和操作入口，识别区延续 Penpot Hub / ApeWTF《Dashboard UI Starter Kit》的深色画板、细描边和薄荷绿重点。窄屏改用单列，并保留键盘焦点及减少动态效果支持。
- `src/app.ts` → `dist/app.js`：单窗口的照片选择/拖放预览、异步推理、重连、队列、错误处理与 JSON 下载：
  - 启动时读取 `GET /api/models`，从 `models` 中 `id` 为 `yolo_two_stage` 的项渲染首屏 4 项运行信息（模型版本、训练集、运行设备、状态；字段缺失或格式不符时用安全占位文案，不崩溃、不展示本机路径），并在连接和图片识别完成后静默刷新 `/api/models`。
  - 只使用一个文件输入与拖放区：选中的文件必须是 JPG / PNG / BMP / WebP 静态照片且不超过上传上限；非图片文件（含其他媒体格式）在选择和拖入时都会被拒绝并显示可恢复错误，不会上传或发起推理。已有照片时选择非法替换文件会保留原图预览并提示重新选择；每次拖入多张文件也会被拒绝。
  - 选图后用本地 ObjectURL 异步解码并显示预览、文件名、尺寸与大小；点击“更换”重新选择，点击“清空”释放预览、结果与下载链接并回到空上传区。仅点击“开始识别”或“重新识别”才提交 `POST /api/predict`。
  - 图片识别排队时每 750 ms 用随机的 `X-Queue-Id` 请求 `GET /api/queue`，显示前方任务数与“前方 N 个任务 · 取消排队”（仅排队中可取消，取消后保留原图）。503 原样展示服务端中文错误：队列满、图片字节过多时标题为“识别服务繁忙”，排队超时（错误含“超时/已超过”）时标题为“排队超时”，并统一追加“当前图片已保留，可稍后点击‘重新识别’。”；429 显示“请求过于频繁”；断连或上传超时提示检查网络并重新连接。请求中的 `X-Model-Id` 固定为 `yolo_two_stage`。
  - 成功后严格按后端结果渲染佩戴、未佩戴或无法判断结论与原因、各状态分数、图片尺寸、耗时与设备，并支持下载与后端结果完全一致的 JSON；返回格式无效或模型报错时显示可恢复错误，不显示旧结论或下载链接。后端只返回单类结果或拒判、未返回两类分数时隐藏分数区域，不补造百分比。
  - 更换/清空照片、重新开始识别以及 `pagehide` 时撤销预览/结果 ObjectURL、清空下载链接、清除错误与旧结果并取消在途请求/队列轮询；`pagehide` 同时移除预览与下载 DOM 引用并重置为空上传窗口，便于浏览器前进后退恢复时保持干净状态。
- `src/model-status.ts` → `dist/model-status.js`：首屏运行信息的纯展示逻辑，不直接操作 DOM，不依赖 Node；把 `/api/models` 中 `id` 为 `yolo_two_stage` 的模型项字段映射为中文标签：当前演示版本 `course1000-e06-seed123-demo`（安全 token 原样展示，非硬编码版本白名单）、未登记权重 `unregistered` → 未登记（自定义权重）；`training_dataset` 演示集 `course1000_v1_20261219`、未登记 → 未登记/未提供；`device` 的 `cpu` → CPU、`cuda:N` → GPU N（CUDA）；`status` 的 `standby` → 待加载、`loaded` → 已加载、`error` → 加载失败。缺失或不符合安全 token 正则（`[A-Za-z0-9._-]{1,64}`，包括任何路径样式字符串）的值回退为“未知”（版本、状态）或“未提供”（训练集、设备），不展示本机路径；通过全局 `GogglesModelStatus` 供 `app.js` 使用，由 `web/test/model-status.test.js` 在 Node 中测试，并登记为静态路径 `/model-status.js`。
- `src/training.ts` → `dist/training.js`：根据 `dist/training-summary.json` 展示分类器的首轮、最佳轮和末轮验证指标，以及历史三组和 course300 新训练实验的 50 轮曲线。模型评估面板展示三人组 300 张数据集在 45 张测试整图上的基线、改进版与新训练模型逐张实测：整图判对、定位、Macro F1、佩戴召回、误报、拒判指标表，以及三版混淆矩阵和两类 F1。数据与规则面板展示三种判定和 300 张数据集的训练 210 / 验证 45 / 测试 45 划分、来源分组说明。新训练实验使用训练集和验证集，测试集仅用于最终评估；线上推理仍使用当前发布权重。详见[数据集说明](../dataset/README.md)、[course300 复现与实测](../docs/reports/course300-reproduction.md)、[历史实验记录](../docs/reports/goggles_two_stage_benchmarks.md)和[生产发布记录](../docs/releases/production-2026-12-16.md)。
- `dist/favicon.svg`：与页首一致的护目镜标记；在 `server/src/http.ts` 的静态资源表中登记。

## 静态资源路径

`server/src/http.ts` 把 `web/dist` 下的前端文件映射为静态路径（未登记路径返回 404）：`/` → `index.html`、`/favicon.svg`、`/theme.js`、`/model-status.js`、`/wenkai-ui.woff2`、`/app.js`、`/style.css`、`/training.js`、`/training-summary.json`。`/model-status.js` 由 `src/model-status.ts` 构建生成，`index.html` 在 `app.js` 之前以普通 `<script defer>` 引入。响应统一带 `Cache-Control: no-store`、`X-Content-Type-Options: nosniff`、`X-Frame-Options: DENY` 与 CSP；前端不请求外部域名或 CDN。

## 图标与状态

- 页首使用原创 SVG 极光背景，上传区显示护目镜和取景框。空白上传区整体可点击，键盘可聚焦选图按钮。识别时显示旋转弧线，佩戴、未佩戴、无法判断和故障分别用对勾、斜杠、信息图标和警告三角区分。
- 薄荷绿表示佩戴，琥珀色表示未佩戴，中性灰表示无法判断，粉色表示故障。每种状态都保留文字说明，装饰图标统一使用 `aria-hidden`。
- 仅在响应包含分类分数时显示两类分数与圆环。分类分数未经概率校准，不能当作正确率。
- 全部图标与图形为内联 SVG 或 CSS，适配 `style-src 'self'`，离线可用；照片本地预览使用 `blob:` ObjectURL，需要服务端 CSP 的 `img-src 'self' blob:`。

页面由 Node 服务提供：启动命令与部署方式见[网页服务部署](../deploy/README.md)；固定单模型演示、排队/繁忙/超时/取消提示与 100 人情景见 [Round 7 演示操作指南](../docs/round7-demo-guide.md)。项目不再提供 Windows 桌面启动器或应用启动 CMD。不在该目录保存真实头像或模型。
