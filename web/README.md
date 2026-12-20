# 本机识别前端

`src/` 保存 TypeScript 源码，`dist/` 保存由 Node 服务提供的页面与编译后的普通脚本。脚本是独立 IIFE（`theme.js`、`model-status.js`、`app.js`、`training.js` 保留为静态归档），`index.html` 只加载 `/theme.js`、`/model-status.js` 与 `/app.js`，不引入打包器、模块加载或外部 CDN；浏览器运行时不依赖 Node。

## 编译与测试脚本

需要 Node.js 与 npm（本机以 Node v24.16.0、npm 11.13.0 验证）。项目本地开发依赖只有精确版本的 TypeScript，装在 `web/node_modules`（不入 Git），不使用全局安装。

```bash
cd web
npm ci          # 按 package-lock.json 安装
npm run build   # 生成 dist/*.js（含 app.js、model-status.js 等）
npm run check   # 只做类型检查
npm test        # 先构建，再运行 node:test 测试（model-status、app-behavior）
npm run watch   # 修改源码时持续编译
```

`dist/*.js` 是构建产物，随源码一起提交；修改前端逻辑时编辑 `src/` 下的 TypeScript，再运行 `npm run build`，不要直接改产物。构建只依赖 `src/`、`tsconfig.json`、`package.json` 与锁文件，`node_modules` 缺席时用 `npm ci` 重建即可。

## 页面组成（正式纯图片中文界面）

- `dist/index.html`：精简的正式中文页面。页首只保留标题与一句拍照要求；工作区是统一的双栏面板（桌面等宽并排、内部分隔线，窄屏 ≤900px 自动堆叠，减少“盒中盒”），左栏上传照片、右栏显示识别结果，左右空态高度平衡。顶栏保留明暗主题切换（`theme.js`）与连接状态；隐私提示缩为上传区顶部一句（`#processing-note` 仍区分本机/服务器处理）。右侧空态只显示一句“提交照片后，这里会显示识别结果。”，状态标签、步骤区与定位框/下载工具在真实结果返回前保持隐藏。首屏四项动态运行信息（模型版本、数据集版本 `/api/models` 的 `training_dataset`、运行设备、状态，来自 `id` 为 `yolo_two_stage` 的模型项，并在连接与识别完成后静默刷新）移入下方“模型与判定说明”。模型区采用易扫读的三列摘要：护目镜二分类数据集 Course1000 共 1000 张（训练 700 / 验证 150 / 测试 150；佩戴 450 / 未佩戴 550）；现役演示为 E06 seed123 + R13 规则，端到端准确率 94.00%（141/150）为清洗版 V2 验证集口径（非独立测试集，现役模型未在 V2 上重训）；第一阶段人脸定位 43/45 单独列为 45 张人工审核框验证（不写成 1000 或 150 张人脸框统计）。其后为真实两阶段流程（`YOLOv8n-face` 人脸定位 → `YOLO11n-cls` 佩戴分类，再普通眼镜/太阳镜反向排除）与三态判定口径；技术说明与历史版本默认折叠（不再加载 `training.js`，仅保留静态归档文件；归档说明不代表当前模型配置或现行指标）。页面只保留静态单人图片入口，不包含多图或非图片入口。
- 统一图片来源：选择图片按钮、拖拽区、剪贴板 `Ctrl+V`（document `paste` 事件）、手机相册选择器与独立静态拍照入口（`#camera-input`，`accept="image/*" capture="environment"`，按钮文案“手机拍照/拍照”）。所有入口都进入同一个 `acceptFiles` / `selectFile` 状态机与校验；仅接受 JPG / PNG / BMP / WebP 单张静态图片，大小上限读取 `/api/models` 的 `max_upload_bytes`（默认 8 MiB），客户端用图片解码验证可预览性。多文件（选择器、拖拽、粘贴多张）明确拒绝并提示“仅支持单张图片”；0 字节、非图片、超限、损坏文件给出中文可恢复错误，已有照片时保留原图并提示重新选择。
- 显式提交与可恢复错误：选图后不自动上传，点击“开始识别”才提交 `POST /api/predict`（保持现有原始图片 body、`Content-Type`、`X-Model-Id: yolo_two_stage` 与 `X-Queue-Id` 协议）。提交中禁用重复提交与更换/拍照按钮，可通过“取消识别”或清空/新选图触发 `AbortController` 取消；队列每 750 ms 用同一 `X-Queue-Id` 请求 `GET /api/queue` 显示前方任务数。HTTP 503（队列满/字节满/排队超时）、429、联网中断、超时、非法 JSON、非 2xx 错误文本与格式非法响应都会清空旧结果、给出中文可操作提示并支持“重新识别”，无需重新选图。请求序号与选择序号防护旧请求迟到响应/取消错误不会覆盖新图片状态；替换/清空/`pagehide` 会释放预览、眼部裁片与下载 ObjectURL 并严格重置结果、叠加框、步骤与按钮状态。
- 三态结果与真实元数据：输出“佩戴护目镜”“未佩戴护目镜”“无法判断”，同时使用文字、语义 class（`is-wearing`/`is-not-wearing`/`is-uncertain` 等）、`data-outcome`/`data-state`/`aria-live` 与明暗主题色板区分，不只依赖颜色。结果卡展示真实 `elapsed_ms`（ms）、`device`、`image_size` 与 `/api/models` 的模型版本/状态；仅当响应包含 `probabilities` 时按真实值四舍五入显示“佩戴概率 92%（未佩戴 8%）”与进度条，无概率时显示“本次未返回概率”与“—”，绝不编造 0%/100%；仅当响应返回 `thresholds` 时展示真实“佩戴判定阈值 … / 未佩戴 … / 反向强佩戴保护 …”，否则不显示具体阈值数字。按 `reason` 提供可操作中文提示（覆盖 `yolo_classified`、`yolo_low_confidence`、`ordinary_eyewear_veto`、`multiple_faces`、`no_reliable_face`、`face_too_small`、`low_quality`、`eye_occluded`、`non_real_person` 与未知兜底），并保留原始原因代码。
- 真实框与眼周区域：仅用该次响应返回的 `face_box` 与 `eye_region_box`（原图方向像素坐标）在预览图上绘制 SVG 叠加层，按图片实际显示比例与 `contain` 留白/letterbox 精确映射并裁剪到图像边界，支持竖图、横图与窗口缩放；“人脸定位框”“眼周区域”两个开关独立控制，图例颜色与页面一致。响应为 `null` 时对应开关禁用并说明“本次结果未返回人脸框或眼周区域。”，绝不绘制默认框或假框。定位框工具区仅在真实结果返回后显示。
- 带框结果图下载：按钮“下载带框结果图”仅在结果存在、至少返回一个真实框且至少开启一个开关时可用；无真实框或两个开关都关闭时禁用并说明原因。用户点击时才用 canvas 按原图原生分辨率/方向绘制原图与当前开启的真实框（颜色与页面一致、线宽随分辨率合理缩放），经 `canvas.toBlob("image/png")` 生成 PNG，文件名固定为安全通用名 `goggles-result-<timestamp>.png`（不含原始文件名或本地路径），下载后撤销 ObjectURL，不自动保存或自动上传。
- 可折叠演示步骤：结果卡下方 `<details id="steps">` 在无结果时整体隐藏且禁用，有当前结果时才显示并默认折叠（无 `open` 属性）；展开后为 5 步：①原始图片（复用当前预览缩略图）②人脸定位（真实 `face_box` 坐标或“未定位到唯一人脸”及原因）③实际眼部裁片（将真实 `eye_patch.base64` 经 `atob`→`Uint8Array`→`Blob(image/png)`→`URL.createObjectURL` 显示 224×224；CSP 不支持 `data:` 图片；`null` 时显示“本次未生成/未提供眼部裁片”）④佩戴分类（真实概率、原因代码与中文提示、真实阈值或“本次未返回阈值信息”）⑤最终结果（真实 `label`、`reason`、耗时、设备、尺寸与模型版本/状态）。新选图/清空/卸载会重置折叠状态并撤销裁片 ObjectURL。
- `dist/style.css`：字体设置完全沿用既有 WenKai UI `@font-face`、`--font-sans` / `--font-mono` 与原有字号/字重/字距/行高（本轮未改动任何字体声明），仅通过删减文案、留白、对齐、容器与换行优化排版；沿用莓果粉/暖纸白配色，保留明暗主题变量、三态结果色板、叠加框图例色（人脸定位框 `--overlay-face`、眼周区域 `--overlay-eye`）、键盘 `:focus-visible`、`prefers-reduced-motion` 以及 900px / 760px / 560px / 360px 响应式布局，结果态文字自然换行、窄屏不溢出。
- `src/model-status.ts` → `dist/model-status.js`：首屏与结果中的模型信息纯展示映射，不直接操作 DOM；安全 token 原样展示、`unregistered` → 未登记，路径样式或异常值回退为“未知/未提供”，由 `model-status.test.js` 覆盖。
- `src/theme.ts` → `dist/theme.js`：明暗主题切换与 `prefers-color-scheme` 跟随，持久化仅保存主题偏好在 `localStorage`（`goggles-theme`）；应用不保存用户图片、不上传本地路径。
- `src/training.ts` → `dist/training.js` 与 `dist/training-summary.json`：历史归档静态文件保留（服务白名单仍可访问），当前页面不再加载或展示旧图表。
- `dist/favicon.svg`、`dist/wenkai-ui.woff2`：既有本地图标与字体，未改动。

## 静态资源路径与 CSP

`server/src/http.ts` 把 `web/dist` 下的既有前端文件映射为静态路径（未登记路径返回 404）：`/` → `index.html`、`/favicon.svg`、`/theme.js`、`/model-status.js`、`/wenkai-ui.woff2`、`/app.js`、`/style.css`、`/training.js`、`/training-summary.json`。本轮未新增静态文件或路由。CSP 为 `img-src 'self' blob:`、`style-src 'self'`、`script-src 'self'`，因此页面没有内联脚本、内联样式、`style=""` 属性、`data:` 图片或外部资源；预览图与眼部裁片均使用 `blob:` ObjectURL，并在替换、清空和页面卸载时撤销。

## 测试与验证说明

- `web/test/app-behavior.test.js` 使用 Node 内置 `node:test` 与增强的 fake DOM（零新依赖），覆盖：静态页面/CSP/无遗留入口与唯一 id 审计；模型 metadata 与主题钩子；相册/拍照/拖拽/粘贴统一校验；多文件/非图/超限/解码失败拒绝与恢复；显式提交、双击防护、取消、替换/清空重置与 ObjectURL 撤销；迟到旧响应/旧错误不串新图；三态文案/class/aria/色板；有/无概率不编造与真实阈值；全部 reason 提示与未知兜底；真实框开关、null 禁用、图例与竖图/横图/contain letterbox 坐标映射；带框下载启用条件、canvas 原生分辨率绘制/颜色/安全文件名/URL 撤销；`<details>` 默认折叠、5 步真实数据、真实 `eye_patch` blob（非 `data:`）与 null 不造假；503/429/超时/网络/非法 JSON/非 2xx/畸形响应恢复重试与旧结果清空；队列轮询与取消；模型状态保留与路由审计。
- `web/test/model-status.test.js` 保留模型状态纯函数映射测试。
- 最近一轮前台执行 `cd web; npm run check; npm run build; npm test`（26/26）及 Python `tests/run_regression.py`（298/298），日志与结果记录在 `.cache/dataset_work/frontend_polish_20261220/`；真实 Chrome 可见窗口端到端（1440×1000 明暗空态与真实图片结果、390×844 / 320×568 窄屏、键盘可达、步骤展开与真实导出）由负责人执行并留截图证据（另含 R15-Q 全量可见 Chrome 回归脚本适配新文案/空态显隐后的 159/159 复跑）；真实手机未测，需注明。
- 页面由 Node 服务提供：启动命令与部署方式见[网页服务部署](../deploy/README.md)；固定单模型演示、排队/繁忙/超时/取消提示见 [Round 7 演示操作指南](../docs/round7-demo-guide.md)。项目不在该目录保存真实头像或模型。
