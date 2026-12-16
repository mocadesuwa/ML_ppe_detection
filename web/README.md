# 本机识别前端

`src/` 保存 TypeScript 源码，`dist/` 保存由 Node 服务提供的页面与编译后的普通脚本。脚本仍是两个独立的 IIFE，由 `index.html` 以 `<script defer>` 加载，不引入打包器、模块加载或外部 CDN；浏览器运行时不依赖 Node。

## 编译脚本

需要 Node.js 与 npm（本机以 Node v24.16.0、npm 11.13.0 验证）。项目本地开发依赖只有精确版本的 TypeScript，装在 `web/node_modules`（不入 Git），不使用全局安装。

```bash
cd web
npm ci          # 按 package-lock.json 安装
npm run build   # 生成 dist/app.js 与 dist/training.js
npm run check   # 只做类型检查
npm run watch   # 修改源码时持续编译
```

`dist/app.js`、`dist/training.js` 是构建产物，随源码一起提交；修改前端逻辑时编辑 `src/app.ts` 或 `src/training.ts`，再运行 `npm run build`，不要直接改产物。构建只依赖 `src/`、`tsconfig.json`、`package.json` 与锁文件，`node_modules` 缺席时用 `npm ci` 重建即可。

## 页面组成

- `dist/index.html`：初始显示居中的上传区，选图后显示预览和识别按钮。启动识别后展开结果，桌面并排显示照片与结果，窄屏改为上下排列。下方模型资料常驻展示人脸定位、佩戴判断和普通眼镜复核流程，训练曲线、模型评估和数据与规则可分别展开。
- `dist/style.css`：页首参考 [Codex 产品页](https://openai.com/codex/) 的简短标题和操作入口，识别区延续 Penpot Hub / ApeWTF《Dashboard UI Starter Kit》的深色画板、细描边和薄荷绿重点。窄屏改用单列，并保留键盘焦点及减少动态效果支持。
- `src/app.ts` → `dist/app.js`：拖放和选图预览、异步推理、重连、错误处理与 JSON 下载。页面直接调用双阶段 YOLO。回环地址显示本机文案，经代理访问时提示图片在服务器内存中处理。
- `src/training.ts` → `dist/training.js`：根据 `dist/training-summary.json` 展示分类器的首轮、最佳轮和末轮验证指标，以及历史三组和 course300 新训练实验的 50 轮曲线。模型评估面板展示三人组 300 张数据集在 45 张测试整图上的基线、改进版与新训练模型逐张实测：整图判对、定位、Macro F1、佩戴召回、误报、拒判指标表，以及三版混淆矩阵和两类 F1。数据与规则面板展示三种判定和 300 张数据集的训练 210 / 验证 45 / 测试 45 划分、来源分组说明。新训练实验使用训练集和验证集，测试集仅用于最终评估；线上推理仍使用当前发布权重。详见[三人组数据与实测说明](../dataset/processed/course300_20261216/README.md)、[历史实验记录](../docs/reports/goggles_two_stage_benchmarks.md)和[生产发布记录](../docs/releases/production-2026-12-09.md)。
- `dist/favicon.svg`：与页首一致的护目镜标记；在 `server/src/http.ts` 的静态资源表中登记。

## 图标与状态

- 页首使用原创 SVG 极光背景，上传区显示护目镜和取景框。空白上传区整体可点击，键盘可聚焦选图按钮。识别时显示旋转弧线，佩戴、未佩戴、无法判断和故障分别用对勾、斜杠、信息图标和警告三角区分。
- 薄荷绿表示佩戴，琥珀色表示未佩戴，中性灰表示无法判断，粉色表示故障。每种状态都保留文字说明，装饰图标统一使用 `aria-hidden`。
- 仅在响应包含分类分数时显示两类分数与圆环。分类分数未经概率校准，不能当作正确率。
- 全部图标与图形为内联 SVG 或 CSS，适配 `style-src 'self'`，离线可用。

页面由 Node 服务提供：启动命令与部署方式见[网页服务部署](../deploy/README.md)。项目不再提供 Windows 桌面启动器或应用启动 CMD。不在该目录保存真实头像或模型。
