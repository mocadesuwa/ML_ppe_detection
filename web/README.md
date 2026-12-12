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

- `dist/index.html`：桌面首屏并列显示上传画布和结果。文件预览下方显示识别说明和启动按钮，结果区并排显示两类分数。下方模型资料常驻展示人脸定位、佩戴判断和普通眼镜复核流程，历史训练曲线、实验对照和数据规则可分别展开。
- `dist/style.css`：在 Penpot Hub / ApeWTF 的《Dashboard UI Starter Kit》近黑画板、细描边与薄荷重点上，改用分层表面、克制的圆角和系统字号层级，版面按“上传和结果优先，资料折叠”分组；版式与字号参考 Apple HIG 的 Layout / Typography 原则，不复制其界面、商标或素材。点阵区区分可拖入文件的画布，琥珀色显示未佩戴或证据不足，粉色显示错误，模糊只用于顶栏。窄屏改用单列，并保留键盘焦点及减少动态效果支持。图标由页内 SVG 提供。
- `src/app.ts` → `dist/app.js`：拖放/选择预览、结果缩略图、异步推理、重连、错误处理与 JSON 下载。页面直接调用双阶段 YOLO。回环地址显示本机文案，经代理访问时提示图片在服务器内存中处理。
- `src/training.ts` → `dist/training.js`：渲染训练曲线、整图定位与判定对照、裁剪数据和历史盲测。数据来自单独维护的 `dist/training-summary.json`，不是 TypeScript 编译生成。整图对照为历史实验：正式推理包含旋转补检与普通眼镜反向排除，独立眼周补检仍未接入。[实验记录](../docs/reports/goggles_two_stage_benchmarks.md)
- `dist/favicon.svg`：与页首一致的护目镜标记；在 `server/src/http.ts` 的静态资源表中登记。

## 图标与状态

- 上传区使用内联 SVG 绘制护目镜和取景框。结果区等待时显示护目镜轮廓，已选图时显示缩略图，识别时显示旋转弧线。佩戴、未佩戴和故障分别用对勾、斜杠和警告三角区分。
- 薄荷表示通过/佩戴，琥珀表示未佩戴，粉色表示故障；每种状态都保留文字标签，图标统一 `aria-hidden`。
- 两类分数在空状态和已选图状态以“—”与空圆环占位。有分类分数时，圆环按各自的分数填充。分类分数未经概率校准，不能当作正确率。
- 全部图标与图形为内联 SVG 或 CSS，适配 `style-src 'self'`，离线可用。

页面由 Node 服务提供：启动命令与部署方式见[网页服务部署](../deploy/README.md)。项目不再提供 Windows 桌面启动器或应用启动 CMD。不在该目录保存真实头像或模型。
