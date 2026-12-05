# 本机识别前端

`dist/` 直接保存页面源码，无打包工具、Node 依赖或外部 CDN。由 `src.backend.serve_demo` 同时提供静态资源和本机推理接口。

- `dist/index.html`：紧凑页首说明任务边界，上传与结果双栏为主体；模型资料默认收起，通过三个小按钮打开。品牌、状态、资料与操作图标使用页内 SVG 符号表，不依赖字体图标。
- `dist/style.css`：参照 Penpot Hub / ApeWTF 的《Dashboard UI Starter Kit》重做。取近黑 `#141416` / `#0c0c0d` 画布、1px `#353945` 细描边与直角卡片、霓虹薄荷 `#31EFB8`、琥珀 `#F5B544` 与粉色 `#FB1076` 警示、10–11px 字距标签与 900 字重大数字；保留可见焦点、窄屏重排和减少动态效果支持。
- `dist/app.js`：拖放/选择预览、结果缩略图、异步推理、重连、错误处理与 JSON 下载；接口与 DOM 约定未变。
- `dist/training.js`、`dist/training-summary.json`：资料面板展开/收起、四组已保存实验的曲线切换、验证对照与历史测试说明；图表线条与模板同源。
- `dist/favicon.svg`：与页首一致的护目镜标记；`src/backend/serve_demo.py` 的静态白名单同步注册。

## 图标与状态

- 品牌、结果与规则共用护目镜轮廓：佩戴为护目镜加对勾，未佩戴为护目镜加斜杠，故障为警告三角；空状态是“图片 + 加号”，识别中是旋转弧线，已选图状态直接显示输入缩略图。
- 薄荷表示通过/佩戴，琥珀表示未佩戴，粉色表示故障；每种状态都保留文字标签，图标统一 `aria-hidden`。
- 两类分数在空状态和已选图状态以“—”与空进度条占位，识别后填入真实分数；分类分数未经概率校准，不能当作正确率。
- 全部图标与图形为内联 SVG 或 CSS，适配 `style-src 'self'`，离线可用。

使用项目根目录的 `护目镜识别.lnk` 打开图形启动器；入口由 `scripts/create_frontend_shortcut.ps1` 在本机生成，调用现有虚拟环境中的 pythonw 与 `scripts/launch_frontend.py`。原 `start_demo.cmd` 保留为备用入口，详见[使用说明](../docs/local_demo.md)。不在该目录保存真实头像或模型。
