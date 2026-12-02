# 正例来源核查与停止决定

北京时间 2026-12-02 18:38。按[优化方案](../goggles_positive_coverage_plan.md)完成首批 100 张的核查。即使将全部 5 个佩戴候选用于训练，也达不到至少 20 张的门槛。本轮到此结束。训练新增 0 张，保留评价新增 0 张。

## 来源与实际取样

先查实验室来源。SLS 论文的数据可用性一节未提供下载入口；Roboflow Laboratory 的浏览请求返回 HTTP 403。本轮未从这两个入口取得原图。[SLS 论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC9699226/)；[Laboratory 数据页](https://universe.roboflow.com/laboratory-cgd3p/ppe-grpbh)。

实际样本取自 SH17 作者发布的 Kaggle 版本 1，沿用项目已有镜像标注定位候选，图像和 VOC 框取自作者版本。作者标示 CC BY-NC-SA 4.0 并引用 Pexels 使用条款。[作者仓库](https://github.com/ahmadmughees/SH17dataset)；[数据发布页](https://www.kaggle.com/datasets/mugheesahmad/sh17-dataset-for-ppe-detection)。

候选须有眼镜标注中心落在头框内。排除以往两批 SH17 来源记录涉及的照片编号桶（编号整除 10000），每图取一个头框。首先取镜像头框短边至少 32 像素的 93 张，再从短边至少 18 像素的其余候选中优先选工装相关标注、头框面积较大的 7 张。编号桶只用于排除已知来源线索，不能证明不同拍摄系列或人物独立。

## 逐图判定与核验

9 页原图与头部裁剪对照拼图全部查看，另放大检查 12 个头像。按可见的防护结构及眼部覆盖判定。5 张明确佩戴，57 张为普通眼镜，4 张为太阳镜，34 张因遮挡、视角、模糊或镜型无法确认而排除。逐图编号、坐标、判定及原图和 VOC 文件摘要见[核查清单](../data_sources/sh17_positive_coverage_20261202.json)。该比例仅适用于本轮有意筛选的候选。复核由当前 Agent 完成，未经独立第二人复标。

采集器验证全部 100 张可解码且原尺寸符合 VOC。核验脚本重新计算 100 对文件 SHA-256，与采集记录一致。与冻结头像清单引用的原图相比，原图字节摘要匹配 0 个。对这批候选头像逐一比对历史 301 张头像及本批在前的头像，像素摘要相同或 dHash 距离 ≤3 或 pHash 距离 ≤6 的候选对为 0。相似拍摄系列仍可通过这些阈值，例如多张办公室连续场景。没有为这些候选分配训练或测试用途。

本地核验命令为 .venv/Scripts/python.exe -X utf8 .cache/check_coverage_20261202.py。首次因系统默认 GBK 读取 UTF-8 失败，显式启用 UTF-8 后退出码 0，输出写入 build.log。原件及完整采集记录保存在本机 dataset/goggles/positive_coverage_20261202/。本轮仅提交元数据、方案状态、日志索引和交接。未更改产品代码，未运行代码回归、模型训练或已封存的 29/24 张评价。默认模型仍为 v2_control，本轮没有新性能指标。关联提交通过本日志 Git 历史查询。
