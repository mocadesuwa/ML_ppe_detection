# 数据来源与划分

| 批次 | 核查与用途 |
| --- | --- |
| 首轮 | [PPEs 原图 100 张](ppes_v7_review_100_20261022.json)及 [SH17 原图 80 张](sh17_original_80_20261022.json)，226 个候选中保留 191 张头像。[人工复核](goggles_v2_review.json) · [首轮划分](goggles_v2_split_assignments.json) |
| 扩充 | [SH17 新增原图 140 张](sh17_expansion_140_20261022.json)，[复核](goggles_v3_expansion_review.json)后保留 110 张。累计 301 张头像，排除已封存的 29 张旧测试图后形成 v3。 |
| 后续筛查 | [Construction-PPE 的 100 张候选](construction_ppe_state_review_20261023.json)中仅两张能确认佩戴；[另一批 SH17 的 100 张候选](sh17_positive_coverage_20261202.json)中有五张能确认佩戴，低于计划要求的 20 张。两批均未用于训练或测试。 |

正确覆盖眼部的防护镜标为佩戴，普通眼镜、太阳镜或额头佩戴均标为未佩戴，无法判定则排除。按显式头部框裁剪并逐图核查；同源连续画面整组分配。v3 的训练、验证、新测试分别为 201、47、24 张。[头部框](goggles_v3_head_plan.json) · [质量记录](goggles_v3_quality_review.json) · [固定划分](goggles_v3_split_assignments.json)

来源清单记录原始文件和标注的哈希。真实图片保存在本地；需要准备头像时使用[裁剪与完整性核查工具](../head_crops.md)，本地目录见[数据目录说明](../../dataset/README.md)。
