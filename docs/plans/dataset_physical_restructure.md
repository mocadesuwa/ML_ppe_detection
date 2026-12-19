# DS-REF-01｜数据集物理目录重构与配套修复

> Round10 退役注记（2026-12-19 北京时间）：视频模块已按用户决定彻底下线并归档至 `.archive/video/round10/`；本文保留当时历史事实与数据，不再作为现行操作/入口。

2026-12-19 北京时间 · 用户已批准并交经理执行 · 本文覆盖旧计划中 raw/processed/interim 作为长期入口的约定。经理在此跟踪阶段状态，详细本机证据留在数据目录外。

## 目标及边界

打开 dataset 即可找到当前数据。六类业务目录以内，目录深度从 dataset 下第一层开始最多三层，文件本身不算一层。正式运行不需要历史解压、工作目录、缓存中的原始数据或旧路径映射。现有冻结集、原始证据、已发布权重和原有工作区修改必须保留。本单不改模型、标签、分区、判定阈值或上传限制，不要求重训。

## 现场检查与派工依据

| 优先级 | 观察到的情况 | 处理与验收 |
|---|---|---|
| P0 | 本次扫描 interim 下有 990 个后代目录，最深 12 层，前一次为 975 个。20 个 codebuddy 目录仍可见，round5 仍在其中工作。dataset/dataset 异常树也仍存在 | 先把新任务输出切到数据目录外，登记在写任务和负责人。写入完成后交接。清掉正式树内旧层级，不能把旧树整体塞进另一个业务目录 |
| P0 | 现有 goggles 中 head_detection_v5、head_detection_v5_new_holdout、unified_originals 是三个 NTFS Junction，目标在 processed 或 raw，名称与新入口冲突 | 先列链接、真实目标、依赖和文件标识。禁止跟随链接递归删除，禁止覆盖旧 goggles。先在同卷独立暂存根构建，核验后切换 |
| P0 | scripts/verify_r5_assets.py 第 40–41、1802 行仍含代理输出与证据目录约束，并有多处旧冻结路径。scripts/course1000_experiments.py 第 67 行与 scripts/course1000_report.py 第 28–29 行还引用 interim | 区分历史字面记录、活动读路径和写入限制。同步调整校验器白名单、默认值、帮助文本、报告生成器、裁片路径及测试。不得取消安全约束或重写历史证据。实际跑一次受控报告输出，确认不会重建旧树 |
| P0 | configs/goggles_yolo.yaml、configs/local.example.yaml、当前本机 configs/local.yaml 中仍能看到 course300 路径，不能据此断言 E07 实际用错集 | 核实命令行、实验配置、本机覆盖和默认配置的最终优先级。当前千张任务显式指向当前版本，历史复现单独选择。经理提供实际解析的版本、路径、样本数和分区。不得覆盖用户本机其他设置或提交本机配置 |
| P0 | 千张集的现有 YOLO 派生视图使用 images、labels、data.yaml，含 3 张 TIFF 转 PNG 的派生图。分类训练还依赖眼部裁片。上一轮 901 张迁移并非全部 1000 张，另有 300 张仍从 processed 解析 | 三类数据明确分开。将活动原图纳入统一库，原图字节不变。保存检测框、类别顺序、裁切几何、派生哈希和源图关联。不得把整图直接冒充眼部分类输入，不能把护目镜检测标签当成人脸框 |
| P1 | src/inference/image_io.py 仅允许静态 JPEG/PNG/BMP/WEBP，限制 8 MiB、1600 万像素。此前报告 11 张超 8 MiB，3 张在 test，64 张训练图超像素限制 | 对现有清单做一次离线格式、尺寸、体积统计，交叉计数避免重复。区分原图可读、训练可读、上传可接受。记录输入拒绝分母，不能删掉失败项、降低上传保护或用换格式后的结果冒充原基线 |
| P1 | challenge200 资产校验曾显示 201/201，真实视频报告中存在源文件数与评估片段数两种口径 | 按唯一标识列出样本、附加资产、回归替代图、视频源与片段的对应关系，解释差额。不得认定第 201 个文件一定是新增样本，保持原有开发与封存边界 |
| P1 | 根交接和 round5/manager/STATUS.md 仍有迁移前说明，docs/change_logs/2026-12-19-08-r5-01-data-consolidation.md 和索引出现字面问号 | 更新有效入口、任务状态及恢复点。原日志作为证据保留，依据现有报告补 UTF-8 勘误和可读索引，不猜测损坏正文。迁移后的交接文档不能只指向已移走的路径 |

## 目标结构

```text
dataset/
  README.md
  originals/
    images/
    sources.csv
    licenses.json
  goggles/
    train/{wearing,not_wearing}/
    val/{wearing,not_wearing}/
    test/{wearing,not_wearing}/
    manifest.csv
    groups.json
  faces/
    images/{train,val,test}/
    labels/{train,val,test}/
    data.yaml
  challenge/
    non_human/
    eyewear/
    low_quality/
    occlusion/
    manifest.csv
  videos/
    {train,val,test}/
    annotations.json
  metadata/
    versions.json
    statistics.json
    checksums.json
    exclusions.csv
```

花括号代表同级目录。没有用途的分区不建空壳，不为填目录擅自划分视频训练集。challenge 四个物理目录仅作导航，保留原始细类、分区及多标签。metadata 可保存必要的清单、坐标、派生转换记录与版本索引，不得变成新的过程文件堆。版本冻结保存不可变快照，新入口指向清晰可读的现役清单。README 用最短路径写清各类数据、如何加载、如何复现和如何恢复。

## 经理执行顺序

1. **切断新增旧路径。** 先安排工作组将所有新增采集、标注、转换、校验和临时文件分别写到项目根 .cache/dataset_work/ 下的 collection、labeling、conversion、validation、temporary，按需创建、按任务清退。正式证据和不可重新取得的候选不能仅存缓存。现有训练和视频任务在安全点交接，活动文件不强搬。保存迁移前树、大小、哈希、引用、链接关系及回滚表。
2. **并行准备。** 经理唯一调度。建议两人处理原图和来源，两人适配训练与评估，两人整理归档和冗余清单，一人负责切换，一人独立验收，含经理约九人。全项目含经理最多十五线程。各组独立暂存，代码可用独立工作树，只有切换负责人写正式数据。沿用既有验证证据，不再派复核的复核。
3. **暂存及适配。** 复用已核验原图，SHA 去重，保存一图多条署名与许可。硬链接仅用于不可变同内容文件，禁止通过链接原位编辑。保留完整 YOLO 标注与原图关系，必要训练视图可从稳定数据重建到缓存。新入口用项目相对路径；旧 path_map.v1.json、历史 manifest 和旧读取逻辑只供复现。迁移工具须能在全新缓存中预演并识别缺失、冲突、越界和重名。
4. **历史归档。** 项目根 .archive/datasets/ 下按需形成 course300、legacy_datasets、annotation_history、collection_history 少量压缩包及清单。冻结 course300 仍属于千张集的图片保持在线。复用已有可验证归档，不重复封包。先确认可用空间与归档容量，校验压缩包、文件清单和 SHA，独立目录试恢复冻结清单和代表样本。现役许可及署名不得仅存在归档中。
5. **切换与清理。** 切换前确认无人写入旧树，以同卷可回滚方式切换，失败即恢复旧入口。不得通过隐藏属性、目录链接、改名或把旧树套到 metadata 规避验收。只清理项目内经逐项确认无引用且可重建或已有完整保留副本的重复下载、缩略图、临时网页、空目录、废弃脚本和缓存。保留唯一原图、原始标注、许可、审核、复现与回滚证据。无法证明安全的项保留并列为未解决。Windows 全程同一 shell，校验绝对路径、链接与边界，禁止通配递归清空。
6. **验收后交付。** 按仓库检查点选择性提交推送代码、测试和文档，核对远端，不提交原图、权重、日志、清单明细、缓存和本机配置。由经理更新交接和阶段记录。不得夹带既有未提交清理改动。

## 一次性验收清单

- [x] 包含隐藏项扫描正式树，不跟随重解析点。根目录只含 README 和上述最多六个目录，最大目录深度三，无空目录、旧工作树、Agent 或轮次目录、嵌套 dataset 和指回旧树的链接。
- [x] 列出切换前后真实树、目录数、文件数、最大深度、逻辑字节和按文件标识去重后的占用。单列归档与缓存，不把硬链接或同卷移动算作已释放空间。
- [x] 1000 张原图实际读取及 SHA 一致，450/550、700/150/150、922 组和跨区零不变。原 course300 完整 300 条、210/45/45 不变；冻结文件字节不改。分类裁片、框、转换映射、真实来源、许可及署名可追溯。
- [x] 隔离环境仅提供新业务数据目录、应用与必要模型，空缓存启动，禁止借用旧目录、归档或兼容映射。实际加载各分区，跑非训练预检、报告输出、代表图片及真实视频读取，记录最终路径。不得为验收重新调参或消费封存集做模型选择。
- [x] 运行后再次扫描，旧目录零回生。补最小路径约束回归，代码变更按仓库运行完整回归，前台输出并保存 build.log。失败项修复后只重验受影响范围及规定检查。
- [x] 提交前后目录对比、归档/删除/保留清单、回滚验证、测试结果、Git 提交及推送状态。结构与功能均通过才可关闭，未完成项明确说明，不以路径映射成功代替物理整理。


## 经理执行状态（2026-12-19 13:00 北京时间起）

- 接单：用户已批准 DS-REF-01，本文件覆盖旧 raw/processed/interim 长期入口约定；经理已读取并开始执行全部阶段。本文件为未跟踪规划文件，由经理后续选择性提交该文件，不夹带其他旧未提交改动。
- 用户最新指令（立即生效）：收缩数据搜索人员，本轮仅用现有本地数据；停止一切外部检索、下载、扩充，不再追求 R5-04 原定 250 张或追加配额。已通知 A/B/D/E 与全部补样 helper 在安全写入点保存已有清单/证据后结束；已获取未过审样本原位暂存隔离，不删不迁，不阻塞开发，不改冻结集。使用 course1000 及现有合规本地数据训练/验证，严守封存分区；不具备条件的 E09/E11/E12 等记录限制，不继续找图。已同步 Round5 计划与 AGENT_HANDOFF，解除对新增数据数量依赖。
- 旧路径切断：已通知全部在途 R5 采集/转换/训练线程停止向 `dataset/interim/codebuddy*` 分配新输出、在安全写入点交接；新工作输出统一转项目根 `.cache/dataset_work/{collection,labeling,conversion,validation,temporary}/`。R5-04 已安全收尾 A(17)/B masks(23)/C 非真人(50)/A2(0)/A3(0)/A4(0)/B2(0)/B3 普通眼镜30/D 历史9/E 非真人4/E1 非真人艺术46/数据准备工具(代码保留) 等；仅余 D1 做安全写入点收尾，不再检索；R5-05/06 数据准备工具保留代码/测试，E07 训练 owner 只完成当前在跑批次安全交接后暂停不启动后续种子。未过审候选原位隔离保留，不删除迁移。
- DS-REF-01 分工（当前含经理 14/15 活跃，余 1 空位留待训练交接/必要整合）：
  - **唯一正式切换负责人** `db0e3293-1754-492f-87db-0bffa38faa62`（`.cache/dataset_work/temporary/ds_ref01/`）：迁移前快照、目标结构映射设计、staging/校验/同卷回滚切换脚本；本阶段只准备，不正式切换/删除，待经理确认旧写入全部停止和准备就绪后发令切换。
  - **原图/来源组**：原图组 A `ea3cc643-7123-468e-98ca-8431ee9b1fe1`（`.cache/dataset_work/conversion/originals_a/`：统一原图库 inventory/物理映射/派生关系）；来源组 B `d2332842-683e-4c38-acbb-e78942f600ec`（`.cache/dataset_work/conversion/originals_b/`：sources/licenses/署名/证据合并）。
  - **归档/冗余组**：归档组 A `3f5318cc-b300-4c9f-ae99-3f20be4365da`（`.cache/dataset_work/conversion/archive_a/`：`.archive/datasets/` 少量归档包草案/清单/独立试恢复）；冗余组 B `f55d6ea3-da19-4aa2-b093-d2c6b9cb5d59`（`.cache/dataset_work/conversion/archive_b/`：未过审样本隔离、冗余/可重建缓存清单与清理脚本草案，不执行删除）。
  - **训练/评估适配 A**：`4d19126d-138f-4933-b3db-6ab05b584b33`（`.cache/dataset_work/conversion/adapt_a/`）：先适配不冲突的 `scripts/verify_r5_assets.py`、`scripts/course1000_report.py`、`src/common.py` 新结构默认解析、配置优先级核查与测试；`scripts/course1000_experiments.py` 等训练 owner 安全交接/提交后再集成，避免覆盖在途训练改动。
  - **独立验收准备**：`8a10e1e5-c939-4d25-ad76-c704bc5b8147`（`.cache/dataset_work/validation/acceptance/`）：预写隔离空缓存验收工具与验收清单，正式切换后执行一次必要独立验收（不重复审查）。
  - **视图组 goggles/faces** `be41f161-dcbe-4b88-9d6c-434da599c008`（`.cache/dataset_work/conversion/goggles_faces/`）：goggles 三树/manifest/groups 与 faces YOLO data.yaml/images/labels 源映射、3 TIF 派生/裁片几何关系、不变量与暂存清单；不写正式数据。
  - **挑战/视频组** `54551c67-b69c-4489-8508-0647034d3f7b`（`.cache/dataset_work/conversion/challenge_videos/`）：challenge 四导航目录/manifest 保留 11 细类/dev-holdout/固定替代项证据；videos 分区与 annotations 映射，解释源/片段/文件口径差额；不写正式数据。
  - **适配组 B** `61211d47-47ef-4ebd-bcc3-0df560cb0d79`（`.cache/dataset_work/conversion/adapt_b/`）：只准备训练/实验/转换脚本输出改道与报告器补丁/测试草案（暂不修改在途训练 owner 文件；待其安全交接/经理提交后由经理或后续指令合入）；不运行训练/评估。
  - **元数据组** `c92381bd-bf44-41f0-8c84-4c63882be35b`（`.cache/dataset_work/conversion/metadata/`）：产出 versions/statistics/checksums/exclusions 暂存草案与一致性校验供 switcher 集成；不写正式 dataset。
  - 当前 14 工作线程 + 经理 = 15/15，已达上限；无待派新任务，旧采集仅 D1/E1 安全收尾，训练 owner 当前批次安全完成即暂停等待新结构/经理指示；空位释放后仅用于依赖就绪的必要整合/验收，不新增重复审查。
- 阶段边界：唯一正式切换负责人写 staging/正式切换；其他组只写 `.cache/dataset_work/...` 或批准暂存；当前正式 `dataset/` 只读不搬；旧 path_map/manifest 仅复现用，正式新入口最终不得依赖旧映射/归档/代理目录；切换前确认全员停止旧写，同卷可回滚，失败即恢复旧入口；清理仅限逐项确认无引用且可重建/已有完整保留副本项，不把同卷移动/硬链接计为物理释放；`docs/plans/dataset_physical_restructure.md` 由经理选择性提交该文件，不带入其他旧未提交修改。

## 最终执行状态（2026-12-19 14:55 北京时间｜DS-REF-01 已完成并通过独立验收）

- **正式切换**：`switch_id=ds_ref01_20261219_141847`，完成时间 `2026-12-19T14:19:01+08:00`，唯一切换负责人执行同卷可回滚切换成功，无自动回滚、无异常、未删除任何数据。正式 `dataset/` 根现仅 `README.md` 与六类目录 `originals/`、`goggles/`、`faces/`、`challenge/`、`videos/`、`metadata/`；无 `raw/processed/interim/dataset`、无 `path_map.v1.json`、无旧 Junction、无空目录/隐藏项/重解析点。
- **实际落地结构说明**：`originals/images/` 1,201 个规范文件（1,200 真原图 + 1 个 CC0 向日葵固定回归替代项，`is_original=false/substitute=true`）、`sources.csv`、`licenses.json`；`goggles/{train,val,test}/{wearing,not_wearing}/` 1,000 张全部硬链规范原图（含 3 张 TIF 保持 `.tif`），附 `manifest.csv` 与 `groups.json`；`faces/` 采用 `face_detect_v1` 真实人脸框语义，255 图/255 标签、`0:face`、train 210/val 45、**无 test 空壳**，`data.yaml` 为 66 B 相对路径版本（SHA-256 `6b8920f152fd835eb2cf553dadd94e7f0d51e2d61b29676d1a10096c736b2d8e`），严禁护目镜 wearing 标签进入 faces；`challenge/` 四导航目录（`non_human/eyewear/low_quality/occlusion`）201 项=200 挑战样本 + 1 固定替代（位于 `non_human/`、显示名含 `__SUBSTITUTE`、单列不计入 200），附 `manifest.csv`；`videos/` 含 `m5_realvideo/`（30 真实片段/77 源视频/418 保留文件+在线许可证据）与 `m5b_30clip/`（30 合成片段/37 保留文件），附 `annotations.json`（60 片段、455 文件），不建训练空壳分区；`metadata/` 保存 `versions.json`、`statistics.json`、`checksums.json`、`exclusions.csv`、`evidence/<group>/`（扁平组、深度≤3，445 文件）、不可变冻结快照、faces/派生/裁片关系与版本记录。固定向日葵与原图组方案以最终裁定为准，未按早期通用占位树建空壳。
- **切换前后实测**：
  - 切换前旧 `dataset/`：目录 1,104（含根）/文件 41,521/最大目录深度 13/逻辑 `10,503,664,237 B`/inode 去重 `9,494,217,245 B`，含 3 个旧 Junction 与旧 `path_map.v1.json`（SHA-256 `f5e0bf44...c6c4787`）。
  - 切换后新 `dataset/`：目录 57（含根、56 子目录）/文件 3,876/最大目录深度 3/逻辑 `3,121,097,159 B`/inode 去重 `2,390,613,861 B`；1,201 硬链接组/2,657 名称；按顶层分：`originals/` 1,203 文件 `611,589,186 B`、`goggles/` 1,002 文件 `538,091,494 B`、`faces/` 511 文件 `134,355,613 B`、`challenge/` 202 文件 `60,833,163 B`、`videos/` 456 文件 `1,745,653,581 B`、`metadata/` 501 文件 `30,568,401 B`、`README.md` 5,721 B。同卷移动/硬链接不视为释放物理空间，归档与缓存单列（`.archive` 逻辑与去重 `6,034,692,318 B`、35,851 文件；`.cache` 按 inode 去重随验收写入约 `13,305,052,000 B`、49,629 文件）。
  - 冻结与功能：course1000 `1000/450-550/700-150-150/922组/跨区0`、冻结 course300 `300/210-45-45/150-150/272组/45 holdout`、goggles 1,000/1,000 硬链原图、faces 255/255、challenge 201=200+1、videos 60 annotations 与 77 源视频、originals 1,201/1,201 SHA 与实际解码、metadata checksums 3,875 文件逐文件 SHA/bytes 与缺失 0/额外 0、exclusions 291 行与 backup45 不混入，均由独立验收实测通过。
- **历史归档落位**：`.archive/datasets/` 正式落位 4 个 zip 及各自 `.manifest.json`/`.files.jsonl`、`restore_archive.py` 与 `DS_REF01_FORMAL_ARCHIVE_LANDING.json`；源/目标 SHA/大小逐项一致、CRC 全 OK、每包样本试恢复 12 文件 rc=0；staging 源 zip 保留未删。清单：`course300.zip` `182,071,699 B` SHA `917a5e028ea597ea25505ef5ac9e0159155d7d7f75d5a36b22ea2c2044a08ebd`（1,377 文件）；`legacy_datasets.zip` `438,295,333 B` `7f1a285729762528ba0a542155ac0e655ef510455d3e535f6e99c8ff0a886844`（760 文件）；`annotation_history.zip` `182,213,761 B` `9470aa2d9f25a44ae85f863ab5f28a12a0b3c3debefd741568f65b19f3257194`（259 文件）；`collection_history.zip` `1,141,054,218 B` `fe3b71349044c2aec41d0136d877e0d96a536eec1340c184a32cae87f980d610`（9,725 文件）。
- **独立验收（最终 v1.11）**：`.venv\Scripts\python.exe -X utf8 .cache\dataset_work\validation\acceptance\verify_new_dataset.py --mode all` 退出码 **0**，**91 项 = 90 PASS / 0 FAIL / 0 PENDING / 0 WARN / 1 INFO**；唯一 INFO 为 `metadata.legacy_path_reference_scan`（versions 历史旧路径字面=0）。报告 `.cache/dataset_work/validation/acceptance/results/acceptance_report.json`（`all_20261219-143826.json`，325,773 B，SHA `9d21de2ed5f538cd67ec9ba128ecb1484e7a5ce833b084015d7e3f8ebcc78b6f`）与 `.md`（16,675 B，SHA `b1eaa3ea45229ca896765e7e6eddb00977d0474e37931f243a970eb1f611f016`）；修订前正式报告（90 项=82 PASS/6 FAIL/2 INFO，SHA `87af6807...`）与经理裁定/复验记录保留在 `results/`。原 6 项 FAIL 经经理裁定后全部闭合：videos 包内 `license_evidence/` 61 文件（目录 77 文件）作为在线证据例外并逐引用验证 271/271 在线；旧树检查改为精确组件匹配（保留合法快照目录 `metadata/versions/raw_unified_originals`）；checksums 接受正式 `files` 映射（3,875/3,875 匹配、self 排除、自身 SHA `8777590d...` / 840,200 B 外部记录）；回滚证据识别 `switch_manifest.json`+`rollback_switch.ps1`+`switch_log.json`。
- **隔离空缓存与零回生**：验收在仓库外系统临时目录沙箱（`<系统临时目录>/ds_ref01_accept_03ymatu1`，结束后已清理）仅提供新 dataset Junction、应用与必要模型、空缓存变量，运行 38.63 s：训练非训练预检 exit 0/5.17 s（数据/封存区指向新 dataset、裁片缓存位于沙箱、不创建 `results/eye_crops`）；受控报告输出成功；各分区实际加载；train 代表图 CPU 应用推理 exit 0/8.33 s 判 `not_wearing_goggles`（非选模）；真实视频片段打开并读帧；隔离前后新 dataset 快照 digest `4ab7cafd...` 未变，`.archive`/`results`/`.cache/dataset_work`（除验收结果外）未变。静态与运行后扫描旧目录/旧路径零回生，进程检查 387 个无旧路径匹配，隔离日志与近期日志无旧路径写入；`metadata/versions/raw_unified_originals` 保留为合法版本快照。
- **回滚与保留**：旧树完整保留在 `.cache/dataset_work/rollback/dataset_pre_ds_ref01_20261219_141847`（旧 path_map SHA `f5e0bf44...c6c4787` 匹配、内容保留、3 个旧 Junction 仅存于回滚根且未跟随）；回滚脚本 `.cache/dataset_work/temporary/ds_ref01/switch/ds_ref01_20261219_141847/rollback_switch.ps1`（先保留新树再恢复旧树的失败回退逻辑）与 `switch_manifest.json`/`switch_log.json` 已由独立验收核对可用；本次未执行回滚。**未执行**任何删除、清理、quarantine 或 reclaim（archive_b 草案4项约25.8MB等待后续单独批准），回滚根与 staging 源归档保留。
- **适配与回归**：Adapt A（`8125106`：新增 `src/dataset_layout.py`、校验器/报告器/`src/common.py` 新布局边界）与 Adapt B（`1925fd7`：`scripts/ds_training_io.py` 与训练/实验/转换/预登记/增强/候选工具新输出边界与旧默认修复）已整合提交；正式切换后 `tests/test_validity_governance.py` 仍硬编码 4 条旧路径导致前台回归 1 项错误（新布局按设计拒绝旧路径），经理将这 4 个真实开发人脸样本改为新布局稳定 goggles/val 路径（保留原框与 retried 语义）后，前台完整回归 **Ran 239 tests; OK**（exit 0，日志 `.cache/dataset_work/validation/build.log`，48,523 B，SHA `dcc1c0cbc44b853000de526aae1908a0c808d198b4f44bb46c293768c8ee51bb`）；`scripts/verify_r5_assets.py --root .` 默认只读校验 `overall_status=pass`、9/9 checks、issues 0（日志 `.cache/dataset_work/validation/final_verify_r5_assets.log`，46,498 B，SHA `45e80feca482c923d30c81b88c7b7435adf8b90bae0a4025ac98e76c522d4e6d`）。
- **经理证据清单**：Git 提交/推送（`8125106`、`1925fd7` 及本次关闭提交含本计划与 `tests/test_validity_governance.py`，仅选择性提交代码/测试/文档，不含数据/权重/日志/缓存/本机配置，保留既有旧未提交修改，推送后核对 `origin/main` 与本地 HEAD 一致）；切换前后目录对比与占用（上列实测）；归档/删除/保留清单（4 包已落位、未删除未清理、回滚根与 staging 源保留）；回滚验证（manifest/脚本/日志/回滚根核对通过，未触发回滚）；完整回归与 `build.log`（上列 239 tests OK）；最终验收报告/`AGENT_HANDOFF.md`/本地日志更新（`.cache/dataset_work/validation/acceptance/results/`、根交接与 `docs/change_logs/`）。
- **收尾配置遗留修复（2026-12-19 15:04 北京时间）**：独立收尾核实本机 `configs/local.yaml` 旧 24/25/35/36 行仍指向已移走的 `dataset/processed`（`data.train`、`data.holdout`、`face_train.data`、`face_train.source`），导致默认 `python -m scripts.train` 无训练预检被 `validate_active_dataset_paths` 以 exit 2 拒绝。已按用户批准的配置适配范围先做本地原字节备份 `.cache/dataset_work/temporary/config_fix/configs_local.yaml.bak.20261219-145818`（958 B，SHA `baca05cd...dab48a2`），再做最小修正：移除整个废弃 `data:` 段（继承新默认 `dataset/goggles`、`dataset/goggles/test`），`face_train.data` 改为 `dataset/faces/data.yaml`、`face_train.source` 改为 `dataset/originals`（删除会回落 `face_stage.py` 旧默认）；其余用户配置保持不变，新文件 801 B/43 行，SHA `17e083c7...ce5f13`，无旧路径或绝对路径；本机配置与备份均被 Git 忽略、未提交。实际本机配置无训练预检 `.venv\Scripts\python.exe -B -X utf8 -m scripts.train` exit 0/2.982 s，打印并校验 `structure_layout=ds_ref_01_v1`、`data=dataset/goggles`、`holdout=dataset/goggles/test`、`eye_crops=.cache/dataset_work/temporary/course1000_eye_crops/course1000_e01_cls_20261219`、`results=results/course1000_e01_cls_20261219`（均未创建）、`face_train.data/source` 存在；旧路径预检前后均不存在，正式 dataset 57 目录/3,876 文件/逻辑 `3,121,097,159 B` 与内容摘要未变，`results/` 与 `results/eye_crops` 未变，旧树零回生；证据见 `.cache/dataset_work/validation/config_fix/report.md/.json` 与预检日志；未训练/推理/回归，未改代码。残留限制：`scripts/face_stage.py` 与 `scripts/face_validation.py` 仍硬编码旧默认且要求 `review.csv`/源 `images/{train,val,test}`，与当前 `dataset/faces`（无 review.csv、无 test 空壳）不兼容，`--stage face` 新布局预检仍需后续独立代码适配或显式历史复现配置。
- **工程收尾专项补记（2026-12-19 15:50 北京时间）**：已完成并验证：① **E07/E01 裁片基线**：`scripts/course1000_experiments.py` 新增显式 `prepare-e01-crops [--output-root ...] [--execute]`（默认 dry-run 零写入，从 `dataset/metadata/derived_relations.json` + `dataset/goggles` 确定性重建 E01 基线，钉死 manifest SHA `857aae2c...` / counts SHA `43bb5538...`、仅 train/val、已有输出拒绝覆盖、禁止写正式 dataset/旧树）；经理已在允许缓存执行 `--execute` 恢复 canonical `.cache/dataset_work/temporary/course1000_eye_crops/course1000_e01_baseline`（828 裁片 `62,199,358 B`，manifest/counts/树摘要与历史逐字节一致），并用合法新实验名运行 E07 无训练预检 exit 0、零写入（`dry_run=true`、`created_copies=0`、`planned_copies=680`、val SHA 匹配、train-only；原有 E07 seed42 结果/预登记/权重未动）；同时合并任务 2 守卫（硬负样本精确 checkpoint 路径、禁止覆盖已有裁片、只复制 manifest 声明 train/val 裁片、不复制 test/孤儿、E02/E03/E04/E06 缺基线 fail-fast 并绑定 manifest SHA）。② **人脸阶段新布局适配**：`scripts/face_stage.py`/`face_validation.py` 默认新入口 `dataset/faces/data.yaml` + `dataset/originals`，以 `dataset/metadata` 逐图 `review_status=approved` 255/255 与来源 review.csv 哈希/checksums 交叉证据作 fail-closed 校验（不伪造 review.csv/test、不改冻结 data.yaml、legacy 写保护、帮助完善）；真实本机 `--stage face` 训练/验证无训练预检均 exit 0，生效新路径且 dataset/configs/local.yaml/results 未变。③ **其他适配**：`scripts/convert_course300.py` 明确仅历史复现、默认不指向旧 dataset/无参数拒绝/安全缓存/拒绝写 dataset；`scripts/course1000_report.py` 受控报告旧路径 0、绝对路径 0、现役路径 47/47 存在；`scripts/ds_training_io.py`/`scripts/val.py` 暴露 `reference_head` 元数据并输出 `localization_denominator`（新布局人工参考头框 0/150，有效分母 0、未统计 150/150，不以预标/预测框代替，不改历史结果）；`README.md`、`configs/README.md`、`docs/face_stage_training.md` 同步新布局与历史边界。④ **验证与记录**：前台完整回归 **Ran 268 tests; OK**（exit 0，日志 `.cache/dataset_work/validation/engineering_wrapup_build.log`）；针对性测试/预检日志在各 `.cache/dataset_work/validation/*_fix/report.*`；26 条 course1000 训练集许可空值本地追溯（22 正/4 负）为 19 条有本地线索 + 7 条未解，许可值保持 null、不猜不改冻结记录，候选 `course1000_train_license_gaps_v1.json` 仅存 `.cache/dataset_work/validation/license_gaps/`；旧树/归档/缓存回收方案与 Git 历史盘点均只出报告，未删除/移动/清理任何资产；`yolov8n.pt` 权重保持未入库并加入根级 `/*.pt` 忽略；两份旧计划更新为历史归档并纳入 Git。未训练/未外采/未部署。
- **已知非阻断限制与保留项**：活动许可 26 条空值如实保留（未伪造，工程收尾仅完成本地追溯候选，未纳入冻结树/checksums）；58 条 SH17 CC BY-NC-SA 4.0 许可需发布前人工评估；`metadata/versions` 41 快照与 `metadata/frozen` 8 兼容快照存在双存待后续去重；本机 `configs/local.yaml` 失效旧路径覆盖已在收尾安全修复（不提交本机配置），其余用户设置保留；E07 seed42 旧负结果维持 `FAIL_STOP_NO_SEED_EXPANSION` 只读保留、未扩种子/未用封存 test 选模、未替换生产或回滚权重；工程收尾只读审计发现的 `server/README.md`、`deploy/README.md`、`web/README.md` 其它旧权重名/静态路径/断链等文档不一致保留为后续待办（未扩大本轮写入范围）；回滚根、正式归档与 staging 源、唯一证据/权重保留不删；外部检索/下载/扩充保持停止，不再新增数据配额。**结构与功能均通过，DS-REF-01 关闭。**
