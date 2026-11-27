# kujiale_0003 结构化支撑区域语义试点报告

日期：2026-11-26。对应需求：[地图支撑区域的结构化语义索引与采样需求](structured_support_region_semantics_requirements_20261126_zh.md)。

本页保留第一版结果。“旁边”的固定间距和范围已修订，门旁最终上限改为 50 cm；请查看[第二版报告与新版 PDF](structured_support_semantics_revision_v2_20261126_zh.md)。

## 1. 交付结果

已选取 **kujiale_0003** 完成一轮离线试点：核对房间及参照物实例，关联真实碰撞几何上的支撑区域，构建空间关系，生成可枚举、可查询且保留重叠的语义索引。

**[打开 75 页矢量 PDF](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126/kujiale_0003_structured_support_semantics_75pages_songti_vector.pdf)**。每页恰好对应一个独立语义，没有封面或混合语义汇总页；同页左侧是全场景定位，右侧是同一语义的房间局部放大。版式参考用户指定的 [260 场景门台账](/mnt/data1/yangfeihong/docker/doorman_docker_package/vlnverse_selected_1187_doors_260scenes_songti.pdf)，采用 A1 横版、宋体风格中文字体和矢量区域，PDF 约 49.8 MB。

| 统计口径 | 数量 |
| --- | ---: |
| 源资产实例 | 556 |
| 源房间实例 | 11，其中 10 个有明确类别 |
| 本轮家具参照物实例 | 29 |
| 门实例 | 13 |
| 几何初筛得到的支撑块 | 424 |
| 有效离散语义 | **75** |
| 家具上面 `on` | 25 |
| 家具旁地面 `beside_floor` | 29 |
| 门旁地面 `beside_door_floor` | 21 |
| 存在交集的语义对 | **40** |

**75 是本轮所选关系与参照物范围内的有效语义数，不是该场景所有可能语言表达的总数。** 本轮覆盖桌子、书桌、餐桌、柜体、置物架的“上面”和“旁边地面”，以及门的“旁边地面”。床、椅子、窗台等语义尚未扩展；原始几何支撑结果保留全部资产类别，不以家具类别名单判定能否支撑物体。

本轮仅新增离线数据、处理脚本与报告，未改动启动、初始化、任务采集或在线采样链路。

## 2. 一个语义具体是什么

索引键是 **场景 + 房间实例 + 参照物实例 + 空间关系**。例如，“客厅1的餐桌1上”关联 `livingroom_767839` 与 `/Root/Meshes/livingroom_767839/dining_table_0000`，不是只有“桌面”类别。参照物实例、实际承载的支撑资产、网格来源分别记录，能够追溯。

每个条目包含稳定 ID、PDF 页码、中文名称、房间、参照物、关系规则、支撑区域矢量边界、6.25 mm 栅格掩码、支撑高度、几何支撑块 ID 和源碰撞网格路径。一个条目可保留多个不连通区域；本轮没有仅因不连通而另造一个语义。门两侧若属于不同房间，分别形成条目；两侧均属于同一房间时按索引键合并。

图例：**青绿色为本页语义区域，橙色为本页参照物的碰撞体俯视投影，深蓝边界为所属房间，灰色为其他资产或待核定区域。** 每页只高亮本页语义，重叠关系保存在索引并列于页脚。

## 3. 本轮如何落到真实区域

以下距离和边界处理是**本场景试验参数**，保存在 [pilot_rules.json](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126/pilot_rules.json)，尚不作为全场景或线上规则定稿。

| 关系 | 本轮区域定义 |
| --- | --- |
| 家具上面 | 几何探针实际命中同一参照物源资产的合格支撑中心，并限制在其房间范围内；不把其他独立摆件自动认作家具的一部分 |
| 家具旁地面 | 距参照物真实碰撞体 XY 投影外缘 0.15–0.80 m 的合格地面中心；位于同一房间，通向最近参照点的直线不穿出房间 |
| 门旁地面 | 距门框轴线段不超过 0.80 m，向本房间一侧至少深入 0.15 m；位于同一房间的合格地面上，至该侧落点的直线不穿出房间 |

“旁边”的直线检查只用于减少跨房间归属，不代表已经验证机器人的行走可达性。

支撑初筛沿用现有几何检查：以中心周围 5 cm 正方形的 9×9 探针检查朝上表面，法线竖直分量 >0.97，所有命中点相对中心高度差 <6 mm，中心高度在 −0.02 至 1.05 m。本轮以 6.25 mm 中心栅格保存结果；地面关系另要求实际命中地板资产且高度在 −0.02 至 0.12 m。

**这是支撑初筛，不是某个具体物体的完整放置可行性结论。** 目标物体完整投影、碰撞、净空及机器人执行能力仍需后续按对象检查；矢量边界表达栅格中心所占单元，不应理解成已对区域内所有连续位置做了精确证明。区域面积也是这些单元的合计面积。

房间类别首先来自 USD 中的房间分组；独立地板通过家具参照物空间重叠归属到房间。已接受分配的房间投票优势均为 100%。地砖缝会使原始俯视投影碎裂，因此仅在**语义房间包络**上使用 1 cm 闭运算填补约 2 cm 内的小缝隙；原碰撞体和支撑探针结果不变，处理前后面积记录在房间分配数据中。

此外，`floor_0012` 是整屋基础板，不是一个房间。它的顶面约 z=0.001545 m，略高于部分装饰地板，实际射线可能命中基础板。因此“用来判断所属房间的地板边界”与“真正承载该点的碰撞资产”分别保留，不能混为一列。

## 4. 房间覆盖及页码

| 房间 | 上面 | 家具旁 | 门旁 | 合计 | PDF 页码 |
| --- | ---: | ---: | ---: | ---: | --- |
| 阳台1 | 3 | 3 | 1 | 7 | 1–7 |
| 卫生间1 | 2 | 3 | 1 | 6 | 8–13 |
| 卫生间2 | 2 | 3 | 1 | 6 | 14–19 |
| 卧室1 | 2 | 2 | 2 | 6 | 20–25 |
| 卧室2 | 4 | 4 | 1 | 9 | 26–34 |
| 卧室3 | 1 | 1 | 2 | 4 | 35–38 |
| 厨房1 | 1 | 2 | 1 | 4 | 39–42 |
| 客厅1 | 5 | 5 | 9 | 19 | 43–61 |
| 储物间1 | 1 | 1 | 2 | 4 | 62–65 |
| 书房1 | 4 | 5 | 1 | 10 | 66–75 |

完整逐页表见文末，亦可下载 [CSV 页码索引](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126/semantic_page_index.csv)。

## 5. 重叠和反向查询

保留 **40 对**重叠语义，没有通过裁切把地图强行分区。在世界坐标约 **(1.39375, 1.83125, 0.00154543) m** 的位置，离线查询同时返回：

- 卫生间1的柜体1旁地面；
- 卫生间1的柜体2旁地面；
- 卫生间1的门D10旁地面；
- 卫生间1的置物架1旁地面。

[查询结果](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126/query_example.json)、[全部重叠记录](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126/overlaps.json) 与 [离线查询工具](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126/query_semantics.py) 已保留。工具按最近的 6.25 mm 栅格中心及 6 mm 高度容差查询，返回全部归属；不是连续几何精确查询，也没有接入在线采样。

## 6. 发现的资产问题和本轮边界

| 问题 | 本轮处理 |
| --- | --- |
| `unknown_767846` 房间类型缺失 | 保留源实例，图中标“未定房间1”；不编造类别、不发布其语义 |
| `floor_0008` 缺少可靠房间参照 | 保留几何和问题记录，标为待核定区域 |
| 卧室3地板跨过 D3 延伸至另一侧 | 该侧 3.1595 m² 没有房间功能参照物证据，暂不沿用卧室标签，留待资产标注复核；这是一条自动推断的保守排除记录，并非已人工确认的边界修正 |
| D3、D6、D11 各一个门侧缺少可靠房间归属 | 保留门侧记录，不生成虚构的房间语义 |
| 4 个柜体的“上面”无合格支撑中心 | 不发布空条目；仅表示未通过本轮高度、探针和同一资产身份规则，不宣称这些柜体在任何任务中都不能放物体 |

门共 13 扇：7 扇来自维护中的原生运行时门记录，另 6 扇从场景静态门框恢复；来源、门框几何与门侧证据保存在 [门实例数据](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126/doors.json) 与 [参照物数据](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126/references.json)。

问题明细见 [issues.json](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126/issues.json)，D3 推断见 [room_domain_refinements.json](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126/room_domain_refinements.json)。[manual_overrides.json](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126/manual_overrides.json) 为空的人工修正预留层，本轮没有实现人工标注编辑器或将人工修正接回流水线。

下图用于核对房间和门，红色箭头表示门轴正侧方向，灰色块为待核定区域；它是配套复核图，不额外占用 PDF 语义页。

![房间与门归属复核](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126/room_door_review.png)

## 7. 代表页面

以下预览均来自报告页面。清晰细节请以矢量 PDF 为准。

### 第 46 页：客厅1的餐桌1上

![客厅1的餐桌1上](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126/semantic_pages/sem_d874c43c856a01.png)

### 第 40 页：厨房1的柜体2旁地面

![厨房1的柜体2旁地面](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126/semantic_pages/sem_f8eeead26ddbed.png)

### 第 23 页：卧室1的门D12旁地面

![卧室1的门D12旁地面](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126/semantic_pages/sem_adb2411cd3eb79.png)

### 第 8 页：卫生间1的柜体1旁地面

![卫生间1的柜体1旁地面](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126/semantic_pages/sem_5ea68067307cfe.png)

合并后 PDF 第 46 页复核图：

![合并后 PDF 第46页](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126/merged_page46_review.png)

## 8. 核验与产物

已对全部 75 条目检查唯一索引键、非空、矢量合法性、栅格面积一致、支撑与房间包含关系；“上面”保留精确源资产身份。家具旁及门旁关系逐条抽查最多 200 个中心，检查真实距离和房间内直线；完整重叠计数栅格重新计算一致，反查示例返回全部 4 个归属，错误高度和越界查询不返回有效语义。

对本次重新生成的支撑几何另抽取 200 个位置与生产支撑检查辅助函数核对，差异 0。PDF 检查全部 75 页的单页身份、合并顺序和 A1 横版尺寸，嵌入位图数量为 **0**，字体为嵌入的 Noto Serif CJK SC 矢量字形；人工查看了第 8、23、40、46 页以及房间复核图。

| 产物 | 用途 |
| --- | --- |
| [结构化索引](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126/semantic_index.json) | 全部语义、来源、区域矢量、掩码路径及 PDF 页码 |
| [房间资产](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126/rooms.json) | 房间实例与边界 |
| [实际支撑块](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126/physical_support_patches.json) | 全类别几何初筛结果，不按参照物类别删除 |
| [试验规则](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126/pilot_rules.json) | 距离、门侧和房间包络参数 |
| [语义核验](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126/semantic_validation.json) | 逐条检查与重叠反查证据 |
| [生产探针比对](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126/production_probe_validation.json) | 200 个样本的一致性结果 |
| [PDF 核验](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126/pdf_validation.json) | 页数、顺序、矢量和字体检查 |
| [环境记录](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126/environment.json) | Python、GPU 及依赖版本 |
| [文件清单与 SHA256](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126/artifact_manifest.json) | 源 USD、门目录、脚本及交付文件指纹 |

全部 PDF、预览、结构化数据、离线脚本与依赖辅助模块快照位于数据盘：`/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126`。工作区仅交付本文 Markdown。后续可据此审阅关系定义和待核定区域，再决定如何推广到其他场景。

## 9. 全部独立语义页索引

| 页 | 独立语义 | 栅格中心区域面积（m²） |
| ---: | --- | ---: |
| 1 | 阳台1的门D13旁地面 | 2.2257 |
| 2 | 阳台1的桌子1旁地面 | 1.7888 |
| 3 | 阳台1的桌子1上 | 0.1798 |
| 4 | 阳台1的桌子2旁地面 | 1.1919 |
| 5 | 阳台1的桌子2上 | 0.0904 |
| 6 | 阳台1的桌子3旁地面 | 1.6797 |
| 7 | 阳台1的桌子3上 | 0.4818 |
| 8 | 卫生间1的柜体1旁地面 | 0.8991 |
| 9 | 卫生间1的柜体2旁地面 | 1.3240 |
| 10 | 卫生间1的柜体2上 | 0.0726 |
| 11 | 卫生间1的门D10旁地面 | 0.8309 |
| 12 | 卫生间1的置物架1旁地面 | 1.2349 |
| 13 | 卫生间1的置物架1上 | 0.0098 |
| 14 | 卫生间2的柜体1旁地面 | 1.2438 |
| 15 | 卫生间2的柜体1上 | 0.0702 |
| 16 | 卫生间2的柜体2旁地面 | 0.8709 |
| 17 | 卫生间2的门D8旁地面 | 1.0586 |
| 18 | 卫生间2的置物架1旁地面 | 0.5409 |
| 19 | 卫生间2的置物架1上 | 0.0095 |
| 20 | 卧室1的柜体1旁地面 | 2.9605 |
| 21 | 卧室1的柜体1上 | 0.7705 |
| 22 | 卧室1的门D2旁地面 | 0.8199 |
| 23 | 卧室1的门D12旁地面 | 0.9588 |
| 24 | 卧室1的桌子1旁地面 | 1.0370 |
| 25 | 卧室1的桌子1上 | 0.2677 |
| 26 | 卧室2的柜体1旁地面 | 1.0480 |
| 27 | 卧室2的柜体1上 | 0.0805 |
| 28 | 卧室2的柜体2旁地面 | 0.9302 |
| 29 | 卧室2的柜体2上 | 0.0791 |
| 30 | 卧室2的柜体3旁地面 | 2.2607 |
| 31 | 卧室2的柜体3上 | 0.8786 |
| 32 | 卧室2的门D9旁地面 | 0.6547 |
| 33 | 卧室2的桌子1旁地面 | 1.2148 |
| 34 | 卧室2的桌子1上 | 0.4540 |
| 35 | 卧室3的柜体1旁地面 | 1.4552 |
| 36 | 卧室3的柜体1上 | 0.0980 |
| 37 | 卧室3的门D1旁地面 | 0.7904 |
| 38 | 卧室3的门D3旁地面 | 1.5182 |
| 39 | 厨房1的柜体1旁地面 | 2.0229 |
| 40 | 厨房1的柜体2旁地面 | 2.7103 |
| 41 | 厨房1的柜体2上 | 1.2070 |
| 42 | 厨房1的门D4旁地面 | 2.2425 |
| 43 | 客厅1的柜体1旁地面 | 3.0807 |
| 44 | 客厅1的柜体1上 | 0.4655 |
| 45 | 客厅1的餐桌1旁地面 | 4.8249 |
| 46 | 客厅1的餐桌1上 | 1.7813 |
| 47 | 客厅1的门D1旁地面 | 0.8325 |
| 48 | 客厅1的门D4旁地面 | 2.2127 |
| 49 | 客厅1的门D5旁地面 | 1.7269 |
| 50 | 客厅1的门D6旁地面 | 1.6625 |
| 51 | 客厅1的门D7旁地面 | 1.2036 |
| 52 | 客厅1的门D9旁地面 | 1.2818 |
| 53 | 客厅1的门D10旁地面 | 1.1024 |
| 54 | 客厅1的门D12旁地面 | 0.7785 |
| 55 | 客厅1的门D13旁地面 | 2.0163 |
| 56 | 客厅1的桌子1旁地面 | 2.0450 |
| 57 | 客厅1的桌子1上 | 0.1064 |
| 58 | 客厅1的桌子2旁地面 | 3.4608 |
| 59 | 客厅1的桌子2上 | 0.5411 |
| 60 | 客厅1的桌子3旁地面 | 2.4047 |
| 61 | 客厅1的桌子3上 | 0.1903 |
| 62 | 储物间1的柜体1旁地面 | 1.5519 |
| 63 | 储物间1的柜体1上 | 1.1045 |
| 64 | 储物间1的门D2旁地面 | 0.9390 |
| 65 | 储物间1的门D8旁地面 | 1.1658 |
| 66 | 书房1的柜体1旁地面 | 2.0863 |
| 67 | 书房1的柜体1上 | 0.3361 |
| 68 | 书房1的柜体2旁地面 | 1.3754 |
| 69 | 书房1的书桌1旁地面 | 2.2288 |
| 70 | 书房1的书桌1上 | 0.4723 |
| 71 | 书房1的门D7旁地面 | 0.9358 |
| 72 | 书房1的桌子1旁地面 | 2.0091 |
| 73 | 书房1的桌子1上 | 0.1426 |
| 74 | 书房1的桌子2旁地面 | 1.6584 |
| 75 | 书房1的桌子2上 | 0.3161 |
