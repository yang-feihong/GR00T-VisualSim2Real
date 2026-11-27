# 结构化支撑语义第二版：邻近关系修订与批量验证

日期：2026-11-26。需求见 [结构化语义需求文档](structured_support_region_semantics_requirements_20261126_zh.md)。

## 1. 新版交付

**[打开 kujiale_0003 新版矢量 PDF](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2/kujiale_0003_structured_support_semantics_v2_songti_vector.pdf)**：67 页，每页恰好对应一个独立语义，无封面或混合语义页。每页左侧全场景定位，右侧放大同一语义；房间内参照物均带实例名称，方便判断桌子1与桌子2、3的关系。

本轮修订了“家具旁、门旁”的生成规则，保留“上面”的原有几何初筛，并把资产盘点、房间归属、门恢复、区域生成、核验和绘图接成了可按场景列表运行的离线流程。启动、初始化和在线采集链路均未改动。

| 当前场景统计 | 数量 |
| --- | ---: |
| 家具上面 | 25 |
| 家具旁地面 | 25 |
| 门旁地面 | 17 |
| 有效独立语义合计 | **67** |
| 保留交集的语义对 | 26 |

这是当前已实现的参照物与关系范围内的条目数，不代表已经穷尽全部自然语言语义。家具参照物仍覆盖桌子、书桌、餐桌、柜体和置物架；所有类别的底层几何支撑结果保持保留，不以这个参照物范围排除花草等资产的物理支撑资格。

## 2. 边界如何改变

**不再给“旁边”附加固定 15 cm 空白带，也不再对所有家具套用 80 cm 距离圈。**

| 判断 | 本版规则 |
| --- | --- |
| 最小间距 | 无额外语义净空；只要求在参照物投影外及合格地面上 |
| 家具的外部范围 | 用真实 XY 碰撞投影的凸包面积平方根作为尺度范围，因此每件家具自动得到不同范围 |
| 周围家具 | 同房间内比较参照距离；若到当前家具的距离超过到最近家具距离的 1.15 倍，就不归入当前家具旁边 |
| 合理重叠 | 距离接近的共享区域可同时属于多个家具旁边，不进行强制互斥分区 |
| 空间阻隔 | 到参照物最近边界的直线不能穿出房间，也不能穿过其他阻隔投影；不把阻隔体向外膨胀以附加净空 |
| 门旁 | 距实际门框投影外缘最多 **50 cm**，且不超过半个门框宽度；再按房间侧、相邻门与阻隔裁切 |

家具竞争和门竞争分别比较，因此合理的“桌旁、门旁”交集仍保留。门侧只要求处于本房间一侧，不再另留 15 cm。

中途尝试过直接用半个门宽作为门旁范围，阳台宽门被放大到约 1.68 m，造成几乎覆盖整个阳台。**该规则已撤回，最终 PDF 已重新生成，阳台门旁范围上限为 0.50 m。** 该区域面积从中间版本约 5.489 m² 收缩到 1.723 m²。

上述公式与 1.15 比值是统一应用的本轮试验规则，属于可解释的几何近似，不等同于已获得人工语义真值。其价值是能用同一流程批量生成与集中复核，后续可统一调整规则再全批次重算。

底层支撑栅格仍沿用现有 5 cm 方形内 9×9 探针及 6 mm 平整度初筛。因此家具贴边处仍可能存在由探针自身产生的小范围排除；这不是重新加回了 15 cm 的语义空白带。具体物体的完整支撑投影、碰撞和净空检查仍在后续处理。

阻隔目前采用高度包围盒与 0.12–1.05 m 区间相交的源碰撞资产的 XY 投影，属于保守的二维近似，并非机器人三维可达性检查；复杂架空或复合家具可能需要进一步完善资产表达。

## 3. 你指出的阳台区域

以下每幅对比只比较同一个语义，灰色家具保留名称，橙色标出本语义的参照物。最终 PDF 中对应页码也列在下面。

### 新版第 1 页：阳台1的门D13旁地面

旧版区域面积 2.226 m²，新版 1.723 m²；本参照物的最终范围上限 0.500 m。

![阳台1的门D13旁地面前后对比](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2/comparison_sem_3dceb6c8be1113.png)

[对应矢量对比图](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2/comparison_sem_3dceb6c8be1113.pdf)。

### 新版第 2 页：阳台1的桌子1旁地面

旧版区域面积 1.789 m²，新版 0.984 m²；本参照物的最终范围上限 0.585 m。

旧版有 15,632 个中心明显更靠近其他家具；新版对所有保留中心检查该条件，违规中心为 0。

![阳台1的桌子1旁地面前后对比](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2/comparison_sem_9cde2ef42bff9c.png)

[对应矢量对比图](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2/comparison_sem_9cde2ef42bff9c.pdf)。

### 新版第 4 页：阳台1的桌子2旁地面

旧版区域面积 1.192 m²，新版 0.490 m²；本参照物的最终范围上限 0.407 m。

旧版有 18,019 个中心明显更靠近其他家具；新版对所有保留中心检查该条件，违规中心为 0。

![阳台1的桌子2旁地面前后对比](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2/comparison_sem_670bc480275c42.png)

[对应矢量对比图](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2/comparison_sem_670bc480275c42.pdf)。

### 新版第 6 页：阳台1的桌子3旁地面

旧版区域面积 1.680 m²，新版 0.734 m²；本参照物的最终范围上限 0.755 m。

旧版有 29,789 个中心明显更靠近其他家具；新版对所有保留中心检查该条件，违规中心为 0。

![阳台1的桌子3旁地面前后对比](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2/comparison_sem_577a535df8cc63.png)

[对应矢量对比图](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2/comparison_sem_577a535df8cc63.pdf)。

桌子1的区域不再绕到桌子2、3的左侧；这由同一套邻居和阻隔规则自动得到，没有为这个阳台手工画多边形。

## 4. 批量化实现与实测

入口是 [run_batch.sh](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2/run_batch.sh)，完整说明见 [PIPELINE.md](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2/PIPELINE.md)。可在宿主机执行：

```bash
bash /mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2/run_batch.sh \
  --scenes kujiale_0003 kujiale_0004 \
  --output /report/new_batch --render
```

这是同一条命令处理多个场景，不需要为其他场景另写坐标、房间 ID、桌子 ID 或门 ID 的例外。场景输入、输出、缓存和资源均可配置；失败按场景记录并继续其他场景，最终有失败时返回非零退出码。

本流程读取原始 USD 与已维护的全场景支撑几何缓存，先核对源 USD、几何缓存、支撑缓存 SHA256 是否一致，再生成场景资产与索引；缺失或过期缓存会报错，不能混用。它不依赖任何历史抓取 seed 或 episode。

最终规则下已通过以下两个场景的完整资产处理、索引核验和全部页面绘图：

| 场景 | 源资产 | 家具参照物 | 门 | 上面 | 家具旁 | 门旁 | PDF 页数 | 结果 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| kujiale_0003 | 556 | 29 | 13 | 25 | 25 | 17 | 67 | 通过 |
| kujiale_0004 | 603 | 19 | 8 | 14 | 17 | 15 | 46 | 通过 |

[批量运行结果](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2/batch_verified_results.json)；[第二个场景 kujiale_0004 的独立语义 PDF](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2/batch_final_verification/kujiale_0004/kujiale_0004_structured_support_semantics_v2_songti_vector.pdf)。

`kujiale_0003` 的源资产驱动批量重建与本次主报告的全部语义 ID、区域几何指纹完全一致，证据见 [批量重建一致性](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2/batch_reproducibility.json)。说明主报告没有依赖单独手修的区域。

实际通过的是这两个场景，不将其表述为全部场景均已通过。资产缺标或歧义仍需要维护，但通过统一问题清单集中复核，无需每个场景重新分析和编写流程。

## 5. 质量检查与仍待维护的数据

对全部区域核对：索引键唯一、非空、合法矢量、面积与栅格一致、真实支撑及所属房间一致；“上面”必须保留源资产身份。家具与门旁区域对所有中心检查尺度和邻居竞争条件，逐条最多抽查 200 条直线的房间包含与阻隔条件。重叠成员栅格重新计算一致，反向查询返回全部归属。

最终主报告 67 页，所有单页身份和合并顺序一致，A1 横版，中文字体嵌入，**PDF 嵌入位图数量为 0**。预览图片只用于 Markdown 阅读，不替代矢量 PDF。

本场景仍有未定房间、两个未可靠归属的地板区域和三个未解决门侧；D3 无房间参照证据的延伸区仍由通用规则自动暂缓赋予标签。没有直接修改源资产或将自动推断冒充为人工确认。

相比旧版 75 条，最终为 67 条。以下旧条目在新规则下没有保留合格中心，已转入空候选问题清单，不作为有效语义发布；这不意味着相应家具在所有任务中都不能放置物体：

- 卫生间1的柜体1旁地面；
- 卫生间1的柜体2旁地面；
- 卫生间2的柜体1旁地面；
- 卫生间2的柜体2旁地面；
- 卧室3的门D3旁地面；
- 厨房1的门D4旁地面；
- 客厅1的门D5旁地面；
- 客厅1的门D13旁地面；

规则和证据：[统一规则](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2/pilot_rules.json)、[主场景逐条核验](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2/semantic_validation.json)、[问题明细](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2/issues.json)、[全部前后面积变化](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2/revision_comparison.json)、[PDF 核验](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2/pdf_validation.json)、[主索引](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2/semantic_index.json)、[CSV 页码索引](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2/semantic_page_index.csv)、[源文件和交付指纹](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2/artifact_manifest.json)。

## 6. 最终 PDF 代表页面

### 第 1 页：阳台1的门D13旁地面

![阳台1的门D13旁地面](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2/semantic_pages/sem_3dceb6c8be1113.png)

### 第 2 页：阳台1的桌子1旁地面

![阳台1的桌子1旁地面](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2/semantic_pages/sem_9cde2ef42bff9c.png)

### 第 3 页：阳台1的桌子1上

![阳台1的桌子1上](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2/semantic_pages/sem_ce4918d22f62ea.png)

### 第 4 页：阳台1的桌子2旁地面

![阳台1的桌子2旁地面](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2/semantic_pages/sem_670bc480275c42.png)

### 第 6 页：阳台1的桌子3旁地面

![阳台1的桌子3旁地面](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2/semantic_pages/sem_577a535df8cc63.png)

### 第 8 页：卫生间1的柜体2上

![卫生间1的柜体2上](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2/semantic_pages/sem_7e3314209d5360.png)

### 第 23 页：卧室2的柜体1上

![卧室2的柜体1上](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2/semantic_pages/sem_a04a70e3925aeb.png)

### 第 40 页：客厅1的餐桌1上

![客厅1的餐桌1上](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2/semantic_pages/sem_d874c43c856a01.png)

### 第 46 页：客厅1的门D10旁地面

![客厅1的门D10旁地面](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2/semantic_pages/sem_cf19a9a5d0a4da.png)

合并后主 PDF 第 1 页（门旁 50 cm 规则）复核图：

![最终合并 PDF 门旁区域](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2/merged_page1_review.png)

第二个场景第 3 页复核图：

![第二个场景复核](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2/second_scene_page3_review.png)

## 7. 全部语义页码

| 页 | 独立语义 | 中心栅格面积（m²） |
| ---: | --- | ---: |
| 1 | 阳台1的门D13旁地面 | 1.7234 |
| 2 | 阳台1的桌子1旁地面 | 0.9835 |
| 3 | 阳台1的桌子1上 | 0.1798 |
| 4 | 阳台1的桌子2旁地面 | 0.4896 |
| 5 | 阳台1的桌子2上 | 0.0904 |
| 6 | 阳台1的桌子3旁地面 | 0.7337 |
| 7 | 阳台1的桌子3上 | 0.4818 |
| 8 | 卫生间1的柜体2上 | 0.0726 |
| 9 | 卫生间1的门D10旁地面 | 0.4657 |
| 10 | 卫生间1的置物架1旁地面 | 0.0927 |
| 11 | 卫生间1的置物架1上 | 0.0098 |
| 12 | 卫生间2的柜体1上 | 0.0702 |
| 13 | 卫生间2的门D8旁地面 | 0.5415 |
| 14 | 卫生间2的置物架1旁地面 | 0.1064 |
| 15 | 卫生间2的置物架1上 | 0.0095 |
| 16 | 卧室1的柜体1旁地面 | 5.7918 |
| 17 | 卧室1的柜体1上 | 0.7705 |
| 18 | 卧室1的门D2旁地面 | 0.5032 |
| 19 | 卧室1的门D12旁地面 | 0.4971 |
| 20 | 卧室1的桌子1旁地面 | 0.6231 |
| 21 | 卧室1的桌子1上 | 0.2677 |
| 22 | 卧室2的柜体1旁地面 | 0.5743 |
| 23 | 卧室2的柜体1上 | 0.0805 |
| 24 | 卧室2的柜体2旁地面 | 0.4505 |
| 25 | 卧室2的柜体2上 | 0.0791 |
| 26 | 卧室2的柜体3旁地面 | 3.4075 |
| 27 | 卧室2的柜体3上 | 0.8786 |
| 28 | 卧室2的门D9旁地面 | 0.4563 |
| 29 | 卧室2的桌子1旁地面 | 1.3833 |
| 30 | 卧室2的桌子1上 | 0.4540 |
| 31 | 卧室3的柜体1旁地面 | 2.0015 |
| 32 | 卧室3的柜体1上 | 0.0980 |
| 33 | 卧室3的门D1旁地面 | 0.4291 |
| 34 | 厨房1的柜体1旁地面 | 0.7639 |
| 35 | 厨房1的柜体2旁地面 | 6.9098 |
| 36 | 厨房1的柜体2上 | 1.2070 |
| 37 | 客厅1的柜体1旁地面 | 3.8380 |
| 38 | 客厅1的柜体1上 | 0.4655 |
| 39 | 客厅1的餐桌1旁地面 | 9.6743 |
| 40 | 客厅1的餐桌1上 | 1.7813 |
| 41 | 客厅1的门D1旁地面 | 0.4091 |
| 42 | 客厅1的门D4旁地面 | 1.4789 |
| 43 | 客厅1的门D6旁地面 | 1.1999 |
| 44 | 客厅1的门D7旁地面 | 0.6599 |
| 45 | 客厅1的门D9旁地面 | 0.4638 |
| 46 | 客厅1的门D10旁地面 | 0.6167 |
| 47 | 客厅1的门D12旁地面 | 0.4695 |
| 48 | 客厅1的桌子1旁地面 | 0.6317 |
| 49 | 客厅1的桌子1上 | 0.1064 |
| 50 | 客厅1的桌子2旁地面 | 3.3262 |
| 51 | 客厅1的桌子2上 | 0.5411 |
| 52 | 客厅1的桌子3旁地面 | 0.7500 |
| 53 | 客厅1的桌子3上 | 0.1903 |
| 54 | 储物间1的柜体1旁地面 | 2.7017 |
| 55 | 储物间1的柜体1上 | 1.1045 |
| 56 | 储物间1的门D2旁地面 | 0.4691 |
| 57 | 储物间1的门D8旁地面 | 0.6516 |
| 58 | 书房1的柜体1旁地面 | 2.0865 |
| 59 | 书房1的柜体1上 | 0.3361 |
| 60 | 书房1的柜体2旁地面 | 0.8979 |
| 61 | 书房1的书桌1旁地面 | 2.9783 |
| 62 | 书房1的书桌1上 | 0.4723 |
| 63 | 书房1的门D7旁地面 | 0.3778 |
| 64 | 书房1的桌子1旁地面 | 0.7727 |
| 65 | 书房1的桌子1上 | 0.1426 |
| 66 | 书房1的桌子2旁地面 | 1.0486 |
| 67 | 书房1的桌子2上 | 0.3161 |

所有 PDF、图片、依赖快照和离线脚本位于数据盘 `/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2`；工作区仅保留 Markdown 需求和报告。
