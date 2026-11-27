# 支撑区域语义：统一 50 cm 版

日期：2026-11-26。按用户最新要求，**家具旁和门旁都统一按参照物真实碰撞体俯视投影外缘最多 50 cm 生成**。取消面积平方根和半门宽计算，不额外设置最小间距；继续按房间边界、邻居竞争和实际阻隔裁切，保留合理重叠。

50 cm 是向外延伸的距离上限，不是家具长度：长柜的区域可以沿柜边延伸，但垂直柜边的距离不会因柜子较长而变成两米。

## PDF 与批量验证

每页恰好一个独立语义，无封面。PDF 为 A1 横版矢量图，已检查页数、页序、字体和零嵌入位图。两个场景由同一批量命令生成，没有场景专用裁切。

| 场景 | 上面 | 家具旁 | 门旁 | 总页数 | PDF |
| --- | ---: | ---: | ---: | ---: | --- |
| kujiale_0003 | 25 | 25 | 17 | 67 | [打开 PDF](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2_uniform50cm/results/kujiale_0003/kujiale_0003_structured_support_semantics_uniform50cm_songti_vector.pdf) |
| kujiale_0004 | 14 | 17 | 15 | 46 | [打开 PDF](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2_uniform50cm/results/kujiale_0004/kujiale_0004_structured_support_semantics_uniform50cm_songti_vector.pdf) |

核验覆盖每一个保留中心，确认其到参照物投影的距离不超过 0.50 m，并继续检查邻居关系。支撑、房间归属、重叠反查和源资产身份检查均通过；主场景“上面”的全部区域几何指纹与上一版完全一致。启动、初始化与在线采集链路未改动。

## 原先外扩超过两米的实例

厨房1的柜体2旁地面：最大外扩距离由 **2.081 m 改为 0.500 m**，对应区域面积由 6.910 m² 改为 2.024 m²；新版 PDF 第 35 页。

![长家具前后对比](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2_uniform50cm/long_furniture_comparison.png)

[矢量对比图](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2_uniform50cm/long_furniture_comparison.pdf)。

## 本版代表页面

### kujiale_0003 第 1 页：阳台1的门D13旁地面

![阳台1的门D13旁地面](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2_uniform50cm/results/kujiale_0003/semantic_pages/sem_3dceb6c8be1113.png)

### kujiale_0003 第 2 页：阳台1的桌子1旁地面

![阳台1的桌子1旁地面](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2_uniform50cm/results/kujiale_0003/semantic_pages/sem_9cde2ef42bff9c.png)

### kujiale_0003 第 3 页：阳台1的桌子1上

![阳台1的桌子1上](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2_uniform50cm/results/kujiale_0003/semantic_pages/sem_ce4918d22f62ea.png)

### kujiale_0003 第 4 页：阳台1的桌子2旁地面

![阳台1的桌子2旁地面](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2_uniform50cm/results/kujiale_0003/semantic_pages/sem_670bc480275c42.png)

### kujiale_0003 第 6 页：阳台1的桌子3旁地面

![阳台1的桌子3旁地面](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2_uniform50cm/results/kujiale_0003/semantic_pages/sem_577a535df8cc63.png)

### kujiale_0003 第 8 页：卫生间1的柜体2上

![卫生间1的柜体2上](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2_uniform50cm/results/kujiale_0003/semantic_pages/sem_7e3314209d5360.png)

### kujiale_0003 第 23 页：卧室2的柜体1上

![卧室2的柜体1上](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2_uniform50cm/results/kujiale_0003/semantic_pages/sem_a04a70e3925aeb.png)

### kujiale_0003 第 40 页：客厅1的餐桌1上

![客厅1的餐桌1上](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2_uniform50cm/results/kujiale_0003/semantic_pages/sem_d874c43c856a01.png)

### kujiale_0003 第 46 页：客厅1的门D10旁地面

![客厅1的门D10旁地面](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2_uniform50cm/results/kujiale_0003/semantic_pages/sem_cf19a9a5d0a4da.png)

### kujiale_0004 第 1 页：阳台1的门D1旁地面

![阳台1的门D1旁地面](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2_uniform50cm/results/kujiale_0004/semantic_pages/sem_6525ad498585aa.png)

### kujiale_0004 第 3 页：阳台2的柜体1上

![阳台2的柜体1上](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2_uniform50cm/results/kujiale_0004/semantic_pages/sem_877ba1cc151b42.png)

### kujiale_0004 第 8 页：卫生间2的柜体1旁地面

![卫生间2的柜体1旁地面](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2_uniform50cm/results/kujiale_0004/semantic_pages/sem_a5e15a3c4ff6a9.png)

### kujiale_0004 第 23 页：餐厅1的柜体1上

![餐厅1的柜体1上](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2_uniform50cm/results/kujiale_0004/semantic_pages/sem_3193f895bc8091.png)

### kujiale_0004 第 40 页：客厅1的桌子1旁地面

![客厅1的桌子1旁地面](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2_uniform50cm/results/kujiale_0004/semantic_pages/sem_386a2dbb87d3bc.png)

### kujiale_0004 第 46 页：书房1的门D8旁地面

![书房1的门D8旁地面](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2_uniform50cm/results/kujiale_0004/semantic_pages/sem_a13a08d9e3769f.png)

## 规则和数据

底层仍是已有几何支撑中心初筛；边缘处可能因探针自身产生小范围排除，不是附加的语义净空。二维阻隔投影、源资产缺标和参照物类别覆盖等限制延续前版；本轮只统一距离，不扩展其他关系。完整物体支撑、碰撞与执行可行性仍需后续按对象检查。

- kujiale_0003：[规则](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2_uniform50cm/results/kujiale_0003/pilot_rules.json)；[索引](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2_uniform50cm/results/kujiale_0003/semantic_index.json)；[逐条核验](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2_uniform50cm/results/kujiale_0003/semantic_validation.json)；[问题清单](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2_uniform50cm/results/kujiale_0003/issues.json)；[PDF 核验](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2_uniform50cm/results/kujiale_0003/pdf_validation.json)；[页码表](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2_uniform50cm/results/kujiale_0003/semantic_page_index.csv)。
- kujiale_0004：[规则](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2_uniform50cm/results/kujiale_0004/pilot_rules.json)；[索引](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2_uniform50cm/results/kujiale_0004/semantic_index.json)；[逐条核验](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2_uniform50cm/results/kujiale_0004/semantic_validation.json)；[问题清单](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2_uniform50cm/results/kujiale_0004/issues.json)；[PDF 核验](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2_uniform50cm/results/kujiale_0004/pdf_validation.json)；[页码表](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2_uniform50cm/results/kujiale_0004/semantic_page_index.csv)。

[批量执行入口](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2_uniform50cm/run_batch.sh)、[使用说明](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2_uniform50cm/PIPELINE.md)、[批量结果](/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2_uniform50cm/results/batch_results.json)。全部 PDF、图片、脚本及数据在数据盘 `/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2_uniform50cm`；工作区仅交付 Markdown。
