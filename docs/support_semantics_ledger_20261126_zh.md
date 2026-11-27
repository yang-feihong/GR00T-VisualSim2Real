# VLNVerse 全262场景支撑面语义台账

日期：2026-11-26。

[下载完整矢量PDF台账：262场景、262页](/mnt/data2/yangfeihong/auto_open_sandboxes/support_semantics_ledger_20261126/vlnverse_support_semantics_262scenes_songti_vector.pdf)

全量源资产中共发现 **111 种语义细类**；其中 **93 种**在当前任务范围内找到通过几何初筛的支撑中心，涉及 **26,208 个资产**。图中按20个语义组着色，完整细类和场景明细见下表与CSV。

**先按真实碰撞几何判断支撑，再按语义分类着色。所有类别参加同一几何核验，没有语义白名单。** 名为 `flower` 的资产如果确有足够宽、平整的实际支撑面，同样保留；名字不会决定它能不能放物体。

## PDF版式与读图

严格参考用户指定的 [门台账PDF](/mnt/data1/yangfeihong/docker/doorman_docker_package/vlnverse_selected_1187_doors_260scenes_songti.pdf)：A1横向841×594 mm、宋体、场景统一1:75，每个场景一页，左右两幅俯视图。按原尺寸打印时比例成立。

- 左图：几何初筛合格的支撑中心，按源资产语义着色。
- 右图：完全相同的支撑中心，按当前代码的地面、桌、椅、沙发、床、其他家具六类标签着色。
- 灰色细线提供碰撞体竖面轮廓参照。着色格表示该格中心的81个支撑探针通过检查，不表示任意大小的物体都能放下。
- 图中边界为矢量路径，文字为嵌入宋体字形；没有把场景截图或位图贴进PDF。

## 几何初筛具体检查什么

| 条件 | 本台账的实际计算 |
| --- | --- |
| 几何来源 | 生产代码读取的真实启用碰撞网格及其世界坐标变换；没有用家具包围盒代替支撑面 |
| 法向 | 朝上面的单位法向 `nz > 0.97` |
| 支撑宽度 | 以每个候选中心为基准，检查5 cm × 5 cm方形范围内9×9共81个位置 |
| 平整度 | 81个位置全部命中朝上面，且各命中高度与中心高度差严格小于6 mm |
| 中心高度 | −0.02 m ≤ z ≤ 1.05 m，沿用当前采集任务窗口 |
| 射线范围 | 从z=1.35 m向下到−0.2 m，取原生碰撞几何的首个朝上命中，沿用采集支撑查询口径 |
| 中心采样 | XY间隔6.25 mm。它正好是5 cm范围9个探针之间的间隔，可共享同一射线高度图完成81点核验 |

累计核验 **1,061,971,878 个中心采样位置**，其中 **590,528,847 个**通过上述检查。分语义的格网边界经合并后写成矢量多边形，保留孔洞；逐场景检查矢量面积与合格采样格数量一致。

这是对采样中心的几何支撑初筛，不是连续空间的解析全集。采样间隔为6.25 mm，着色格代表中心测试结果，格内其他位置没有逐点证明；较窄的中心可选区域可能被采样漏掉。高于1.05 m的柜顶、窗台等不属于当前任务高度窗口。

具体物体还须检查完整支撑投影、碰撞与夹爪净空、逆解和路径，最终稳定性还需要物理执行验证。台账不把这些依赖具体物体和机器人状态的结果冒充为场景固有语义。没有修改采集代码，也没有启动新的采集实验。

## 各语义组统计

“场景数”指该语义组至少有一个合格中心的场景数量；一个场景可同时计入多组。资产数按各场景中的源资产实例计数。

| 语义组 | 场景数 / 262 | 含合格中心的资产数 |
| --- | ---: | ---: |
| 地面 | 260 | 2,226 |
| 桌／书桌／餐桌面 | 262 | 1,473 |
| 椅／凳／长凳面 | 261 | 1,970 |
| 沙发表面 | 261 | 639 |
| 床面 | 257 | 645 |
| 柜体／置物架 | 262 | 3,241 |
| 窗构件上表面 | 215 | 747 |
| 洗手盆／马桶／浴缸等 | 262 | 1,086 |
| 家电／设备上表面 | 241 | 512 |
| 钢琴等大型物件 | 11 | 11 |
| 收纳／篮／装饰盒 | 111 | 199 |
| 织物／软装上表面 | 262 | 3,268 |
| 书／办公用品 | 252 | 1,467 |
| 厨具／餐具等小物 | 245 | 2,448 |
| 花／植物／花瓶 | 190 | 410 |
| 摆件／生活杂物 | 242 | 1,209 |
| 灯具／烛台 | 158 | 313 |
| 帘／屏风 | 148 | 471 |
| 墙顶／柱顶／台阶 | 262 | 2,334 |
| 未明确语义 | 260 | 1,539 |

## 餐桌、窗台与花草

**餐桌：** `dining_table` 就是桌子。本次在 **240 个场景、264 个餐桌资产**上找到合格支撑中心。当前 [scene_geometry.py:116](../gr00t/rl/scene/scene_geometry.py) 的 `surface_type()` 只匹配 `table`、`desk`，漏掉 `dining_table`，所以它被归入标签5“其他家具”。左图按源语义将餐桌归到桌类，右图保留当前代码的标签，方便直接看出差异。本次未改分类代码。

`bench` 同样没有被当前椅类匹配规则识别。柜体、架子、窗、卫生设施、家电等也没有单独的代码标签。代码中标签5的命中高度低于0.12 m时，采样阶段会再将其视作地面，因此右图“地面”不一定都来自源类别 `floor`。

**窗台：** 全262场景的源资产类别中没有独立的 `windowsill`、`window_sill` 或“窗台”名称。`window` 类中有通过几何检查的面，统一称为“窗构件上表面”；不能只凭 `window` 标签断言它就是窗台，也不能据此断言没有窗台几何。

**花草：** `flower` 类共有 **125 个场景、226 个资产**找到合格中心。它们按真实几何结果保留，既没有因名字被剔除，也没有把所有朝上三角面直接当成可放置面。

例：`kujiale_0005` 的 `/Root/Meshes/studyroom_625947/flower_0001`，抽查支撑中心为 `[3.675, 10.15625, 0.331408]` m。调用原采集的81探针函数复核，全部通过：最大高度差 **0.007749 mm**，最小法向z分量 **0.99999964**。这只证明该资产中的这处碰撞支撑区域符合初筛，不推断它具体是花瓣、盆土还是底座。
[花草实例的源网格路径与复核结果](/mnt/data2/yangfeihong/auto_open_sandboxes/support_semantics_ledger_20261126/flower_support_validation.json)

## 全部源语义细类

源场景数统计全部启用碰撞网格中的该类；合格场景数额外要求采样位置通过上述几何条件。数字后缀已统一移除。合格数为0表示未在本次采样和高度窗口找到合格中心，不表示按类别禁止放置。

| 源类别 | 源场景数 | 合格场景数 | 合格资产数 |
| --- | ---: | ---: | ---: |
| `air_conditioner` | 33 | 9 | 9 |
| `air_purifier` | 3 | 2 | 3 |
| `bag` | 1 | 0 | 0 |
| `basin` | 260 | 259 | 657 |
| `basket` | 3 | 2 | 3 |
| `bathroom_product` | 262 | 92 | 144 |
| `bathtub` | 29 | 28 | 32 |
| `bed` | 260 | 257 | 645 |
| `bedding` | 251 | 251 | 1052 |
| `bench` | 5 | 5 | 5 |
| `blanket` | 5 | 4 | 8 |
| `book` | 257 | 250 | 1318 |
| `bottle` | 3 | 0 | 0 |
| `bowl` | 106 | 39 | 89 |
| `bread_machine` | 7 | 3 | 3 |
| `builtin_oven` | 38 | 8 | 9 |
| `cabinet` | 262 | 262 | 3126 |
| `carpet` | 1 | 1 | 7 |
| `ceiling` | 262 | 5 | 7 |
| `ceiling_light` | 243 | 1 | 2 |
| `celling` | 2 | 0 | 0 |
| `chair` | 259 | 259 | 1697 |
| `chandelier` | 257 | 1 | 1 |
| `chopstick` | 40 | 5 | 20 |
| `clock` | 82 | 3 | 3 |
| `closestool` | 253 | 253 | 392 |
| `cloth` | 2 | 0 | 0 |
| `coffee_maker` | 2 | 0 | 0 |
| `computer` | 1 | 1 | 1 |
| `cookware` | 88 | 58 | 66 |
| `cosmetic` | 147 | 19 | 24 |
| `couch` | 1 | 1 | 1 |
| `cup` | 190 | 106 | 186 |
| `curtain` | 229 | 145 | 466 |
| `cushion` | 66 | 62 | 79 |
| `daily_equipment` | 239 | 52 | 86 |
| `decorative_box` | 58 | 22 | 38 |
| `desk` | 150 | 150 | 217 |
| `dining_table` | 241 | 240 | 264 |
| `dish_washer` | 7 | 0 | 0 |
| `door` | 29 | 29 | 67 |
| `door_handle` | 19 | 0 | 0 |
| `electric_appliance` | 139 | 50 | 63 |
| `electric_cooker` | 1 | 1 | 1 |
| `entrance` | 200 | 186 | 201 |
| `faucet` | 1 | 0 | 0 |
| `floor` | 260 | 260 | 2226 |
| `floor_lamp` | 70 | 46 | 56 |
| `flower` | 256 | 125 | 226 |
| `food` | 1 | 0 | 0 |
| `fork` | 76 | 49 | 255 |
| `fridge` | 179 | 159 | 162 |
| `fruit` | 1 | 0 | 0 |
| `hardware_decoration` | 108 | 31 | 73 |
| `induction_cooker` | 1 | 1 | 1 |
| `kettle` | 32 | 15 | 15 |
| `kitchenware` | 175 | 105 | 197 |
| `knife` | 95 | 57 | 217 |
| `menorah` | 63 | 8 | 15 |
| `microwave` | 34 | 3 | 3 |
| `mirror` | 246 | 14 | 15 |
| `night_stand` | 1 | 1 | 1 |
| `office_supply` | 112 | 82 | 149 |
| `ornament` | 260 | 215 | 752 |
| `other_cooker` | 198 | 170 | 174 |
| `other_furniture` | 1 | 0 | 0 |
| `other_light` | 32 | 5 | 11 |
| `painting` | 251 | 13 | 16 |
| `pendant` | 1 | 0 | 0 |
| `pet` | 8 | 1 | 1 |
| `piano` | 11 | 11 | 11 |
| `picture_frame` | 199 | 15 | 23 |
| `pillar` | 2 | 1 | 2 |
| `pillow` | 260 | 257 | 1717 |
| `plate` | 202 | 135 | 543 |
| `range_hood` | 223 | 0 | 0 |
| `screen` | 19 | 5 | 5 |
| `sculpture` | 18 | 7 | 8 |
| `shelf` | 244 | 73 | 114 |
| `shoe` | 1 | 0 | 0 |
| `shower` | 1 | 0 | 0 |
| `sofa` | 260 | 260 | 638 |
| `sound` | 7 | 3 | 6 |
| `spoon` | 122 | 52 | 226 |
| `spot_light` | 183 | 1 | 2 |
| `stair` | 2 | 2 | 2 |
| `stool` | 137 | 128 | 268 |
| `storage` | 205 | 100 | 158 |
| `table` | 260 | 258 | 992 |
| `table_lamp` | 226 | 130 | 221 |
| `tablecloth` | 113 | 91 | 358 |
| `tea_set` | 123 | 37 | 97 |
| `television` | 256 | 10 | 14 |
| `throw_pillow` | 23 | 16 | 47 |
| `toilet` | 4 | 4 | 5 |
| `tooling` | 26 | 7 | 9 |
| `towel` | 1 | 0 | 0 |
| `toy` | 84 | 23 | 42 |
| `tray` | 196 | 167 | 363 |
| `unknown` | 231 | 163 | 506 |
| `unlabelled` | 260 | 246 | 1033 |
| `vase` | 248 | 125 | 184 |
| `wall` | 262 | 262 | 2055 |
| `wall_decoration` | 152 | 13 | 13 |
| `wall_light` | 75 | 3 | 5 |
| `washing_machine` | 124 | 52 | 59 |
| `water_cooler` | 4 | 4 | 4 |
| `water_heater` | 18 | 0 | 0 |
| `water_tap` | 1 | 0 | 0 |
| `window` | 262 | 215 | 747 |
| `wine_set` | 172 | 46 | 174 |

## 覆盖、格式与验证

- 默认场景发现函数与台账清单逐项相同，共262个场景条目；其中255个常规名称、7个`_fix`目录。按默认池逐一出页。参考门台账的260页只用于版式、字体和比例参照。
- 最终PDF共262页，全部为A1横向、统一场景比例1:75；每页恰好对应一个场景。
- 最终PDF嵌入位图数为 **0**；使用嵌入的 `NotoSerifCJKsc-Regular` 宋体矢量字形。
- 11项几何与矢量边界检查通过，覆盖宽平面、过窄面、恰好9×9范围、高度上限、小坡度、过大坡度、探针范围内孔洞、多边形孔洞、对角相接、相邻语义和随机标签。
- 抽查200个真实场景位置，与原采集的81探针函数判定一致，0处不一致；另对上述花草实例复核81个探针全部通过。
- 全262页均核验没有类别白名单、使用同一组几何阈值、矢量面积与合格中心格数一致。

## 文件与复现

- [完整矢量PDF](/mnt/data2/yangfeihong/auto_open_sandboxes/support_semantics_ledger_20261126/vlnverse_support_semantics_262scenes_songti_vector.pdf)
- [完整细类统计CSV](/mnt/data2/yangfeihong/auto_open_sandboxes/support_semantics_ledger_20261126/raw_semantics_census.csv)
- [逐场景语义统计CSV](/mnt/data2/yangfeihong/auto_open_sandboxes/support_semantics_ledger_20261126/scene_semantics_census.csv)
- [页码、场景与来源索引CSV](/mnt/data2/yangfeihong/auto_open_sandboxes/support_semantics_ledger_20261126/page_index.csv)
- [统计、口径和来源哈希JSON](/mnt/data2/yangfeihong/auto_open_sandboxes/support_semantics_ledger_20261126/summary.json)
- [PDF覆盖与矢量格式核验](/mnt/data2/yangfeihong/auto_open_sandboxes/support_semantics_ledger_20261126/pdf_validation.json)
- [几何与矢量验证](/mnt/data2/yangfeihong/auto_open_sandboxes/support_semantics_ledger_20261126/geometry_support_validation.json)
- [原采集探针对照验证](/mnt/data2/yangfeihong/auto_open_sandboxes/support_semantics_ledger_20261126/production_probe_validation.json)
- [GPU几何核验脚本](/mnt/data2/yangfeihong/auto_open_sandboxes/support_semantics_ledger_20261126/audit_gpu_support.py)；[矢量绘制脚本](/mnt/data2/yangfeihong/auto_open_sandboxes/support_semantics_ledger_20261126/render_geometric_ledger.py)；[汇总与PDF核验脚本](/mnt/data2/yangfeihong/auto_open_sandboxes/support_semantics_ledger_20261126/finalize_geometric_ledger.py)

逐场景、逐资产的原始类别、碰撞网格路径、命中高度、源文件哈希和合格中心数量保存在 `/mnt/data2/yangfeihong/auto_open_sandboxes/support_semantics_ledger_20261126/geometric_pages/<场景>.json`。合格中心格与实际命中高度保存在 `/mnt/data2/yangfeihong/auto_open_sandboxes/support_semantics_ledger_20261126/support_grids/<场景>.npz`。CSV中的面积是合格中心采样格的面积，不是完整原始支撑面的面积。

所有PDF、预览图、脚本及中间数据均在数据盘，工作区只新增本Markdown。核验后清理本轮可重建的大型原始三角面缓存及旧版草稿，保留最终PDF、合格支撑格、逐资产JSON、CSV和生成脚本，源场景不受影响。

## 页面预览

### kujiale_0003

![kujiale_0003 几何支撑面语义台账](/mnt/data2/yangfeihong/auto_open_sandboxes/support_semantics_ledger_20261126/geometric_pages/kujiale_0003.png)

### kujiale_0094

![kujiale_0094 几何支撑面语义台账](/mnt/data2/yangfeihong/auto_open_sandboxes/support_semantics_ledger_20261126/geometric_pages/kujiale_0094.png)

### kujiale_0198

![kujiale_0198 几何支撑面语义台账](/mnt/data2/yangfeihong/auto_open_sandboxes/support_semantics_ledger_20261126/geometric_pages/kujiale_0198.png)

### kujiale_0226

![kujiale_0226 几何支撑面语义台账](/mnt/data2/yangfeihong/auto_open_sandboxes/support_semantics_ledger_20261126/geometric_pages/kujiale_0226.png)

### 最终PDF第262页：kujiale_0295

![最终PDF末页抽查](/mnt/data2/yangfeihong/auto_open_sandboxes/support_semantics_ledger_20261126/final_page_262.png)
