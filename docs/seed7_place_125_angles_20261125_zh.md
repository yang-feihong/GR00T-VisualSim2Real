# seed7：125 个放置角度候选的夹爪碰撞体多视角图

使用 **2026-11-24 15:08:31 筐内取放 seed7、第2102帧**已经保存的夹持关系、夹爪与物体碰撞网格，调用当前工作区的角度候选生成函数，重新生成125个姿态。仅使用这一个 episode 的几何记录。这是当前候选算法的几何展示，没有重新进行物理采集。

## 三个方向怎么定义

|角度|俯放|侧放|采样值|
|---|---|---|---|
|α：主方向|绕世界竖直轴转动|绕世界竖直轴转动，改变夹爪轴向在水平面的朝向|0、+45°、−45°、+90°、−90°|
|β：横向轴|绕基准夹爪局部 Z 轴的水平投影的垂直方向转动|绕夹爪轴向水平投影的垂直方向转动|0、+10°、−10°、+20°、−20°|
|γ：另一个水平轴|绕基准夹爪局部 Z 轴的水平投影转动|绕基准夹爪轴向的水平投影转动|0、+10°、−10°、+20°、−20°|

“垂直方向”在上表中指水平面内转90°，不是世界竖直轴。基准姿态下夹爪局部 X 轴是夹爪轴向：俯放时朝下，侧放时水平。所有正角度均遵循右手定则。先组合 γ、β 两个小角度，再整体绕世界竖直轴旋转 α。零角度候选与基准姿态完全相同。

**5 × 5 × 5 = 125 个候选。** 编号 `25i + 5j + k`，三个索引按表中采样值的顺序排列。保持一次批量验证，硬约束与仅比较 middle preset 关节角差的软分延续上一版。代码中的三个角度诊断字段统一为 `placement_angles_deg=[α,β,γ]`。

## 图里画的是什么

- seed7 的这一放置阶段采用俯放，因此下方125个候选全部是俯放模式的候选。侧放的轴定义已接入同一函数，并通过独立及混合批量测试。
- 蓝色：规划开始时夹持开度下的真实夹爪碰撞体，包含腕端 `link06` 和活动指爪 `gripperMover`，共50个网格、40046个三角面。紫色：本 episode 抓取的睫毛膏纸盒碰撞体。橙色：指定桌面碰撞体。
- 每个候选都有斜视、俯视 XY、正视 XZ、侧视 YZ 四个视角，共500个视角。所有详图使用同一范围和比例，未绘制未经求解的整臂姿态。
- **C 是固定末端目标**，局部坐标 `(1.232064, −0.203413, 0.484062) m`；A 是原桌面目标投影。B 是保持当时夹持关系时的预测物体中心，会随夹爪旋转而移动。没有增加任何末端高度或位置偏移候选。
- 坐标为世界坐标减去房间原点 `(-1856,512,0) m`。斜视图中的 α、β、γ 箭头表示零角度时定义的参考旋转轴。
- “投影在支撑面内”只表示完整投影这一项硬约束通过，**不表示逆解、6mm净空或完整路径已经通过**。本图没有标注最终采用候选，也未模拟物体滑动或落放。

## 补充：所有硬约束及完整路径复核

对同一个 seed7 第2102帧状态，使用当前工作区代码在GPU上批量验算。静态房间恢复了76267个碰撞三角面，同时加入随机器人根位姿变换的筐和当时两个筐内其他物体；目标物作为夹持碰撞体计算，避免与自身重复碰撞。

**125个候选中，25个同时满足全部端点硬约束。这25个的完整路径也全部通过检查。** 这是保存状态上的被动规划验算，没有重新进行物理采集，不能据此保证释放后实际物理成功。

|按顺序叠加约束|剩余候选数|
|---|---:|
|全部角度候选|125|
|完整物体俯视投影位于指定支撑面内|30|
|同时满足末端位置误差≤4mm、姿态误差≤1e-4|25|
|关节不越限|25|
|夹持状态夹爪及物体净空≥6mm|25|
|张爪状态夹爪净空≥6mm|25|
|完整路径连通、时间参数化、沿途接触净空及全路径可达性检查|25|

如果逐项独立统计、每项都以125个为分母：位置误差51个通过，姿态误差43个通过，关节限位125个通过，夹持净空125个通过，张爪净空125个通过，完整投影30个通过。这些独立通过数不能相加。

全部硬约束和完整路径都通过的候选编号：`009, 019, 034, 040, 042, 044, 054, 059, 064, 072, 074, 081, 083, 090, 091, 093, 110, 111, 112, 114, 120, 121, 122, 123, 124`。

原先完整投影通过的30个里，候选 `100, 102, 104, 107, 109` 被逆解误差约束拦住。下方图片中的绿框仍仅表示投影通过，不能把这5个也视为全部硬约束通过。

[逐候选误差、净空与检查结果JSON](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/all_constraints.json) · [复核脚本](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/check_all_constraints.py)

## 完整投影检查与总览

此 seed7 旧位置的125个候选中，**30个**投影完整落在支撑面内，95个越界。GPU检查与独立多边形并集计算逐项一致。50环境 × 125候选（6250个）GPU批量检查也已完成，结果与单环境一致。77项相关测试通过。

|主方向 α|候选编号|完整投影通过数|
|---|---|---:|
|+0°|000–024|2/25|
|+45°|025–049|4/25|
|-45°|050–074|5/25|
|+90°|075–099|5/25|
|-90°|100–124|14/25|

[125页四视角PDF](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/seed7_125_angles_multiview.pdf) · [完整候选参数与投影结果JSON](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidates.json) · [候选坐标与四元数NPZ](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/poses.npz)

每张总览固定一个 α；行是 β、列是 γ，顺序均为 `0、+10、−10、+20、−20°`。总览从同一批详图的俯视视角裁取，保留蓝色夹爪碰撞体。绿框表示完整投影通过，红框表示投影越界。

### 主方向 α = +0°

![主方向+0度的25个夹爪角度候选俯视图](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/heading_0_top_grid.png)

### 主方向 α = +45°

![主方向+45度的25个夹爪角度候选俯视图](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/heading_1_top_grid.png)

### 主方向 α = -45°

![主方向-45度的25个夹爪角度候选俯视图](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/heading_2_top_grid.png)

### 主方向 α = +90°

![主方向+90度的25个夹爪角度候选俯视图](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/heading_3_top_grid.png)

### 主方向 α = -90°

![主方向-90度的25个夹爪角度候选俯视图](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/heading_4_top_grid.png)

## 逐候选四视角详图

### 主方向 α = +0°：候选 000–024

**候选 000：α=+0°，β=+0°，γ=+0°；投影越界。**

![候选000夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_000_multiview.png)

**候选 001：α=+0°，β=+0°，γ=+10°；投影越界。**

![候选001夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_001_multiview.png)

**候选 002：α=+0°，β=+0°，γ=-10°；投影越界。**

![候选002夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_002_multiview.png)

**候选 003：α=+0°，β=+0°，γ=+20°；投影越界。**

![候选003夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_003_multiview.png)

**候选 004：α=+0°，β=+0°，γ=-20°；投影越界。**

![候选004夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_004_multiview.png)

**候选 005：α=+0°，β=+10°，γ=+0°；投影越界。**

![候选005夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_005_multiview.png)

**候选 006：α=+0°，β=+10°，γ=+10°；投影越界。**

![候选006夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_006_multiview.png)

**候选 007：α=+0°，β=+10°，γ=-10°；投影越界。**

![候选007夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_007_multiview.png)

**候选 008：α=+0°，β=+10°，γ=+20°；投影越界。**

![候选008夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_008_multiview.png)

**候选 009：α=+0°，β=+10°，γ=-20°；完整投影通过。**

![候选009夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_009_multiview.png)

**候选 010：α=+0°，β=-10°，γ=+0°；投影越界。**

![候选010夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_010_multiview.png)

**候选 011：α=+0°，β=-10°，γ=+10°；投影越界。**

![候选011夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_011_multiview.png)

**候选 012：α=+0°，β=-10°，γ=-10°；投影越界。**

![候选012夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_012_multiview.png)

**候选 013：α=+0°，β=-10°，γ=+20°；投影越界。**

![候选013夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_013_multiview.png)

**候选 014：α=+0°，β=-10°，γ=-20°；投影越界。**

![候选014夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_014_multiview.png)

**候选 015：α=+0°，β=+20°，γ=+0°；投影越界。**

![候选015夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_015_multiview.png)

**候选 016：α=+0°，β=+20°，γ=+10°；投影越界。**

![候选016夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_016_multiview.png)

**候选 017：α=+0°，β=+20°，γ=-10°；投影越界。**

![候选017夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_017_multiview.png)

**候选 018：α=+0°，β=+20°，γ=+20°；投影越界。**

![候选018夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_018_multiview.png)

**候选 019：α=+0°，β=+20°，γ=-20°；完整投影通过。**

![候选019夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_019_multiview.png)

**候选 020：α=+0°，β=-20°，γ=+0°；投影越界。**

![候选020夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_020_multiview.png)

**候选 021：α=+0°，β=-20°，γ=+10°；投影越界。**

![候选021夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_021_multiview.png)

**候选 022：α=+0°，β=-20°，γ=-10°；投影越界。**

![候选022夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_022_multiview.png)

**候选 023：α=+0°，β=-20°，γ=+20°；投影越界。**

![候选023夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_023_multiview.png)

**候选 024：α=+0°，β=-20°，γ=-20°；投影越界。**

![候选024夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_024_multiview.png)

### 主方向 α = +45°：候选 025–049

**候选 025：α=+45°，β=+0°，γ=+0°；投影越界。**

![候选025夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_025_multiview.png)

**候选 026：α=+45°，β=+0°，γ=+10°；投影越界。**

![候选026夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_026_multiview.png)

**候选 027：α=+45°，β=+0°，γ=-10°；投影越界。**

![候选027夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_027_multiview.png)

**候选 028：α=+45°，β=+0°，γ=+20°；投影越界。**

![候选028夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_028_multiview.png)

**候选 029：α=+45°，β=+0°，γ=-20°；投影越界。**

![候选029夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_029_multiview.png)

**候选 030：α=+45°，β=+10°，γ=+0°；投影越界。**

![候选030夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_030_multiview.png)

**候选 031：α=+45°，β=+10°，γ=+10°；投影越界。**

![候选031夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_031_multiview.png)

**候选 032：α=+45°，β=+10°，γ=-10°；投影越界。**

![候选032夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_032_multiview.png)

**候选 033：α=+45°，β=+10°，γ=+20°；投影越界。**

![候选033夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_033_multiview.png)

**候选 034：α=+45°，β=+10°，γ=-20°；完整投影通过。**

![候选034夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_034_multiview.png)

**候选 035：α=+45°，β=-10°，γ=+0°；投影越界。**

![候选035夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_035_multiview.png)

**候选 036：α=+45°，β=-10°，γ=+10°；投影越界。**

![候选036夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_036_multiview.png)

**候选 037：α=+45°，β=-10°，γ=-10°；投影越界。**

![候选037夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_037_multiview.png)

**候选 038：α=+45°，β=-10°，γ=+20°；投影越界。**

![候选038夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_038_multiview.png)

**候选 039：α=+45°，β=-10°，γ=-20°；投影越界。**

![候选039夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_039_multiview.png)

**候选 040：α=+45°，β=+20°，γ=+0°；完整投影通过。**

![候选040夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_040_multiview.png)

**候选 041：α=+45°，β=+20°，γ=+10°；投影越界。**

![候选041夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_041_multiview.png)

**候选 042：α=+45°，β=+20°，γ=-10°；完整投影通过。**

![候选042夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_042_multiview.png)

**候选 043：α=+45°，β=+20°，γ=+20°；投影越界。**

![候选043夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_043_multiview.png)

**候选 044：α=+45°，β=+20°，γ=-20°；完整投影通过。**

![候选044夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_044_multiview.png)

**候选 045：α=+45°，β=-20°，γ=+0°；投影越界。**

![候选045夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_045_multiview.png)

**候选 046：α=+45°，β=-20°，γ=+10°；投影越界。**

![候选046夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_046_multiview.png)

**候选 047：α=+45°，β=-20°，γ=-10°；投影越界。**

![候选047夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_047_multiview.png)

**候选 048：α=+45°，β=-20°，γ=+20°；投影越界。**

![候选048夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_048_multiview.png)

**候选 049：α=+45°，β=-20°，γ=-20°；投影越界。**

![候选049夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_049_multiview.png)

### 主方向 α = -45°：候选 050–074

**候选 050：α=-45°，β=+0°，γ=+0°；投影越界。**

![候选050夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_050_multiview.png)

**候选 051：α=-45°，β=+0°，γ=+10°；投影越界。**

![候选051夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_051_multiview.png)

**候选 052：α=-45°，β=+0°，γ=-10°；投影越界。**

![候选052夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_052_multiview.png)

**候选 053：α=-45°，β=+0°，γ=+20°；投影越界。**

![候选053夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_053_multiview.png)

**候选 054：α=-45°，β=+0°，γ=-20°；完整投影通过。**

![候选054夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_054_multiview.png)

**候选 055：α=-45°，β=+10°，γ=+0°；投影越界。**

![候选055夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_055_multiview.png)

**候选 056：α=-45°，β=+10°，γ=+10°；投影越界。**

![候选056夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_056_multiview.png)

**候选 057：α=-45°，β=+10°，γ=-10°；投影越界。**

![候选057夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_057_multiview.png)

**候选 058：α=-45°，β=+10°，γ=+20°；投影越界。**

![候选058夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_058_multiview.png)

**候选 059：α=-45°，β=+10°，γ=-20°；完整投影通过。**

![候选059夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_059_multiview.png)

**候选 060：α=-45°，β=-10°，γ=+0°；投影越界。**

![候选060夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_060_multiview.png)

**候选 061：α=-45°，β=-10°，γ=+10°；投影越界。**

![候选061夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_061_multiview.png)

**候选 062：α=-45°，β=-10°，γ=-10°；投影越界。**

![候选062夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_062_multiview.png)

**候选 063：α=-45°，β=-10°，γ=+20°；投影越界。**

![候选063夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_063_multiview.png)

**候选 064：α=-45°，β=-10°，γ=-20°；完整投影通过。**

![候选064夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_064_multiview.png)

**候选 065：α=-45°，β=+20°，γ=+0°；投影越界。**

![候选065夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_065_multiview.png)

**候选 066：α=-45°，β=+20°，γ=+10°；投影越界。**

![候选066夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_066_multiview.png)

**候选 067：α=-45°，β=+20°，γ=-10°；投影越界。**

![候选067夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_067_multiview.png)

**候选 068：α=-45°，β=+20°，γ=+20°；投影越界。**

![候选068夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_068_multiview.png)

**候选 069：α=-45°，β=+20°，γ=-20°；投影越界。**

![候选069夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_069_multiview.png)

**候选 070：α=-45°，β=-20°，γ=+0°；投影越界。**

![候选070夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_070_multiview.png)

**候选 071：α=-45°，β=-20°，γ=+10°；投影越界。**

![候选071夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_071_multiview.png)

**候选 072：α=-45°，β=-20°，γ=-10°；完整投影通过。**

![候选072夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_072_multiview.png)

**候选 073：α=-45°，β=-20°，γ=+20°；投影越界。**

![候选073夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_073_multiview.png)

**候选 074：α=-45°，β=-20°，γ=-20°；完整投影通过。**

![候选074夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_074_multiview.png)

### 主方向 α = +90°：候选 075–099

**候选 075：α=+90°，β=+0°，γ=+0°；投影越界。**

![候选075夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_075_multiview.png)

**候选 076：α=+90°，β=+0°，γ=+10°；投影越界。**

![候选076夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_076_multiview.png)

**候选 077：α=+90°，β=+0°，γ=-10°；投影越界。**

![候选077夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_077_multiview.png)

**候选 078：α=+90°，β=+0°，γ=+20°；投影越界。**

![候选078夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_078_multiview.png)

**候选 079：α=+90°，β=+0°，γ=-20°；投影越界。**

![候选079夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_079_multiview.png)

**候选 080：α=+90°，β=+10°，γ=+0°；投影越界。**

![候选080夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_080_multiview.png)

**候选 081：α=+90°，β=+10°，γ=+10°；完整投影通过。**

![候选081夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_081_multiview.png)

**候选 082：α=+90°，β=+10°，γ=-10°；投影越界。**

![候选082夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_082_multiview.png)

**候选 083：α=+90°，β=+10°，γ=+20°；完整投影通过。**

![候选083夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_083_multiview.png)

**候选 084：α=+90°，β=+10°，γ=-20°；投影越界。**

![候选084夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_084_multiview.png)

**候选 085：α=+90°，β=-10°，γ=+0°；投影越界。**

![候选085夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_085_multiview.png)

**候选 086：α=+90°，β=-10°，γ=+10°；投影越界。**

![候选086夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_086_multiview.png)

**候选 087：α=+90°，β=-10°，γ=-10°；投影越界。**

![候选087夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_087_multiview.png)

**候选 088：α=+90°，β=-10°，γ=+20°；投影越界。**

![候选088夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_088_multiview.png)

**候选 089：α=+90°，β=-10°，γ=-20°；投影越界。**

![候选089夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_089_multiview.png)

**候选 090：α=+90°，β=+20°，γ=+0°；完整投影通过。**

![候选090夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_090_multiview.png)

**候选 091：α=+90°，β=+20°，γ=+10°；完整投影通过。**

![候选091夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_091_multiview.png)

**候选 092：α=+90°，β=+20°，γ=-10°；投影越界。**

![候选092夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_092_multiview.png)

**候选 093：α=+90°，β=+20°，γ=+20°；完整投影通过。**

![候选093夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_093_multiview.png)

**候选 094：α=+90°，β=+20°，γ=-20°；投影越界。**

![候选094夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_094_multiview.png)

**候选 095：α=+90°，β=-20°，γ=+0°；投影越界。**

![候选095夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_095_multiview.png)

**候选 096：α=+90°，β=-20°，γ=+10°；投影越界。**

![候选096夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_096_multiview.png)

**候选 097：α=+90°，β=-20°，γ=-10°；投影越界。**

![候选097夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_097_multiview.png)

**候选 098：α=+90°，β=-20°，γ=+20°；投影越界。**

![候选098夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_098_multiview.png)

**候选 099：α=+90°，β=-20°，γ=-20°；投影越界。**

![候选099夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_099_multiview.png)

### 主方向 α = -90°：候选 100–124

**候选 100：α=-90°，β=+0°，γ=+0°；完整投影通过。**

![候选100夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_100_multiview.png)

**候选 101：α=-90°，β=+0°，γ=+10°；投影越界。**

![候选101夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_101_multiview.png)

**候选 102：α=-90°，β=+0°，γ=-10°；完整投影通过。**

![候选102夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_102_multiview.png)

**候选 103：α=-90°，β=+0°，γ=+20°；投影越界。**

![候选103夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_103_multiview.png)

**候选 104：α=-90°，β=+0°，γ=-20°；完整投影通过。**

![候选104夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_104_multiview.png)

**候选 105：α=-90°，β=+10°，γ=+0°；投影越界。**

![候选105夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_105_multiview.png)

**候选 106：α=-90°，β=+10°，γ=+10°；投影越界。**

![候选106夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_106_multiview.png)

**候选 107：α=-90°，β=+10°，γ=-10°；完整投影通过。**

![候选107夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_107_multiview.png)

**候选 108：α=-90°，β=+10°，γ=+20°；投影越界。**

![候选108夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_108_multiview.png)

**候选 109：α=-90°，β=+10°，γ=-20°；完整投影通过。**

![候选109夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_109_multiview.png)

**候选 110：α=-90°，β=-10°，γ=+0°；完整投影通过。**

![候选110夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_110_multiview.png)

**候选 111：α=-90°，β=-10°，γ=+10°；完整投影通过。**

![候选111夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_111_multiview.png)

**候选 112：α=-90°，β=-10°，γ=-10°；完整投影通过。**

![候选112夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_112_multiview.png)

**候选 113：α=-90°，β=-10°，γ=+20°；投影越界。**

![候选113夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_113_multiview.png)

**候选 114：α=-90°，β=-10°，γ=-20°；完整投影通过。**

![候选114夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_114_multiview.png)

**候选 115：α=-90°，β=+20°，γ=+0°；投影越界。**

![候选115夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_115_multiview.png)

**候选 116：α=-90°，β=+20°，γ=+10°；投影越界。**

![候选116夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_116_multiview.png)

**候选 117：α=-90°，β=+20°，γ=-10°；投影越界。**

![候选117夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_117_multiview.png)

**候选 118：α=-90°，β=+20°，γ=+20°；投影越界。**

![候选118夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_118_multiview.png)

**候选 119：α=-90°，β=+20°，γ=-20°；投影越界。**

![候选119夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_119_multiview.png)

**候选 120：α=-90°，β=-20°，γ=+0°；完整投影通过。**

![候选120夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_120_multiview.png)

**候选 121：α=-90°，β=-20°，γ=+10°；完整投影通过。**

![候选121夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_121_multiview.png)

**候选 122：α=-90°，β=-20°，γ=-10°；完整投影通过。**

![候选122夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_122_multiview.png)

**候选 123：α=-90°，β=-20°，γ=+20°；完整投影通过。**

![候选123夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_123_multiview.png)

**候选 124：α=-90°，β=-20°，γ=-20°；完整投影通过。**

![候选124夹爪、物体与桌面碰撞体四视角](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/angles125/candidate_124_multiview.png)
