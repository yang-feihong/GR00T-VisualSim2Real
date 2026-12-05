# 机械臂碰撞体方案

共 **9个圆柱碰撞体**。

同一个关节只对应一个圆柱，由相邻link共用。参数只存一份、只挂载到一个刚体；两个link的展示引用同一个圆柱，不各自生成副本。

图中 **灰色为视觉mesh，橙色为方案碰撞体**；三列依次为XY、XZ、YZ正投影，单位mm。

## link00：主体圆柱

圆柱半径 **32.5mm**，从底部 **Z=0** 延伸到顶部 **Z=58.5mm**，中心为 **(0,0,29.25)mm**。保留主体直径，不扩大到安装法兰的外轮廓。

![link00主体圆柱](/mnt/data2/yangfeihong/collection_data/datasets/auto_open/analysis/arm_mixed_primitives_fit_20261203/link00_0_clean.png)

## link02：杆部与两端关节

两端关节和中部杆体均采用圆柱。杆部延伸至两侧关节轴线位置，两端均在关节圆柱内部搭接。远端与link03拼成的关节采用一个半径32.5mm、厚度约79.5mm的共享圆柱，覆盖两侧关节壳体。

![link02整体](/mnt/data2/yangfeihong/collection_data/datasets/auto_open/analysis/arm_mixed_primitives_fit_20261203/link02_union_clean.png)

### link02/link03共享关节

下面同时显示两侧视觉mesh；橙色为唯一的共享圆柱，挂载到link02。

![link02和link03共同关节](/mnt/data2/yangfeihong/collection_data/datasets/auto_open/analysis/arm_mixed_primitives_fit_20261203/shared_joint_clean.png)

## link03：两段杆体与端部关节

杆部沿XZ弯折分成斜段和直段，各用一个沿杆方向的圆柱。斜段靠近近端关节的一端止于关节圆柱外缘，保留0.5mm几何间隔，不覆盖关节。近端关节由link02/link03共享圆柱负责；远端关节由link03/link04共享圆柱负责。杆体不重复包住关节。

![link03整体](/mnt/data2/yangfeihong/collection_data/datasets/auto_open/analysis/arm_mixed_primitives_fit_20261203/link03_union_clean.png)

### 斜段

圆柱沿杆部三维中心线设置，在link03坐标系中，XY投影与X轴夹角约20.1°，XZ投影与X轴夹角约31.6°。

![link03斜杆](/mnt/data2/yangfeihong/collection_data/datasets/auto_open/analysis/arm_mixed_primitives_fit_20261203/link03_0a_clean.png)

### 直段

![link03直杆](/mnt/data2/yangfeihong/collection_data/datasets/auto_open/analysis/arm_mixed_primitives_fit_20261203/link03_0b_clean.png)

## link04：两个相互垂直的共享关节圆柱

link04两端分别属于两个关节：

| 关节 | 轴线（link04坐标系） | 半径 | 厚度 | 唯一挂载刚体 |
|---|---|---:|---:|---|
| link03/link04 | Y轴，穿过(0,0,0)mm | 32.50mm | 76.00mm | link03 |
| link04/link05 | Z轴，穿过(70,0,0)mm | 32.50mm | 76.00mm | link04 |

下图显示link04自身mesh和这两个共享圆柱。它们分别引用已有的link03/link04关节和link04/link05关节，没有额外再生成两个碰撞体。

![link04两个垂直圆柱](/mnt/data2/yangfeihong/collection_data/datasets/auto_open/analysis/arm_mixed_primitives_fit_20261203/link04_joints_clean.png)

### link03/link04：两侧合成一个圆柱

![link03和link04共享圆柱](/mnt/data2/yangfeihong/collection_data/datasets/auto_open/analysis/arm_mixed_primitives_fit_20261203/joint34_clean.png)

### link04/link05：两侧合成一个圆柱

![link04和link05共享圆柱](/mnt/data2/yangfeihong/collection_data/datasets/auto_open/analysis/arm_mixed_primitives_fit_20261203/joint45_clean.png)

## link06：腕部圆柱

腕部用一个圆柱。固定夹爪和活动指爪继续使用各自的凸碰撞网格，不计入这里的9个基本体。

![link06腕部](/mnt/data2/yangfeihong/collection_data/datasets/auto_open/analysis/arm_mixed_primitives_fit_20261203/link06_0_clean.png)

## 参数表

中心坐标均在唯一挂载刚体的局部坐标系内。圆柱“高”为全轴向长度，方向随参数文件中的轴向和旋转矩阵保存。

| 部位 | 类型 | 尺寸（mm） | 中心(x,y,z)，mm | 唯一挂载刚体 |
|---|---|---|---|---|
| link00主体 | 圆柱 | 半径32.50，高58.50 | (0.00, 0.00, 29.25) | link00 |
| link02近端关节 | 圆柱 | 半径33.98，高104.37 | (-2.13, -0.05, 0.03) | link02 |
| link02杆部 | 圆柱 | 半径22.64，高347.87 | (-176.07, 0.96, -0.00) | link02 |
| link02/link03共享关节 | 圆柱 | 半径32.50，高79.48 | (-350.00, -0.04, 0.00) | link02 |
| link03斜杆 | 圆柱 | 半径24.53，高53.13 | (50.20, -8.12, 43.70) | link03 |
| link03直杆 | 圆柱 | 半径21.12，高120.91 | (134.54, -3.00, 57.00) | link03 |
| link03/link04共享关节 | 圆柱 | 半径32.50，高76.00 | (218.00, 1.50, 57.00) | link03 |
| link04/link05共享关节 | 圆柱 | 半径32.50，高76.00 | (70.00, 0.00, -0.50) | link04 |
| link06腕部 | 圆柱 | 半径32.17，高49.92 | (24.81, 0.04, 0.03) | link06 |

[完整参数与共享引用关系](/mnt/data2/yangfeihong/collection_data/datasets/auto_open/analysis/arm_mixed_primitives_fit_20261203/final_model.json)。

正式资产：URDF 使用 cylinder，USD 使用原生 UsdGeom.Cylinder，共9个；夹爪49个精细凸网格保持不变。规划读取器直接按圆柱解析几何计算避障。

验证：主入口和两个安装方向均完整读取9个圆柱与49个夹爪网格；25项圆柱避障与预设规划 CPU/GPU 回归通过；PhysX 逐个重叠查询确认9个圆柱均已创建。
