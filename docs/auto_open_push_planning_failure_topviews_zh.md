# 本轮推门11条推板规划失败：原因与碰撞体俯视图

数据源：2026-11-05最新400 seed实验中的推门200条，严格通过153条。本页只分析其中11条`MOVE_TO_PANEL_STANDOFF:panel_contact_inverse_mapping_failed`，不复用上一轮图像。原始记录已包含50cm选点范围及尖端点2cm前进目标限制。

## 结论

**11条都因路径起点的机械臂包围盒离门板平面不足3mm，导致所有尝试的到位路径被拒绝。不是单纯增加选点数量就能解决。** 每条原始诊断中`rejected_initial_panel == candidates_checked`，尝试路径数588–820，包含不同到位方式及回退，不等于独立接触点数量。

**2cm目标限制没有保证机器狗在2cm处实际停住。** 离线逐帧恢复实际尖端点后发现：11条在首次尖端净空小于2cm时，下发的向门速度均为0，但实际向门速度仍约7.1–24.0cm/s；此后底盘又向门移动约1.18–1.93cm，机身姿态和机械臂跟踪状态也继续变化。原始站位阶段仍允许到位稳定后切换，没有再次以实际尖端净空≥2cm作为切换条件。下一阶段检查起点，就发现间隙不足。

这里没有将所有速度变化都归为刚体惯性：四足行走跟踪、减速和机身俯仰都会影响实际停止位置。证据直接表明“已发零前进速度”和“实际已停止”不是同一时刻。当前只限制几何目标，没有利用当前实际前进速度计算提前减速所需距离。

此外，**4条实际工具碰撞网格对门板平面的净空仍≥3mm，但合并包围盒不足3mm**（1768、1857、1865、1871），说明保守包围盒也贡献了拒绝。这与其余样本的实际净空不足需要区分，不能把全部11条都解释成已经物理碰撞。

本次只分析并生成图像，未修改控制逻辑、阈值或验收。

## 11例总览

![本轮推门11例总览](../artifacts/auto_open_push_planning_failures_20261105/topviews/images/push_overview.png)

## 如何看图

- 左图为整体关系，右图放大起点门板间隙。所有坐标沿用世界X/Y方向，只减去本环境平移；门框平面为X=0。各子图等比例，各样本显示范围不同。
- 蓝色：机身/腿/背筐碰撞体；黄色：机械臂；红色：腕部及夹爪。完整夹爪网格包含碰撞Xform下的子Mesh。绿色为门板、灰色为门框/墙、棕色为把手；高于1.5m的门梁只画淡点线轮廓。
- 红色虚线：规划使用的机械臂分段包围盒；红点：包围盒最靠门板位置；红色点线：门板外3mm检查线。
- 橙色三角：前进距离检查选取的实际尖端点；橙色点线：门板外2cm线。图中同时标出该点的净空。
- 青色圆：40cm站位参考阈值；青色星号：站位参考末端目标；紫蓝圆：50cm选点范围和60cm执行范围；两个绿色圆：以前腿髋部参考点为中心的15.5cm包络。黑叉是夹爪坐标原点，不是指尖。
- 这是三维碰撞体的俯视投影，不同高度的投影重叠不直接等于碰撞。包围盒和平面检查也不能替代精确三维碰撞判定。

## 全部单例与数值

以下数值为规划失败前一帧的离线重建。尖端净空使用前进检查同一算法：点到有限门板中线段的水平距离减去门板半厚度；负值表示进入该几何包络。网格/包围盒净空沿门板法向相对平面测量，两种定义不混作同一个距离。

| Seed | 门轴 | 尖端净空(mm) | 工具网格至门板平面(mm) | 包围盒至门板平面(mm) | 到位路径尝试数 | 高清俯视图 |
|---|---|---:|---:|---:|---:|---|
| 1705 | 左 | 1.28 | 1.94 | -2.42 | 588 | [打开整体及放大图](../artifacts/auto_open_push_planning_failures_20261105/topviews/images/push_seed1705.png) |
| 1757 | 右 | -2.69 | -0.26 | -4.11 | 644 | [打开整体及放大图](../artifacts/auto_open_push_planning_failures_20261105/topviews/images/push_seed1757.png) |
| 1768 | 左 | 9.83 | 6.06 | 0.36 | 820 | [打开整体及放大图](../artifacts/auto_open_push_planning_failures_20261105/topviews/images/push_seed1768.png) |
| 1792 | 右 | -4.73 | -0.28 | -2.26 | 740 | [打开整体及放大图](../artifacts/auto_open_push_planning_failures_20261105/topviews/images/push_seed1792.png) |
| 1823 | 左 | 0.99 | 1.56 | -2.60 | 652 | [打开整体及放大图](../artifacts/auto_open_push_planning_failures_20261105/topviews/images/push_seed1823.png) |
| 1833 | 右 | 0.19 | 2.53 | -1.09 | 720 | [打开整体及放大图](../artifacts/auto_open_push_planning_failures_20261105/topviews/images/push_seed1833.png) |
| 1857 | 左 | 9.75 | 6.78 | 0.43 | 724 | [打开整体及放大图](../artifacts/auto_open_push_planning_failures_20261105/topviews/images/push_seed1857.png) |
| 1860 | 左 | 1.47 | 2.62 | -0.67 | 536 | [打开整体及放大图](../artifacts/auto_open_push_planning_failures_20261105/topviews/images/push_seed1860.png) |
| 1865 | 右 | 3.48 | 5.57 | 1.96 | 748 | [打开整体及放大图](../artifacts/auto_open_push_planning_failures_20261105/topviews/images/push_seed1865.png) |
| 1871 | 右 | -0.33 | 3.23 | 0.78 | 820 | [打开整体及放大图](../artifacts/auto_open_push_planning_failures_20261105/topviews/images/push_seed1871.png) |
| 1881 | 左 | 1.43 | 2.95 | 0.89 | 708 | [打开整体及放大图](../artifacts/auto_open_push_planning_failures_20261105/topviews/images/push_seed1881.png) |

### 1757：完整夹爪已非常靠近门板

![1757俯视图](../artifacts/auto_open_push_planning_failures_20261105/topviews/images/push_seed1757.png)

### 1768：实际网格仍有间隙，保守包围盒不通过

实际工具网格沿法向距门板平面约6.06mm，合并包围盒仅0.36mm；尖端点净空约9.83mm，也低于前进阶段希望保留的20mm。

![1768俯视图](../artifacts/auto_open_push_planning_failures_20261105/topviews/images/push_seed1768.png)

## 停止过程：命令为0时，实际机器狗仍在前进

![尖端间隙与实际减速过程](../artifacts/auto_open_push_planning_failures_20261105/topviews/images/tip_stopping_timeline.png)

| Seed | 首次净空<20mm时实际前进速度(cm/s) | 当时下发前进速度(cm/s) | 此后底盘继续向门前进(cm) | 距站位结束剩余时间(s) |
|---|---:|---:|---:|---:|
| 1705 | 13.66 | -0.00 | 1.75 | 0.46 |
| 1757 | 18.60 | -0.00 | 1.45 | 0.66 |
| 1768 | 20.21 | 0.00 | 1.36 | 0.62 |
| 1792 | 12.66 | 0.00 | 1.50 | 0.66 |
| 1823 | 7.13 | -0.00 | 1.24 | 0.56 |
| 1833 | 20.58 | -0.00 | 1.18 | 0.66 |
| 1857 | 22.98 | 0.00 | 1.63 | 0.64 |
| 1860 | 19.53 | -0.00 | 1.93 | 0.62 |
| 1865 | 23.97 | -0.00 | 1.18 | 0.62 |
| 1871 | 21.01 | 0.00 | 1.61 | 0.66 |
| 1881 | 11.02 | -0.00 | 1.62 | 0.68 |

底盘前进量沿当前推门的世界−X方向计算；尖端净空的变化还包含底盘横移、俯仰和机械臂实际跟踪变化，不能简单等同于这一前进量。所有样本进入首次站位时尖端净空约43–56cm，问题出现在接近门板的末段，不是站位阶段刚开始就没有空间。

## 后续应针对哪里处理

优先检查接近门板时的减速/停止距离，以及站位结束时是否再次核验实际尖端间隙。对网格净空仍≥3mm的4例，还需评估将整段腕部和固定夹爪合并成一个盒子的保守程度。上述方向尚未实施，本页不将它们写成已经验证的修复。

## 来源与复算脚本

- [本轮200条推门严格验收报告](../datasets/auto_open/canonical/auto_open_v1_seeds1700-1899_canonical_no_camera_20261105T121916/acceptance_report.json)
- [原始路径拒绝诊断、尖端/网格/包围盒逐例计算](../artifacts/auto_open_push_planning_failures_20261105/geometry_analysis.json)
- [逐帧尖端间隙、下发命令与实际速度](../artifacts/auto_open_push_planning_failures_20261105/tip_timeline.json)
- [绘图帧号与图像清单](../artifacts/auto_open_push_planning_failures_20261105/topviews/manifest.json)
- [几何分析脚本](../artifacts/auto_open_push_planning_failures_20261105/analyze_geometry.py)
- [绘图脚本](../artifacts/auto_open_push_planning_failures_20261105/topviews/render.py)
- [本轮400 seed报告](auto_open_canonical_400_clearance_validation_zh.md)

代码只读取数据、执行FK和几何计算；未启动仿真器、未推进物理、未运行新控制轨迹。全部生成图片在Git忽略的`artifacts/auto_open_push_planning_failures_20261105/topviews/images/`。
