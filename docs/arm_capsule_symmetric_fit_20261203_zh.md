# 机械臂全部8个胶囊体：固定数量的双向几何拟合

> 后续已比较圆柱、球、长方体和胶囊，见[混合基本体报告](arm_mixed_primitives_fit_20261203_zh.md)。本页保留为仅胶囊方案的历史对照。

日期：2026-12-03。对象为当前主链路使用的 `gr00t/rl/data/robots/b2z1_lab30/b2z1.usd`。

## 结论

确认共有 **8个启用的胶囊体**：link00×1、link02×3、link03×2、link04×1、link06×1。link01、link05没有自己的胶囊体。link06另有25块固定夹爪凸碰撞体，gripperMover另有24块活动指爪凸碰撞体，均不属于本报告的8个，也没有调整。

本次在临时区重新拟合，**允许漏包和多包，以双向表面误差为目标，不再要求维持原来的覆盖区域**。所有8个胶囊体采用相同规则：数量、所属刚体和轴向不变，只调整中心、半径和直段长度。当前得到的5组独立采样误差均降低；但这是有界的初步拟合，并非最优解证明，也未修改正式机器人资产。

link04的直段由73mm缩到接近0，半径32.5→40.62mm，整体由长胶囊变成近球形。这是允许漏包后的拟合结果：两端明显收回，同时径向略增，并不是所有方向都变小。单个胶囊体拟合带侧臂和凹槽的link04仍有约13.4mm的双向RMS误差，不应称作精确贴合。

## 方法与读图

蓝色点：从视觉mesh表面按面积均匀采样。红色线：原胶囊体。绿色线：拟合胶囊体。每张图依次为所属link局部坐标系下的XY、XZ、YZ正投影，长度单位mm。各个胶囊体单独显示，背景为该link的完整目标视觉表面；link02、link03是多个胶囊体共同拟合整段mesh，不能把某一个胶囊未覆盖的背景都算作它自己的漏包。

link06只拟合 `z1_Link06` 腕部视觉mesh；`z1_GripperStator` 已由原有25块凸碰撞体表示，不让腕部胶囊再次把整只夹爪包住。其余link使用各自全部视觉mesh。不存在按seed或开门案例挑选目标的步骤。

目标函数对“视觉表面到胶囊模型”和“胶囊外表面到视觉模型”两个方向的均方误差给予相同权重；胶囊方向按表面积加权，交叠处的内部胶囊表面排除。胶囊并集用各胶囊有符号距离的最小值近似；它在交叠内部不等于精确的并集边界距离，因此下表是同一算法下可比较的几何近似指标，不是严格Hausdorff距离或碰撞误差上界。

每个中心坐标允许相对原位置移动±15mm；半径允许为原值的0.5–1.25倍；直段长度允许约0–1.10倍。轴向固定。采用两组确定性初值的有界最小二乘，微弱中心位移正则项只用于减少等价解漂移。数值下限是直段0.001mm，表中显示“≈0”时仍保留Capsule类型，形状近似球体。

拟合每组使用6500个视觉表面点和每胶囊3200个固定积分点。复核另外使用每组40000个视觉点、每胶囊14000个表面点，两端采样均与拟合不同；到视觉表面的距离使用另一批200000个视觉参考点的最近邻近似。因此仍有采样离散误差，不声称毫米级严格验收，也不声称所有视觉表面都已被包住。

## 独立采样结果

单位mm。双向RMS为两个方向均方误差平均后开方；多胶囊link按并集共同评估。

| link | 胶囊数 | 原双向RMS | 拟合双向RMS | 降低 | 原视觉→模型RMS | 拟合视觉→模型RMS | 原模型→视觉RMS | 拟合模型→视觉RMS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| link00 | 1 | 11.76 | 8.73 | 25.8% | 14.78 | 10.71 | 7.64 | 6.13 |
| link02 | 3 | 13.57 | 6.39 | 52.9% | 7.85 | 5.93 | 17.51 | 6.81 |
| link03 | 2 | 32.03 | 21.43 | 33.1% | 44.25 | 28.68 | 9.66 | 9.79 |
| link04 | 1 | 19.36 | 13.39 | 30.8% | 19.30 | 17.29 | 19.41 | 7.74 |
| link06 | 1 | 11.77 | 3.15 | 73.3% | 8.79 | 3.37 | 14.13 | 2.91 |

这些结果说明“固定数量、只调位置和尺寸”有实际改善空间。link03仍是拟合最差的一组，误差约21.4mm；当前中心平移、半径及长度的部分参数已达到边界，不能把这一组称为已经足够贴合。指标改善也不意味着所有位置误差都同时改善。

## 全部参数总表

`h`指两端半球中心之间的直段长度；总长为 `h+2r`，不应把USD的height当成胶囊总长。中心和位移均在所属link局部坐标系内，不是世界坐标。

| 胶囊 | 半径r：原→新 | 直段h：原→新 | 总长：原→新 | 中心位移Δ(x,y,z) |
|---|---:|---:|---:|---|
| link00 / 0 | 32.50 → 40.62 | 30.00 → ≈0 | 95.00 → 81.25 | (-4.34, 0.35, -1.55) |
| link02 / 0 | 20.00 → 25.00 | 102.00 → 75.78 | 142.00 → 125.78 | (1.37, 0.07, 0.00) |
| link02 / 1 | 22.50 → 23.27 | 235.00 → 240.05 | 280.00 → 286.59 | (-1.06, 1.04, -0.05) |
| link02 / 2 | 32.50 → 28.20 | 51.00 → ≈0 | 116.00 → 56.40 | (8.62, 15.00, -0.00) |
| link03 / 0 | 20.00 → 25.00 | 116.00 → 127.60 | 156.00 → 177.60 | (-15.00, -4.32, -15.00) |
| link03 / 1 | 32.50 → 34.73 | 59.00 → 22.18 | 124.00 → 91.64 | (-9.69, -5.81, 1.75) |
| link04 / 0 | 32.50 → 40.62 | 73.00 → ≈0 | 138.00 → 81.25 | (8.34, 6.10, -6.08) |
| link06 / 0 | 32.50 → 33.77 | 51.00 → ≈0 | 116.00 → 67.54 | (-1.02, 0.06, -0.01) |

## 1. link00 / 胶囊0

USD路径：`/b2_description/link00/collisions/mesh_0/capsule`。固定轴向：`(0.00, 0.00, 1.00)`。

- 原中心：(0.00, 0.00, 25.50) mm。
- 拟合中心：(-4.34, 0.35, 23.95) mm。
- 原半径／直段／总长：32.50／30.00／95.00 mm。
- 拟合半径／直段／总长：40.62／0.001／81.25 mm。

直段接近零、半径增大，变为近球形。原半径上限被触及；视觉底座的法兰外形不能靠一个胶囊完整复现。

![link00胶囊0原始与拟合三视图](/mnt/data2/yangfeihong/collection_data/datasets/auto_open/analysis/arm_capsule_symmetric_fit_20261203/previous_workspace_assets/link00_capsule_0.png)

## 2. link02 / 胶囊0

USD路径：`/b2_description/link02/collisions/mesh_0/capsule`。固定轴向：`(0.00, -1.00, -0.00)`。

- 原中心：(0.00, 0.00, -0.00) mm。
- 拟合中心：(1.37, 0.07, -0.00) mm。
- 原半径／直段／总长：20.00／102.00／142.00 mm。
- 拟合半径／直段／总长：25.00／75.784／125.78 mm。

关节端胶囊缩短、半径增大；半径触及本次微调上限。应与同link另外两个胶囊共同看待。

![link02胶囊0原始与拟合三视图](/mnt/data2/yangfeihong/collection_data/datasets/auto_open/analysis/arm_capsule_symmetric_fit_20261203/previous_workspace_assets/link02_capsule_0.png)

## 3. link02 / 胶囊1

USD路径：`/b2_description/link02/collisions/mesh_1/capsule`。固定轴向：`(1.00, 0.00, -0.00)`。

- 原中心：(-162.50, 0.00, -0.00) mm。
- 拟合中心：(-163.56, 1.04, -0.05) mm。
- 原半径／直段／总长：22.50／235.00／280.00 mm。
- 拟合半径／直段／总长：23.27／240.047／286.59 mm。

长杆胶囊保留长直段，中心和半径小幅调整；它没有被一律缩短。

![link02胶囊1原始与拟合三视图](/mnt/data2/yangfeihong/collection_data/datasets/auto_open/analysis/arm_capsule_symmetric_fit_20261203/previous_workspace_assets/link02_capsule_1.png)

## 4. link02 / 胶囊2

USD路径：`/b2_description/link02/collisions/mesh_2/capsule`。固定轴向：`(0.00, -1.00, -0.00)`。

- 原中心：(-350.00, 0.00, -0.00) mm。
- 拟合中心：(-341.38, 15.00, -0.00) mm。
- 原半径／直段／总长：32.50／51.00／116.00 mm。
- 拟合半径／直段／总长：28.20／0.003／56.40 mm。

末端胶囊变为近球形并向视觉关节偏移，局部y位移达到15mm边界。

![link02胶囊2原始与拟合三视图](/mnt/data2/yangfeihong/collection_data/datasets/auto_open/analysis/arm_capsule_symmetric_fit_20261203/previous_workspace_assets/link02_capsule_2.png)

## 5. link03 / 胶囊0

USD路径：`/b2_description/link03/collisions/mesh_0/capsule`。固定轴向：`(1.00, 0.00, -0.00)`。

- 原中心：(128.00, 0.00, 55.00) mm。
- 拟合中心：(113.00, -4.32, 40.00) mm。
- 原半径／直段／总长：20.00／116.00／156.00 mm。
- 拟合半径／直段／总长：25.00／127.600／177.60 mm。

半径、直段长度、x/z平移触及本次边界。说明该部位在固定轴向与微调范围下仍存在明显拟合困难，不能仅因总指标降低便直接推荐落地。

![link03胶囊0原始与拟合三视图](/mnt/data2/yangfeihong/collection_data/datasets/auto_open/analysis/arm_capsule_symmetric_fit_20261203/previous_workspace_assets/link03_capsule_0.png)

## 6. link03 / 胶囊1

USD路径：`/b2_description/link03/collisions/mesh_1/capsule`。固定轴向：`(1.00, 0.00, -0.00)`。

- 原中心：(220.50, 0.00, 55.00) mm。
- 拟合中心：(210.81, -5.81, 56.75) mm。
- 原半径／直段／总长：32.50／59.00／124.00 mm。
- 拟合半径／直段／总长：34.73／22.182／91.64 mm。

缩短直段并略增半径，收回长轴端部；本link的整体残余误差仍较大。

![link03胶囊1原始与拟合三视图](/mnt/data2/yangfeihong/collection_data/datasets/auto_open/analysis/arm_capsule_symmetric_fit_20261203/previous_workspace_assets/link03_capsule_1.png)

## 7. link04 / 胶囊0

USD路径：`/b2_description/link04/collisions/mesh_0/capsule`。固定轴向：`(0.00, -1.00, -0.00)`。

- 原中心：(47.20, -0.00, 0.00) mm。
- 拟合中心：(55.54, 6.10, -6.08) mm。
- 原半径／直段／总长：32.50／73.00／138.00 mm。
- 拟合半径／直段／总长：40.62／0.001／81.25 mm。

长胶囊变为近球形，半径达到本次上限。减少侧向长端外凸，同时增大径向外形；与之前“限制新增漏包”的长胶囊方案不同。

![link04胶囊0原始与拟合三视图](/mnt/data2/yangfeihong/collection_data/datasets/auto_open/analysis/arm_capsule_symmetric_fit_20261203/previous_workspace_assets/link04_capsule_0.png)

## 8. link06 / 胶囊0

USD路径：`/b2_description/link06/collisions/mesh_0/capsule`。固定轴向：`(1.00, 0.00, -0.00)`。

- 原中心：(25.50, 0.00, 0.00) mm。
- 拟合中心：(24.48, 0.06, -0.01) mm。
- 原半径／直段／总长：32.50／51.00／116.00 mm。
- 拟合半径／直段／总长：33.77／0.001／67.54 mm。

腕部短胶囊变为近球形，中心只小幅移动。这里只显示腕部视觉，固定夹爪碰撞网格保持原样。

![link06胶囊0原始与拟合三视图](/mnt/data2/yangfeihong/collection_data/datasets/auto_open/analysis/arm_capsule_symmetric_fit_20261203/previous_workspace_assets/link06_capsule_0.png)

## 使用判断与证据

这批参数适合用于审阅胶囊拟合方向。link02、link06的改善尤其明显；link04明显减轻长轴外凸，但仍留有可见的多包和漏包。link00、link03、link04等部分参数已触及搜索边界，可继续在相同胶囊表达内考察邻近参数，而不能据此声称胶囊表达的能力已经达到极限。

本次没有写入正式USD、没有改变接触偏移、没有启动闭环实验。10mm contact offset没有计入这里的胶囊几何，也不是此次拟合变量。表面拟合改善不能替代动态接触和关节运动下的验证，尤其需要留意胶囊重叠处及关节连接处的漏包。

- [全部8个胶囊的精确参数与拟合期指标](/mnt/data2/yangfeihong/collection_data/datasets/auto_open/analysis/arm_capsule_symmetric_fit_20261203/previous_workspace_assets/fit_results.json)
- [独立双向采样复核](/mnt/data2/yangfeihong/collection_data/datasets/auto_open/analysis/arm_capsule_symmetric_fit_20261203/previous_workspace_assets/independent_validation.json)
- [源码资产哈希、范围、拟合设置](/mnt/data2/yangfeihong/collection_data/datasets/auto_open/analysis/arm_capsule_symmetric_fit_20261203/previous_workspace_assets/fit_context.json)

临时计算目录：`/mnt/data2/yangfeihong/auto_open_sandboxes/arm_capsule_symmetric_fit_20261203`。其中 `fit.py`、`validate.py`、`geometry_helpers.py` 是实际计算脚本，`run.log`、`validation.log` 为运行记录。全部计算为CPU离线几何拟合。
