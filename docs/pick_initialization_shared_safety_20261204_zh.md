# 抓取与开门共用初始化安全筛选（2026-12-04）

已从抓取初始化移除固定净空方框，并将开门使用的整机姿态安全筛选提取到共享层。真实场景初始化复核：外部抓取seed0–49为43/50通过；此前保留方框的同类别跨区域、1m下限版本为40/50。新增通过seed25、31、42，原来通过的seed全部保留。筐内抓取另抽查seed0–3，4/4通过。

## 共享边界

共享实现位于 [`robot_control/initialization_safety.py`](../gr00t/rl/robot_control/initialization_safety.py)：

- 根据关节姿态计算各部件三维碰撞包围盒，随机器狗位置与朝向变换；按场景提供的碰撞查询接口检查整机。
- 初始化余量统一使用开门原有标准：水平10mm、竖直5mm。抓取原来的整机水平50mm、竖直25mm余量已替换，目标物碰撞检查同步使用共享初始化余量。
- 地面穿透检查由共享函数在提供地面与非足端标记时执行，保留抓取原有非足端不可穿地的要求。
- 缓存并复用不外扩的地图线段相交查询，检查完整线段覆盖的障碍格，包括对角格。

开门的半圆候选生成、朝向/视野、门侧限制以及门本体碰撞检查仍由开门适配层处理。抓取的六类语义、物体支撑、相机视野、起点/站位生成和目标物碰撞检查仍由抓取适配层处理。共享的是安全几何判据，候选生成仍按任务需要执行。

## 从抓取中删除的旧机制

删除 `clearance_mask()` 方形腐蚀函数以及 `spawn_clearance_m`、`station_clearance_m` 两个方框参数。出生点不再要求1.10m见方的地面，站位和路径不再要求0.96m见方的地面。

`Occupancy` 仅提供未膨胀的受支撑空闲地面与点查询；安全性交给共享整机三维检查。初筛诊断名改为 `spawn_center_on_free_floor` 和 `approach_centerline_clear`，避免继续把点/线判定称为整机净空。

原来沿起点到站位取40个点、逐点套方框的通道筛选，改为开门同款完整线段检查。抓取适配层传入起点到靠近站位，开门适配层传入起点到门中心。该检查只判断线段是否穿过投影障碍；后续在线规划仍负责整机沿行走路线的安全性。

筐内单独抓取同样移除方框限制，并在选出出生姿态前，使用本轮实际随机化关节姿态调用共享整机安全检查，避免移除方框后缺少整机几何筛选。

## 验证

相关测试 **99通过、3跳过**，包括：开门随机化/房间筛选、实际关节FK、抓取整机出生检查、场景地图、初始化姿态对批次划分不变性、取放初始化输入。新增用例验证：长条机身贴墙时转向会改变通过与否；障碍高度不同会改变通过与否；水平10mm/竖直5mm余量有效；非足端穿地被拒绝。

旧测试中的固定碰撞体数量断言随资产变化失效，改为核对当前USD启用的碰撞体；与旧方框行为绑定的测试也已更新。

真实资产验证只运行初始化准备，没有启动物理仿真或抓取动作，不能将以下数字解释为抓取成功率。

| 初始化配置 | 外部seed0–49通过 |
| --- | ---: |
| 单一区域、1.5m下限、方框初筛 | 13/50 |
| 类别内跨区域、1.5m下限、方框初筛 | 41/50 |
| 类别内跨区域、1m下限、方框初筛 | 40/50 |
| **当前工作区：类别内跨区域、1m下限、共享安全筛选** | **43/50** |

当前外部剩余未通过seed：1、15、35、36、45、47、49。seed35、36仍是物体完整支撑不通过；seed15有7对通过上游条件但整机检查后全部不通过。其他窗台seed在整机检查前已无有效候选，本次没有更改这些任务条件。

外部准备复核约80.66秒，筐内4seed约2.34秒，含资产/场景准备；均不是在线抓取耗时。

## 原始记录

- [外部逐seed和判据计数](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_init_category_wide_20261204T125536/shared_initialization_safety/preparation_result.json)
- [筐内4seed结果](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_init_category_wide_20261204T125536/shared_initialization_safety/basket_result.json)
- [初始化复核脚本](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_init_category_wide_20261204T125536/shared_initialization_safety/run_preparation.py)
- [运行命令](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_init_category_wide_20261204T125536/shared_initialization_safety/preparation_command.json)
- [测试输出](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_init_category_wide_20261204T125536/shared_initialization_safety/tests.log)

## 后续更新

首次采样、物理稳定后的姿态复核及失败重采样已进一步统一。参见[机器狗初始化统一报告](robot_initialization_unification_20261204_zh.md)。
