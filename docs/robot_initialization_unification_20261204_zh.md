# 机器狗初始化采样、避障与稳定逻辑统一（2026-12-04）

当前工作区将机器狗初始化的通用计算集中到共享层。任务适配层提供范围、朝向约束、场景障碍和物体布局；首次采样与重采样均通过共享几何筛选。默认物理稳定预算统一为每轮300控制步、最多4轮（首次加3次重试），通过共享策略对象配置。

## 共享实现

| 模块 | 职责 |
| --- | --- |
| `robot_control/initialization_sampling.py` | 随机数、半径区间/地图点/朝向采样、批量安全筛选、有效候选选择、分批拒绝采样、失败候选身份排除 |
| `robot_control/initialization_safety.py` | 初始关节姿态下整机碰撞体变换；实测关节与完整根姿态的三维复核；地面检查；接触阈值；地图线段查询 |
| `robot_control/initial_stability.py` | 共用稳定窗口与连续帧条件；默认预算；开门启动使用的稳定—碰撞复核—失败重试驱动 |

开门的半圆范围、外部抓取/取放的目标周围范围、筐内单独抓取的可用地图点，是适配层输入。机器狗位置的通用采样和筛选过程由共享函数执行。抓取的对象稳定、支撑实例检查和筐内布局仍由对象准入流程管理；该流程使用相同的机器人稳定判据、姿态碰撞复核和默认机器人初始化预算。

## 实际行为变化

1. 外部抓取物理准入重采样，补齐 `SpawnCollision.filter_candidates()`；重采样干扰物也传入同一个机器人碰撞检查器。不能再选出未经整机检查的新位置。
2. 开门不再对场景内开门跳过稳定后复核；独立门和场景门都按实测关节及根姿态检查，包括roll/pitch、环境原点和非足端接触。
3. 开门的稳定超时与碰撞失败都进入有限重采样；不再只有独立门稳定后的碰撞失败才重试。
4. 场景内开门重试排除已经失败的候选，避免相同seed重复返回同一个坏位置。新候选仍须通过全部安全条件。
5. 筐内抓取/取放如果机器狗自身不稳定、碰撞或异常接触，也重新采样机器人位置。筐内取放围绕原外部放置目标采样，不改变目的地；筐内单独抓取在原场景可用地图范围内采样。之后在新机身坐标系下重新生成筐内布局。
6. 如果机器狗已经稳定且安全，只是筐内物体布局失败，则保留机器狗，重采样物体布局；不会为此移动已合格的机器狗。

固定净空方框未恢复。共享初始化余量为水平10mm、竖直5mm，异常非足端接触阈值20N。独立门的首次候选筛选也使用共享整机检查及余量。

## 稳定判据及预算

所有链路使用 `InitialRobotStability`：基座线速度<0.05m/s、角速度<0.05rad/s；末端15帧窗口的位置跨度≤5mm、姿态跨度≤0.003rad；上述条件还须满足连续10帧要求。

默认策略 `INITIALIZATION_POLICY`：每轮最多300控制步、最多4轮。开门此前每轮200步，抓取此前尝试上限16轮，本次按同一默认策略收敛；接口仍允许显式配置预算。抓取保留最多8次检查的总检查预算，用于对象准入及批次最终复核，不绕过机器人安全判据。

预算耗尽明确返回初始化失败；没有将旧的通过结果用于当前已改变的实际姿态，也没有以稳定超时作为放行条件。

## 验证结果与范围

相关测试 **102通过、3跳过**，覆盖：

- 共享采样器严格遵守候选预算，不选择未做安全检查的候选；
- 稳定超时只重试失败机器人，稳定伙伴保留；每次重试后再次做姿态复核；
- 独立门与场景门的初始化采样、碰撞条件、失败位置排除；
- 实测倾斜姿态和环境原点处理；
- 外部重采样确实调用整机筛选；
- 筐内机器人失败与仅物体布局失败采取不同重置对象；
- 抓取物理准入、检查预算、最终复核及目标身份绑定。

真实场景与资产的离线初始化验证：

| 验证 | 结果 |
| --- | --- |
| 外部seed0–49首次初始化准备 | 43/50，保持上一版结果 |
| 外部seed0、2、3、4、5重采样 | 5/5通过；全部调用整机筛选 |
| 同5个seed的实测姿态复核接口 | 5/5通过；输入为真实资产、场景和初始关节/根姿态 |
| 筐内单独抓取seed0机器人重采样 | 通过，基座位置改变，筐内布局重建 |
| 筐内取放seed0机器人重采样 | 通过，基座位置改变，原外部放置目的地保留 |

上述真实资产验证没有启动PhysX或完整抓取/开门实验；物理超时/重试控制流由受控状态测试覆盖。不能将这些数字解释为完整任务成功率或真实物理回归结果。

## 原始记录

- [测试日志](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_init_category_wide_20261204T125536/unified_robot_initialization/tests.log)
- [首次初始化结果](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_init_category_wide_20261204T125536/unified_robot_initialization/preparation_result.json)
- [外部重采样记录](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_init_category_wide_20261204T125536/unified_robot_initialization/retry_result.json)
- [姿态复核记录](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_init_category_wide_20261204T125536/unified_robot_initialization/supported_pose_result.json)
- [筐内机器人重采样记录](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_init_category_wide_20261204T125536/unified_robot_initialization/basket_retry_result.json)
- [真实场景复核脚本](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_init_category_wide_20261204T125536/unified_robot_initialization/run_preparation.py)
- [筐内重采样复核脚本](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_init_category_wide_20261204T125536/unified_robot_initialization/run_basket_retry.py)
- [测试命令](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_init_category_wide_20261204T125536/unified_robot_initialization/test_command.json)
