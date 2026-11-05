# AutoOpen：尖端安全间隙8cm后的400 seed验证

日期：2026-11-05。推门、拉门各200条，seed均为1700–1899；GPU 0、1推门，GPU 2、3拉门，每卡100环境，无相机canonical采集。全部15项目标随机量保持非零启用，初始状态与环境随机化保留，严格验收标准不变，已知APPROACH碰把手仍计入拒收。

## 本轮修改

推板站位前进时，实际夹爪尖端点到有限门板表面的安全间隙由2cm改为8cm，参数为`panel_motion.py::PUSH_STATION_TIP_CLEARANCE_M`。尖端不加碰撞半径，前肩原2cm余量不变。该值用于规划和实时缩短前进目标，不是对实际运动最小间隙的保证。

推板选点圆50cm、执行工作范围60cm、最多3次推板、拉门共用30cm预留量、1cm松爪高度补偿、32m环境间距、物理EE记录和既有随机化保持原配置。165项回归通过；启动前保存源代码快照，结束后核验尖端间隙相关源码哈希不变。

## 成功率

| 模式 | 严格通过 | 拒收 | FSM完成 | 上轮2cm严格通过 | 通过数变化 | 耗时 |
|---|---:|---:|---:|---:|---:|---:|
| 推门 | **170/200，85.0%** | 30 | 184/200 | 153/200，76.5% | +17 | 1262秒 |
| 拉门 | **171/200，85.5%** | 29 | 185/200 | 171/200，85.5% | +0 | 1781秒 |
| 合计 | **341/400，85.25%** | 59 | 369/400 | 324/400，81.0% | +17 | 两方向并行 |

FSM完成表示流程走完；异常接触等仍可能导致严格拒收。

## 原11条推门规划失败复测

| Seed | 本轮FSM | 本轮严格验收 | 终止原因 |
|---|---|---|---|
| 1705 | 完成 | 通过 | — |
| 1757 | 完成 | 通过 | — |
| 1768 | 完成 | 通过 | — |
| 1792 | 完成 | 通过 | — |
| 1823 | 完成 | 通过 | — |
| 1833 | 完成 | 通过 | — |
| 1857 | 完成 | 通过 | — |
| 1860 | 完成 | 通过 | — |
| 1865 | 完成 | 通过 | — |
| 1871 | 完成 | 通过 | — |
| 1881 | 完成 | 通过 | — |

## 全部FSM失败分布

| 终止原因 | 推门 | 拉门 |
|---|---:|---:|
| 初始开缝验收超时 | 9 | 1 |
| 推板门速连续3帧超限 | 0 | 6 |
| 靠近把手验收超时 | 2 | 2 |
| 首次拨开没有进展 | 0 | 3 |
| 推板到位路径规划失败 | 2 | 0 |
| 手指接触力超过600N | 2 | 0 |
| 门角超过94° | 0 | 1 |
| 第3次推板结束仍未达到开门要求 | 0 | 1 |
| 插入把手验收超时 | 0 | 1 |
| 没有可达的预抓取pitch | 1 | 0 |

## 初始开缝验收超时的实际含义

这是仍握住把手、先推开一条门缝的`OPEN_DOOR_WITH_HANDLE`阶段，早于推门板。当前代码要求锁舌缩回≥20mm、门角达到各seed开缝门槛、门速<2°/秒，三项连续满足100帧（2秒），完成时仍须把手接触；900帧（18秒）内未通过就报超时。

本轮推门9条中，8条已经开到足够角度并停稳，但锁舌缩回量回落到20mm以下，稳定计时无法维持；另1条seed1818没有成功开缝。以下为终止时的实测值；本次未修改这项验收。

| Seed | 实际门角 | 要求门角 | 实际锁舌缩回 | 三项同时满足的最长连续帧数（要求100） |
|---|---:|---:|---:|---:|
| 1711 | 9.88° | 6.81° | 19.927mm | 50 |
| 1724 | 9.53° | 7.08° | 19.903mm | 19 |
| 1762 | 10.62° | 7.70° | 19.949mm | 0 |
| 1784 | 8.02° | 6.49° | 19.818mm | 0 |
| 1797 | 8.45° | 6.27° | 19.640mm | 0 |
| 1807 | 8.99° | 6.44° | 19.962mm | 17 |
| 1818 | 0.23° | 6.71° | 0.000mm | 0 |
| 1864 | 9.27° | 7.42° | 19.654mm | 0 |
| 1885 | 8.53° | 6.82° | 19.752mm | 0 |

推门规划失败11→2，原11条全部严格通过；首次站位阶段的首个异常接触16→0。8cm是规划阈值，不能解释为实际全程至少有8cm间隙。

## 首个异常接触与同seed变化

接触按每条严格拒收轨迹的首个异常接触计数，不代表全部接触事件；与FSM失败数量不能相加。

| 首个异常接触位置 | 上轮推门 | 本轮推门 | 上轮拉门 | 本轮拉门 |
|---|---:|---:|---:|---:|
| APPROACH_HANDLE:['RR_calf', 'root_right'] | 1 | 1 | 1 | 1 |
| APPROACH_HANDLE:['gripperMover', 'door_handle'] | 6 | 6 | 5 | 5 |
| APPROACH_HANDLE:['link06', 'door_handle'] | 3 | 3 | 5 | 5 |
| APPROACH_HANDLE:['link06', 'root_right'] | 1 | 1 | 1 | 1 |
| FAILURE:['gripperMover', 'door_handle'] | 1 | 1 | 0 | 0 |
| MOVE_TO_PANEL_STANDOFF:['link06', 'door_panel'] | 2 | 2 | 0 | 0 |
| MOVE_TO_PANEL_STATION:['gripperMover', 'door_panel'] | 6 | 0 | 0 | 0 |
| MOVE_TO_PANEL_STATION:['link06', 'door_panel'] | 10 | 0 | 0 | 0 |
| OPEN_DOOR_WITH_HANDLE:['gripperMover', 'door_panel'] | 1 | 1 | 0 | 0 |
| PASS_THROUGH_DOORWAY:['link06', 'door_panel'] | 0 | 1 | 0 | 0 |
| STOW_ARM_AFTER_PULL:['gripperMover', 'door_handle'] | 0 | 0 | 1 | 1 |
| STOW_ARM_AFTER_PULL:['link06', 'door_handle'] | 0 | 0 | 1 | 1 |
| WITHDRAW_FROM_HANDLE:['link06', 'door_handle'] | 0 | 0 | 1 | 1 |

推门同seed新增通过20条，转为拒收3条；机械臂短时往返事件0次。

拉门同seed新增通过0条，转为拒收0条；机械臂短时往返事件0次。

## 逐卡结果

| 模式 | GPU | 严格通过 | FSM完成 |
|---|---:|---:|---:|
| 推门 | 0 | 85/100 | 90/100 |
| 推门 | 1 | 85/100 | 94/100 |
| 拉门 | 2 | 84/100 | 91/100 |
| 拉门 | 3 | 87/100 | 94/100 |

## 运行版本说明

运行14:14启动；另一个工作进程于14:23修改了`pose_planning.py`与`tensor_stage_planning.py`。这两个模块已随FSM在启动时导入，运行无重新加载逻辑，因此本轮使用启动快照版本；并行修改的文件与时间已记入配置记录，不能称全部工作区源文件哈希不变。

## 原始数据与复现

入口、GPU与seed分配与[主线文档](auto_open_gpu_batch_status_zh.md)一致；本轮代码快照中的尖端间隙为0.08m。

- 推门：[严格验收报告](../datasets/auto_open/canonical/auto_open_v1_seeds1700-1899_canonical_no_camera_20261105T141414/acceptance_report.json)，数据目录`datasets/auto_open/canonical/auto_open_v1_seeds1700-1899_canonical_no_camera_20261105T141414`。

- 拉门：[严格验收报告](../datasets/auto_open/canonical/auto_open_v1_seeds1700-1899_canonical_no_camera_20261105T141415/acceptance_report.json)，数据目录`datasets/auto_open/canonical/auto_open_v1_seeds1700-1899_canonical_no_camera_20261105T141415`。
- [配置、源代码哈希与核验](../artifacts/auto_open_canonical_400_tip8cm_20261105/run_config_and_source.json)
- [逐seed失败分析](../artifacts/auto_open_canonical_400_tip8cm_20261105/analysis.json)
- [逐卡结果与通过变化](../artifacts/auto_open_canonical_400_tip8cm_20261105/delivery_summary.json)

[上轮2cm实验](auto_open_canonical_400_clearance_validation_zh.md)保留为历史结果。历史图片和视频未标为本轮数据。
