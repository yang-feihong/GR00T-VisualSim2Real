# AutoOpen：推板转收臂衔接修复后的400 seed验证

本轮通过正式canonical入口重新运行推、拉各200 seed，均为1700–1899；GPU 0、1推门，GPU 2、3拉门，每卡100环境。采集无相机，保留完整物理、接触审计与严格数据验收。全部请求计入分母，不替换失败seed。

## 本次修改

只调整拉门`PUSH_PANEL_OPEN → STOW_ARM_AFTER_PULL`：收臂轨迹从上一帧发布的夹爪目标位置、姿态接起，并精确保留首个目标；不再将实际夹爪姿态重新作为该段起点。底盘滤波保持开启，收臂终点、目标随机化、60cm推板工作圆及最多3次推板规则保留。

代码：`gr00t/rl/auto_open/tensor_stage_planning.py`的`plan_push_retract`和`plan_restore`。550项完整回归通过，包含CPU/CUDA、批量索引和候选筛除后的首帧连续性检查。其他收臂入口沿用原有规划。

## 严格成功率

| 模式 | 严格通过 | 严格拒收 | FSM完成 | canonical耗时 | 上轮严格通过 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 推门 | **156/200，78.0%** | 44 | 175/200 | 1238秒 | 156/200，78.0% |
| 拉门 | **149/200，74.5%** | 51 | 161/200 | 1622秒 | 135/200，67.5% |

两模式并行运行，耗时不相加；FSM完成不代表严格数据验收通过。推门控制分支未因本次修改改变；同seed GPU物理复跑仍可能有轨迹差异，单次复测的计数变化不能全归因于该修复。

| 物理卡 | 模式 | 请求数 | 严格通过 | FSM完成 |
| --- | --- | ---: | ---: | ---: |
| 0 | 推门 | 100 | 80 | 87 |
| 1 | 推门 | 100 | 76 | 88 |
| 2 | 拉门 | 100 | 77 | 83 |
| 3 | 拉门 | 100 | 72 | 78 |

## 短时往返专项核对

| 指标 | 修复前 | 修复后 |
| --- | ---: | ---: |
| 拉门以机械臂短时往返首要拒收 | 15 | 0 |
| 拉门所有出现短时往返的轨迹 | 18 | 0 |
| 拉门短时往返事件总数 | 19 | 0 |

所有事件均从原始关节目标记录检查，包含被其他首要原因遮盖的事件，未放宽判据。判据仍为孤立目标变化至少0.05rad，100ms内回到原值±0.015rad。

修复后的200条拉门记录未检出机械臂目标短时往返事件。

两轮全部推板转收臂切换中，最大单帧关节目标变化由7.48°降至1.08°。典型seed1710同次切换的joint4变化由5.80°降至0.041°，本轮严格通过。

拉门新增严格通过14条，无新增严格拒收；原先以短时往返拒收的1821仍因三次推板未达标失败，本轮首要拒收原因已反映该流程失败。

## 失败分布

首要严格拒收原因互斥计数：

| 首要拒收原因 | 推门 | 拉门 |
| --- | ---: | ---: |
| 异常环境接触 | 28 | 31 |
| 初始开缝验收超时 | 9 | 3 |
| 推板路径规划失败 | 5 | 6 |
| 推板门速超过限制 | 0 | 5 |
| 首次拨开没有进展 | 0 | 4 |
| 手指接触力超过600N | 2 | 0 |
| 插入把手验收超时 | 0 | 1 |
| 第3次推板结束仍未达到开门要求 | 0 | 1 |

FSM流程终止原因，可与接触或指令拒收重叠，不与上表相加：

| FSM终止原因 | 推门 | 拉门 |
| --- | ---: | ---: |
| 第3次推板结束仍未达到开门要求 | 0 | 18 |
| 推板路径规划失败 | 12 | 6 |
| 初始开缝验收超时 | 9 | 3 |
| 推板门速超过限制 | 0 | 7 |
| 首次拨开没有进展 | 0 | 4 |
| 手指接触力超过600N | 2 | 0 |
| 首次推板站位验收超时 | 2 | 0 |
| 插入把手验收超时 | 0 | 1 |

APPROACH阶段夹爪碰把手仍计入成功率和失败统计，没有排除这些seed。本轮未补新视频；[已有六视角视频](auto_open_canonical_400_retest_failure_videos_zh.md)来自修复前一轮，不能作为本次修复后的执行画面。

## 配置与来源

全部15项目标随机量继续使用现有非零默认值，收臂随机化位置半径1cm、姿态±1°，初始状态和场景随机化保留。固定松爪高度补偿为1cm，推板候选工作圆半径60cm，最多3次推板（含拉门首次拨开）。

```bash
AUTO_OPEN_MODE=canonical AUTO_OPEN_TASK=door DOOR_MOTION=push GPU_IDS=0,1 \
SEED_START=1700 SEED_END=1899 EE_RECORDING_MODE=physical \
RELEASE_HANDLE_HEIGHT_OFFSET_M=0.01 bash gr00t/rl/scripts/run_auto_open.sh &
AUTO_OPEN_MODE=canonical AUTO_OPEN_TASK=door DOOR_MOTION=pull GPU_IDS=2,3 \
SEED_START=1700 SEED_END=1899 EE_RECORDING_MODE=physical \
RELEASE_HANDLE_HEIGHT_OFFSET_M=0.01 bash gr00t/rl/scripts/run_auto_open.sh &
wait
```

| 模式 | canonical目录 |
| --- | --- |
| 推门 | `datasets/auto_open/canonical/auto_open_v1_seeds1700-1899_canonical_no_camera_20261105T081354` |
| 拉门 | `datasets/auto_open/canonical/auto_open_v1_seeds1700-1899_canonical_no_camera_20261105T081417` |

- [完整验收与FSM诊断](../artifacts/auto_open_canonical_400_arm_transition_20261105/analysis.json)
- [推板转收臂原始指令专项核对](../artifacts/auto_open_canonical_400_arm_transition_20261105/transition_audit.json)
- [同seed严格验收变化](../artifacts/auto_open_canonical_400_arm_transition_20261105/paired_acceptance_changes.json)
- [启动配置与源码SHA256](../artifacts/auto_open_canonical_400_arm_transition_20261105/run_config_and_source.json)
- [本次修复差异](../artifacts/auto_open_canonical_400_arm_transition_20261105/fix.patch)
- [550项回归日志](../artifacts/auto_open_canonical_400_arm_transition_20261105/regression_tests.log)
