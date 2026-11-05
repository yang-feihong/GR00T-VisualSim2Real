# AutoOpen 当前版本概览

本文汇总当前推门、拉门的能力、成功率、主要问题和运行入口。详细实验数据见[400 seed验证报告](auto_open_canonical_400_signed_p_validation_zh.md)，历史记录见[验收台账](door_baseline_validation_progress_zh.md)。

## 成功率与主要问题

2026-11-05 canonical实测：推、拉各200条，seed均为1700–1899；每方向两张GPU，每卡100环境。全部15项目标随机量使用非零默认值，保留初始状态与环境随机化，无相机采集后执行严格验收。

| 模式 | 严格通过 | 严格拒收 | FSM完成 | 采集耗时 |
| --- | ---: | ---: | ---: | ---: |
| 推门 | **179/200，89.5%** | 21 | 192/200 | 1277秒 |
| 拉门 | **177/200，88.5%** | 23 | 192/200 | 1771秒 |
| 合计 | **356/400，89.0%** | 44 | 384/400 | 两方向并行 |

FSM完成表示流程走完，仍可能因异常接触或指令不连续被严格拒收。两方向推板超速失败均为0。相关回归测试181项通过。

按每条拒收轨迹的**严格验收首因**统计，每条只计一次，覆盖全部拒收。

| 严格拒收原因 | 推门 | 拉门 |
| --- | ---: | ---: |
| 异常环境接触 | 12 | 16 |
| 靠近把手验收超时 | 2 | 2 |
| 首次拨门无进展 | 0 | 3 |
| 手指接触力超过600N | 2 | 0 |
| 插入把手验收超时 | 0 | 1 |
| 推板到位路径规划失败 | 1 | 0 |
| 初始开缝验收超时 | 1 | 0 |
| 门角超过94° | 0 | 1 |
| 3次门板动作后未达开门要求 | 1 | 0 |
| 机械臂第5关节目标不连续 | 1 | 0 |
| 无可达预抓取pitch | 1 | 0 |
| **合计** | **21** | **23** |

同一轨迹可能同时存在流程失败和异常接触，此表只记验收首因，避免重复计数。逐seed结果和原始验收报告见[详细验证报告](auto_open_canonical_400_signed_p_validation_zh.md)。

## 统一入口与数据模式

分支`auto-open`，入口`gr00t/rl/scripts/run_auto_open.sh`。`DOOR_MOTION=push|pull`选择推门或拉门。

| AUTO_OPEN_MODE | 行为 |
| --- | --- |
| official，默认 | 无相机采集、严格筛选，通过轨迹补双鱼眼，复验后发布 |
| canonical | 无相机采集及严格验收 |
| debug | 六相机采集及严格验收，输出六视角拼接视频 |

推门200 seed示例：

```bash
AUTO_OPEN_MODE=canonical DOOR_MOTION=push GPU_IDS=0,1 \
SEED_START=1700 SEED_END=1899 bash gr00t/rl/scripts/run_auto_open.sh
```

拉门使用`DOOR_MOTION=pull GPU_IDS=2,3`；四seed debug使用`AUTO_OPEN_MODE=debug SEED_END=1703`。每卡一个Isaac Sim进程，进程内运行多个独立环境。

结果位于`datasets/auto_open/{debug,canonical,releases,work}`。正式批次名包含seed区间、实际发布数、相机类型和时间。official补图逐帧恢复已记录的机器人、关节和门状态。

## 场景与随机化

门场景使用门板纹理、按episode随机光照，以及机器人在同侧3m内的全身无碰撞初始化。推、拉环境间距32m，采用按seed固定的二维螺旋格点布局，canonical/debug与official回放共用。详见[场景说明](door_scene_randomization_zh.md)和[分阶段目标随机化](auto_open_target_randomization_zh.md)。

## 验证数据与配套文档

| 模式 | 当前canonical目录 |
| --- | --- |
| 推门 | `datasets/auto_open/canonical/auto_open_v1_seeds1700-1899_canonical_no_camera_20261105T153647` |
| 拉门 | `datasets/auto_open/canonical/auto_open_v1_seeds1700-1899_canonical_no_camera_20261105T153701` |

完整配置、逐卡结果、逐seed失败和严格验收报告见[400 seed验证报告](auto_open_canonical_400_signed_p_validation_zh.md)。控制接口与阶段编排见[标准接口](auto_open_standard_interfaces_zh.md)，末端记录与夹爪限速见[记录模式说明](ee_recording_modes_zh.md)。

外部及背筐抓取复用统一入口，分别使用`AUTO_OPEN_TASK=pick_external|pick_basket`；抓取的阶段、初始化、成功率和已知问题见[抓取主线概览](pick_gpu_batch_status_zh.md)。

远程official采集使用独立冻结版本；本页成功率对应本地当前版本。部署版本、服务状态与运维方式见[验收与部署台账](door_baseline_validation_progress_zh.md)。
