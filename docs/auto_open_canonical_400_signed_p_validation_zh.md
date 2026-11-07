# 开门完整验证

本页相关章节：

- [远程正式采集配置与首批结果](#official-collection)

日期：2026-11-05。推门、拉门各200条，seed均为1700–1899。GPU 0、1推门，GPU 2、3拉门，每卡100环境；无相机canonical采集。15项目标随机量均以非零默认值启用，初始状态和环境随机化保留，严格接触等筛选规则保持原标准。

## 验证配置与成功率

推板使用允许负领先的纯比例速度反馈，初始开缝按门角、门速和把手接触验收；15项目标随机量均使用非零默认值。尖端站位间隙8cm、候选圆50cm、执行范围60cm、最多3次门板动作、拉门30cm预留量及1cm松爪高度补偿均启用。

该本地完整批次使用当时的0.1mm规划位置门槛；当前工作区统一为4mm，4mm远程首批结果见[正式采集说明](auto_open_canonical_400_signed_p_validation_zh.md#official-collection)。不同配置与seed的结果分别记录。

|模式|严格通过|拒收|FSM完成|canonical耗时|
|---|---:|---:|---:|---:|
|推门|**179/200，89.5%**|21|192/200|1277秒|
|拉门|**177/200，88.5%**|23|192/200|1771秒|
|合计|**356/400，89.0%**|44|384/400|两方向并行|

两方向推板超速失败均为0。推板阶段最高记录门速分别为29.02°/秒和25.70°/秒。FSM完成不等于严格通过，异常接触与指令不连续仍会拒收。

## 全部FSM失败

| 终止原因 | 推门 | 拉门 |
|---|---:|---:|
| 靠近把手验收超时 | 2 | 2 |
| 首次拨开没有进展 | 0 | 3 |
| 第3次推板结束仍未达到开门要求 | 1 | 1 |
| 手指接触力超过600N | 2 | 0 |
| 门角超过94° | 0 | 1 |
| 初始开缝验收超时 | 1 | 0 |
| 推板到位路径规划失败 | 1 | 0 |
| 没有可达的预抓取pitch | 1 | 0 |
| 插入把手验收超时 | 0 | 1 |

## 严格拒收首因

每条拒收按验收报告的第一个原因计数，与FSM失败数量不能相加。

| 首要拒收原因 | 推门 | 拉门 |
|---|---:|---:|
| abnormal_environment_contact | 12 | 16 |
| 靠近把手验收超时 | 2 | 2 |
| 首次拨开没有进展 | 0 | 3 |
| 手指接触力超过600N | 2 | 0 |
| stage2_q5_target_discontinuity:0.021836 | 1 | 0 |
| 初始开缝验收超时 | 1 | 0 |
| 没有可达的预抓取pitch | 1 | 0 |
| 插入把手验收超时 | 0 | 1 |
| 推板到位路径规划失败 | 1 | 0 |
| 第3次推板结束仍未达到开门要求 | 1 | 0 |
| 门角超过94° | 0 | 1 |

## 逐卡结果

| 模式 | GPU | 严格通过 | FSM完成 |
|---|---:|---:|---:|
| 推门 | 0 | 89/100 | 94/100 |
| 推门 | 1 | 90/100 | 98/100 |
| 拉门 | 2 | 86/100 | 93/100 |
| 拉门 | 3 | 91/100 | 99/100 |

## 按阻力档检查推进与门速

只统计实际进入`PUSH_PANEL_OPEN`的样本；未进入后续推板的轨迹不纳入分母。

| 模式 | 阻力档 | 进入推板 | 严格通过 | FSM失败原因计数 |
|---|---:|---:|---:|---|
| 推门 | 0 | 135 | 126 | 无 |
| 推门 | 1 | 50 | 45 | {'panel_push_goal_not_reached_after_3_attempts': 1} |
| 推门 | 2 | 8 | 8 | 无 |
| 拉门 | 0 | 80 | 74 | {'door_hinge_angle_exceeded_94_deg': 1} |
| 拉门 | 1 | 50 | 44 | 无 |
| 拉门 | 2 | 6 | 3 | {'panel_push_goal_not_reached_after_3_attempts': 1} |

- [逐seed推板次数、最高门速与阻力档](../artifacts/auto_open_canonical_400_signed_p_20261105/speed_check.json)

## 原始数据与复现

通过统一入口`run_auto_open.sh`运行：`AUTO_OPEN_MODE=canonical`、`DOOR_MOTION=push|pull`、`GPU_IDS=0,1|2,3`、`SEED_START=1700`、`SEED_END=1899`、`RELEASE_HANDLE_HEIGHT_OFFSET_M=0.01`。成功率按全部请求seed计数，每条严格拒收只计一个首因。

- 推门：[严格验收](../datasets/auto_open/canonical/auto_open_v1_seeds1700-1899_canonical_no_camera_20261105T153647/acceptance_report.json)，目录`datasets/auto_open/canonical/auto_open_v1_seeds1700-1899_canonical_no_camera_20261105T153647`。

- 拉门：[严格验收](../datasets/auto_open/canonical/auto_open_v1_seeds1700-1899_canonical_no_camera_20261105T153701/acceptance_report.json)，目录`datasets/auto_open/canonical/auto_open_v1_seeds1700-1899_canonical_no_camera_20261105T153701`。
- [配置、源码哈希与核验](../artifacts/auto_open_canonical_400_signed_p_20261105/run_config_and_source.json)
- [失败与逐seed分析](../artifacts/auto_open_canonical_400_signed_p_20261105/analysis.json)
- [逐卡结果及同seed变化](../artifacts/auto_open_canonical_400_signed_p_20261105/delivery_summary.json)

复现所需源码校验值、随机化默认值、seed和启动命令见[复现配置](auto_open_canonical_400_signed_p_reproduction.json)。当前能力入口见[开门概览](auto_open_gpu_batch_status_zh.md)。


<a id="official-collection"></a>

## 远程正式采集配置与首批结果

本页保留有效部署配置和已核查的首批canonical结果；当前工作区能力与运行入口见[开门概览](auto_open_gpu_batch_status_zh.md)。

### 部署配置

|项目|配置|
|---|---|
|代码基线|`437e0cde0acc77e60c34a407aefe1f170432ae62`|
|部署目录|`.official_service/437e0cd_pitch4mm/source`|
|规划位置覆盖|预抓取候选、到位路径及对应诊断统一4mm；姿态、控制和物理参数保持部署基线|
|推门|wholebody_3，GPU 0、1，从115000开始|
|拉门|wholebody_4，GPU 0、1，从215000开始|
|并行与批次|每卡100环境，每批200个连续seed，后续递增200|
|数据与随机化|official模式、physical EE、15项非零目标随机量、1cm松爪高度补偿|
|预算|推门4000步、拉门16000步|

部署校验覆盖693个未改基线文件和2个声明覆盖文件。覆盖清单SHA256为 `84e72e88359742ac725056c61e211481fa05057e5e8c001ae1ff90a5d8ad2522`。

### 已核查的首批canonical结果

| 方向 | 严格通过 | FSM完成 | canonical耗时 | 本地参考 |
| --- | ---: | ---: | ---: | ---: |
| 推门 | 180/200，90.0% | 191/200 | 1207秒 | 89.5% |
| 拉门 | 182/200，91.0% | 195/200 | 1600秒 | 88.5% |

合计362/400（90.5%）。两方向无可达预抓取pitch失败均为0；全部15项随机量非零，两份验收报告无异常。复测结束后再次校验693个原提交文件与2个声明覆盖文件一致，服务监控均无告警。

按严格验收首因统计，每条拒收只计一次：

| 首因 | 推门 | 拉门 |
| --- | ---: | ---: |
| 异常环境接触 | 10 | 14 |
| 初始开缝验收超时 | 3 | 0 |
| 首次拨门无进展 | 0 | 2 |
| 手指接触力超限 | 2 | 0 |
| 预抓取路径规划失败 | 2 | 0 |
| 靠近把手验收超时 | 1 | 0 |
| 复位把手超时 | 1 | 0 |
| 底盘指令短时往返 | 0 | 1 |
| 压把手期间底盘移动 | 1 | 0 |
| 插入把手验收超时 | 0 | 1 |
| 合计 | 20 | 18 |

首批canonical源目录为两台机器上的 `.official_service/437e0cd_pitch4mm/source/datasets/auto_open/canonical/auto_open_v1_seeds{115000-115199,215000-215199}_canonical_no_camera_20261105T175612/`。逐seed汇总见[推门结果](../artifacts/auto_open_remote_reachability_20261105/push_4mm_result.json)和[拉门结果](../artifacts/auto_open_remote_reachability_20261105/pull_4mm_result.json)。

### 正式交付与状态位置

每批完成无相机物理采集、严格筛选、双鱼眼补图及复验后，才发布到 `datasets/auto_open/releases`。canonical通过数与正式发布数分别统计，运行进程或已有视频不能代替发布验收。

实时运行状态查看对应部署目录的 `{push,pull}_continuous/status.json`；逐批manifest、退出码和指标查看 `batches/`。正式数据以release内 `workflow.json`、`acceptance_report.json` 及每个shard的来源与相机信息为准。本页不以某次补图进度快照断言当前发布数量。

本地参考与远程使用不同seed、规划门槛及运行环境，不作为逐seed的同版本改进幅度。旧作废系列有 `INVALIDATED.json`，不用于训练或混入当前统计。
