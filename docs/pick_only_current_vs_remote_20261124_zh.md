# 当前工作区与远程运行版本：纯抓取对照结果

按用户最终要求，仅比较当前工作区冻结版本与远程实际部署版本。额外构造的实验版本已停止调度，其结果不纳入本报告。

两版均在本地 GPU2（筐内）、GPU3（外部）运行，同方向复用逐字节一致的 seed 0–49 prepared 场景；每卡 50 环境、单波次、canonical 无相机、pick_only、5000 步上限。正常失败及初始化拒绝均计入分母，不替换 seed。四个正式任务均退出码 0，每组准确记录 50 个唯一 seed，验收报告与逐例结果一致，快照哈希未变化。

|任务|远程运行版本|当前工作区版本|变化|
|---|---:|---:|---:|
|筐内抓取|43/50（86%）|41/50（82%）|−2 例，−4 个百分点|
|外部抓取|35/50（70%）|38/50（76%）|+3 例，+6 个百分点|
|合计|78/100（78%）|79/100（79%）|+1 例，+1 个百分点|

**本轮确实存在逐例回退：筐内净少 2 例，外部净多 3 例。不能宣称所有抓取都没有退化，也不能凭合计增加 1 例宣称整体能力改善。** 该结论仅限此次配对的 50+50 场景，不代表远程万次总体成功率。

## 逐 seed 对照

### 筐内

远程成功、当前失败：[4, 11, 12, 24]。
远程失败、当前成功：[19, 35]。
两版均成功 39 例；两版均失败 5 例。

|回退 seed|当前最终失败阶段|当前最终失败原因|
|---:|---|---|
|4|MOVE_TO_GRASP|`no_reachable_collision_free_pregrasp_route_after_position_search`|
|11|LIFT_OBJECT|`object_lost_from_gripper`|
|12|LIFT_OBJECT|`no_reachable_collision_free_lift_route`|
|24|LIFT_OBJECT|`no_reachable_collision_free_lift_route`|

### 外部

远程成功、当前失败：[29, 30, 32]。
远程失败、当前成功：[0, 12, 13, 16, 24, 43]。
两版均成功 32 例；两版均失败 9 例。

|回退 seed|当前最终失败阶段|当前最终失败原因|
|---:|---|---|
|29|LIFT_OBJECT|`object_lost_from_gripper`|
|30|MOVE_TO_GRASP|`no_reachable_collision_free_pregrasp_route_after_position_search`|
|32|LIFT_OBJECT|`object_lost_from_gripper`|

## 判据和解释边界

当前版包含用户要求的静摩擦 11、动摩擦 10，以及抬升验收中追加的机械臂稳定条件；远程原版保持原摩擦 1.1/1.0 和原接触验收。两版均要求目标与至少一指爪有受力接触、与原支撑物无受力接触连续 50 帧；当前版还要求机械臂稳定同时连续成立。稳定窗口为 15 帧，位置跨度阈值 3 mm、方向跨度阈值 0.015 rad。该比较评估两个实际版本整体的行为变化，不单独归因摩擦与稳定门，也不以额外构造版本的结果解释本表。

当前版最终原因对应冻结代码中的直接门槛：

- 预抓取失败：`pick/tensor_planning.py` 中 `transit_collision_free_route_found == False`，调用 `fsm.fail(..., 18)`。筐内 seed4 的最终拒绝发生在先前抬升失败后的重试规划，不能解释为首次预抓取就失败。
- 抬升路线失败：同文件 `lift_route_search_found == False` 且未超轨迹容量，调用 `fsm.fail(..., 24)`。候选必须同时满足可达性、碰撞/初始接触离开约束和预测物体高度；现有记录未完整拆分每个候选的各子门槛，不将总失败布尔量武断归因于某个碰撞部件。
- 失物失败：`pick/tensor_fsm.py` 中抬升轨迹到达且连续至少 10 帧无目标与指爪受力接触，重试耗尽后调用失败码 3。新增稳定条件可能延后成功终止，但仅此对照无法把每个回退唯一归因于稳定门或摩擦。

远程万次最终结果为筐内 8452/10000（84.52%）、外部 7391/10000（73.91%），属于另一批场景的总体参考，不直接参与本次逐 seed 差值。11 月 20 日本地旧参考 37/50、26/50 同样不用于本次版本比较。远程原版取自远程最终部署源码，1195 个清单文件哈希匹配；远程采集期间存在部署更新，不声称所有历史批次都使用完全相同的最终快照。

## 证据

- 实验根目录：`/mnt/data2/yangfeihong/auto_open_sandboxes/pick_only_regression100_20261124T115835`。
- 两版最终验收：[two_version_audit.json](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_only_regression100_20261124T115835/two_version_audit.json)。
- 当前版配置：[run_config.json](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_only_regression100_20261124T115835/run_config.json)。
- 远程版配置：[run_config.json](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_only_regression100_20261124T115835/remote_reference/run_config.json)。
- 远程源码核对：[source_verification.json](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_only_regression100_20261124T115835/remote_reference/source_verification.json)。
- 用户指定两版范围及额外任务停止记录：[active_comparison_scope.json](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_only_regression100_20261124T115835/active_comparison_scope.json)、[user_two_versions_scope_stop.json](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_only_regression100_20261124T115835/user_two_versions_scope_stop.json)。

本轮没有修改或重启远程采集，没有重启 wholebody2/4/5，没有启动放置实验。按用户要求，本次结果汇报后结束目标，不再启动后续实验。
