# 抓取规划性能修复：400 seed canonical 复测结果

本轮已完成，严格通过 **114/400（28.50%）**。准备、初始化、执行失败全部计入分母。

**外部成功率严重回退**：175 个外部场景在前伸规划阶段被判无可用深度；筐内另有 20 个抬起轨迹被可达性检查拒绝。性能改善没有解决这些抓取质量问题。整批耗时受提前失败增多影响，不能单凭批次变短宣称同等工作量的提速。

**版本范围**：结果对应 19:55 的冻结快照，机械臂目标参考中心的 X 偏移为 0.20m。测试期间工作区该项及对应配置被后续改为 0.22m，这些变更未纳入本轮，不将本轮成功率直接套用于当前 0.22m 配置。

|任务|运行成功|严格验收|上一轮严格验收|变化|
|---|---:|---:|---:|---:|
|外部|9/200|9/200（4.5%）|122/200（61.0%）|-56.5 个百分点|
|筐内|105/200|105/200（52.5%）|117/200（58.5%）|-6.0 个百分点|
|合计|114/400|114/400（28.50%）|239/400（59.75%）|-31.25 个百分点|

## 配置与比较范围

- 外部和筐内各 seed 0–199，各两张 GPU，每卡 100 个环境并行；外部 GPU 0、1，筐内 GPU 2、3。
- canonical 无相机、无录像、无补图；每 seed 最多 5000 步，完整执行闭合、抬起、保持及一次掉落重试。
- 本轮使用启动时冻结源码；已核对文件摘要未改变。两类使用相同源码。
- 相比上轮完整 400 seed，包含初始化稳定坐标系、支撑面采样和支撑验收修正、可达预抓取路线、前伸可达性与低处反馈处理、统一 4mm 规划位置容差。朝向及实际执行验收未在本轮放宽。
- 本轮按当前版本重新采样和初始化，未复用旧准备失败，也未恢复旧逐帧物理状态。因此不是只改一个容差、固定摆放的单变量实验。
- 仍未实现筐内拨物。

## 分卡结果

|任务|GPU|请求数|运行成功|严格通过|
|---|---:|---:|---:|---:|
|外部|0|100|2|2|
|外部|1|100|7|7|
|筐内|2|100|57|57|
|筐内|3|100|48|48|

## 最终失败阶段

|阶段|本轮外部|本轮筐内|上轮外部|上轮筐内|
|---|---:|---:|---:|---:|
|初始化/准备|9|0|28|0|
|机器狗靠近|0|0|1|0|
|预抓取|4|19|19|5|
|前伸|176|42|16|52|
|闭合|0|1|0|1|
|抬起|2|33|12|25|
|掉落恢复|0|0|2|0|

统计最终失败阶段；已通过某阶段后重试失败的样本，按最终状态统计。

## 历史预抓取和前伸失败样本

|历史失败组|样本数|本轮完整成功|本轮仍在原阶段失败|
|---|---:|---:|---:|
|外部：预抓取|19|1|1|
|外部：前伸|16|0|16|
|筐内：预抓取|5|2|1|
|筐内：前伸|52|10|29|

该表以旧 seed 对应新 seed，只报告实际完整成功和最终失败位置；不把“没有在原阶段失败”等同于该阶段一定通过。

## 失败原因明细

### 外部

|最终阶段 / 原因|数量|
|---|---:|
|`AXIAL_INSERT: no_bilateral_depth_with_root_and_support_clearance`|175|
|`INITIALIZATION: initial_state_admission_failed`|6|
|`MOVE_TO_GRASP: no_reachable_collision_free_pregrasp_route_after_position_search`|4|
|`INITIALIZATION: No valid initial scene in GPU placement batch`|3|
|`AXIAL_INSERT: precomputed_arm_trajectory_unreachable`|1|
|`LIFT_OBJECT: precomputed_arm_trajectory_unreachable`|1|
|`LIFT_OBJECT: object_lost_from_gripper`|1|
### 筐内

|最终阶段 / 原因|数量|
|---|---:|
|`AXIAL_INSERT: no_bilateral_depth_with_root_and_support_clearance`|22|
|`LIFT_OBJECT: precomputed_arm_trajectory_unreachable`|20|
|`MOVE_TO_GRASP: no_reachable_collision_free_pregrasp_route_after_position_search`|19|
|`AXIAL_INSERT: object_entry_below_3cm_and_quarter_axis_extent`|16|
|`LIFT_OBJECT: object_lost_from_gripper`|11|
|`AXIAL_INSERT: stage_acceptance_timeout`|4|
|`LIFT_OBJECT: stage_acceptance_timeout`|2|
|`GRASP_OBJECT: stage_acceptance_timeout`|1|

## 重试与耗时

|任务|使用重试|重试后成功|本轮批次耗时|上轮批次耗时|
|---|---:|---:|---:|---:|
|外部|2|1|1303 秒|2205 秒|
|筐内|52|14|1483 秒|2614 秒|

耗时包含准备、环境加载、初始化、规划、执行及数据输出；两类并行，不将耗时相加。任务耗时受路径搜索、物理步数与并发影响，不能直接视为 4mm 参数的性能代价。

## 关注样本

|任务 / seed|物体|本轮结果|最终阶段 / 原因|
|---|---|---|---|
|外部 / 80|018_plum|失败|AXIAL_INSERT / no_bilateral_depth_with_root_and_support_clearance|
|外部 / 150|gso_Schleich_Lion_Action_Figure|失败|AXIAL_INSERT / no_bilateral_depth_with_root_and_support_clearance|
|外部 / 54|gso_Schleich_Hereford_Bull|失败|MOVE_TO_GRASP / no_reachable_collision_free_pregrasp_route_after_position_search|
|外部 / 179|extwin_shampoo_001|严格通过|—|
|筐内 / 19|lightwheel_TurkeySlice004|失败|GRASP_OBJECT / stage_acceptance_timeout|
|筐内 / 122|gso_Kong_Puppy_Teething_Rubber_Small_Pink|严格通过|—|
|筐内 / 170|040_large_marker|失败|LIFT_OBJECT / precomputed_arm_trajectory_unreachable|

## 执行期间进度更新的最长间隔

下表排除初始化和第一个控制步之前的时间。它包含相邻两次进度记录之间的所有轨迹规划、仿真和写出，并非单个函数耗时。慢批次是被中止的部分运行，仅作停顿证据，不提供成功率；尚未返回的长调用没有形成完整更新间隔，该表会低估中止时的停顿。

|任务 / GPU|慢批次已记录最长间隔|本轮最长间隔|
|---|---:|---:|
|外部 / 0|37.8 秒|36.8 秒|
|外部 / 1|11.6 秒|29.8 秒|
|筐内 / 2|100.7 秒|27.8 秒|
|筐内 / 3|488.7 秒|24.2 秒|

## 本轮性能修复

本轮在停止的慢批次基础上修复候选检查次序、必要距离范围、原采样点子集的并行提前排除，以及按点数分组避免补齐重复扫描。保留完整路径检查、全部真实物体点、65 个轴向和 50 个深度，实际验收及低处反馈不变。134 项抓取相关测试、53 项入口与调度回归通过，合计 187 项。

[实现、真实入口对照和 100 环境负载测量](pick_planning_performance_validation_zh.md)。旧的慢批次和之前磁盘写满批次均不计入本轮结果。

## 场景与缓存完整性

本轮使用按任务和物理 GPU 隔离的干净派生缓存。逐卡核对：缓存块读取失败 0、三角网格创建失败 0。此前共享缓存异常的 19:13 批次不纳入本轮统计。该缓存配置不修改物理参数、抓取轨迹或验收阈值。

## 本轮外部失败入口对照

补取本轮外部 seed 0、2 的真实前伸入口：当前实现均无解。优化前的原始完整计算在 75 秒进程预算内未完成；只给旧实现的碰撞距离查询加上保持 6mm 判定的截断、保留旧的完整 130 点检查及 50 深度回退后，两例仍均无解，最终判定与当前实现一致。

去掉关节可达性约束、保留同一入口和全部静态几何规则，两例都找到几何方案。这确认至少这两例被可达性环节拦截；不能把 175 个无解全部当作靠边、需要拨物，也不能凭几何方案断言实际执行一定可达。

[对照数据](../artifacts/pick_planning_performance_20261105T183606/current_failure_ab.json)。

## 冻结版本与后续工作区变更

本轮性能实现及物理执行使用同一份 19:55 冻结源码，549 份文件摘要已核验。收尾发现工作区三处机械臂目标参考中心 X 偏移从 0.20m 改为 0.22m，此外还有开门测试等后续变更；这些不在本轮物理结果内。本轮未覆盖的变更已列入 [差异清单](../artifacts/pick_canonical_4mm_400_20261105T195526/workspace_vs_snapshot.json)。不覆盖或回退这些工作区变更。

## 可复核数据

- [逐 seed CSV](../artifacts/pick_canonical_4mm_400_20261105T195526/seed_results.csv) · [统计 JSON](../artifacts/pick_canonical_4mm_400_20261105T195526/results.json)
- [启动记录](../artifacts/pick_canonical_4mm_400_20261105T195526/launch.json) · [数据目录](../artifacts/pick_canonical_4mm_400_20261105T195526/run_roots.json)
- [冻结源码摘要](../artifacts/pick_canonical_4mm_400_20261105T195526/source_manifest.json) · [完整性检查](../artifacts/pick_canonical_4mm_400_20261105T195526/finalized.json)
- 外部：[严格验收报告](../datasets/pick/canonical/auto_open_pick_external_v1_seeds0-199_canonical_no_camera_20261105T195526/acceptance_report.json)。
- 筐内：[严格验收报告](../datasets/pick/canonical/auto_open_pick_basket_v1_seeds0-199_canonical_no_camera_20261105T195526/acceptance_report.json)。
