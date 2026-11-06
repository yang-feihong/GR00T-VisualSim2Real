# 抓取成功率恢复：400 seed canonical 结果

> 后续已完成[逐阶段离线复核、明确问题修复及新400 seed实验](pick_offline_failure_analysis_zh.md)。本文件保留原135/200、122/200的历史结果。


严格通过 **257/400（64.25%）**，外部、筐内均超过恢复比较基线；规划性能、完整物理执行、严格验收和代码一致性检查均已完成。本轮恢复目标完成，仍有 143 个失败场景，不代表所有抓取问题已解决。

|任务|本轮严格通过|恢复比较基线|回退版本|相对基线变化|
|---|---:|---:|---:|---:|
|外部|135/200（67.5%）|122/200|9/200|+6.5 个百分点|
|筐内|122/200（61.0%）|117/200|105/200|+2.5 个百分点|

两类均恢复到比较基线：是。

## 主要结论与仍存问题

外部原来的大面积前伸拒绝已消除：最终前伸失败从回退版本的 176 个降为 19 个，其中“找不到可用深度”由 175 个降为 10 个；本轮有 135 个完整抓取通过严格验收，证明改善不只是进入下一阶段。相同场景的 12 seed 对照也已验证 0/12 → 9/12。

筐内抬起规划拒绝由 20 个降为 7 个。最终一轮中，7 个场景使用了替代抬起路线，其中 4 个完整成功；不能把离线找到路线都计作任务成功。筐内整体严格成功从回退版本 105/200 提升到 122/200，也超过此前有效基线 117/200。

仍存的主要失败：外部有 15 个最终抬起脱落；筐内有 26 个场景的现有预抓取规划未找到可用路线，前伸另有 20 个没有可用深度、12 个进入过浅。这些“没有可用方案”只代表当前搜索未找到，不能全部解释成物理上抓不到，也不能把所有无深度案例都当成靠边需要拨物。筐内拨物仍未实现。

本轮外部另有 2 个场景耗尽 5000 步预算，均计为失败；实际验收未放宽。两类分别有 12 个、13 个场景使用一次重试后成功。

## 版本及验收范围

- 外部 GPU 0、1，筐内 GPU 2、3，每卡 100 环境；seed 0–199，canonical 无相机，最多 5000 步，完整物理执行及一次掉落重试。
- 两类同一份冻结源码；指令参考中心一致为 0.22m。源码和机器人 USD 摘要已核验，四卡缓存块和三角网格创建失败均为 0。
- 保留 EE 控制、方向规则、50 个前伸深度、65 个最多 20 度轴向、6mm 间隙、低处前伸反馈和实际验收。
- 低处前伸考虑连续机身响应；抬起区分物理参考与补偿指令，发布目标连续；筐内原抬起不可达时比较可达并避开夹爪和物体碰撞的连续替代路线。
- 重新采样并初始化本轮场景，不是恢复原始物理状态的单变量对照；所有准备、初始化及执行失败均计入分母。尚未实现筐内拨物。

## 分卡结果

|任务|GPU|请求数|流程成功|严格成功|
|---|---:|---:|---:|---:|
|外部|0|100|69|69|
|外部|1|100|66|66|
|筐内|2|100|64|64|
|筐内|3|100|58|58|

## 最终失败分布

|阶段|外部|筐内|
|---|---:|---:|
|初始化/准备|9|0|
|靠近|7|0|
|预抓取|8|26|
|前伸|19|37|
|闭合|2|0|
|抬起|17|14|
|保持|1|1|
|掉落恢复|2|0|

### 外部原因

|原因|数量|
|---|---:|
|`LIFT_OBJECT: object_lost_from_gripper`|15|
|`AXIAL_INSERT: no_bilateral_depth_with_root_and_support_clearance`|10|
|`INITIALIZATION: initial_state_admission_failed`|6|
|`APPROACH_OBJECT: precomputed_arm_trajectory_unreachable`|6|
|`MOVE_TO_GRASP: no_reachable_collision_free_pregrasp_route_after_position_search`|6|
|`AXIAL_INSERT: stage_acceptance_timeout`|5|
|`INITIALIZATION: No valid initial scene in GPU placement batch`|3|
|`AXIAL_INSERT: object_entry_below_3cm_and_quarter_axis_extent`|2|
|`MOVE_TO_GRASP: stage_acceptance_timeout`|2|
|`GRASP_OBJECT: stage_acceptance_timeout`|2|
|`RECOVER_DROPPED_OBJECT: stage_acceptance_timeout`|2|
|`VERIFY_RETENTION: episode_step_budget_exhausted`|1|
|`APPROACH_OBJECT: stage_acceptance_timeout`|1|
|`AXIAL_INSERT: unexpected_nonfoot_scene_contact_over_20N_for_3_frames`|1|
|`AXIAL_INSERT: precomputed_arm_trajectory_unreachable`|1|
|`LIFT_OBJECT: precomputed_arm_trajectory_unreachable`|1|
|`LIFT_OBJECT: episode_step_budget_exhausted`|1|

流程成功但严格拒收：0 例。

### 筐内原因

|原因|数量|
|---|---:|
|`MOVE_TO_GRASP: no_reachable_collision_free_pregrasp_route_after_position_search`|26|
|`AXIAL_INSERT: no_bilateral_depth_with_root_and_support_clearance`|20|
|`AXIAL_INSERT: object_entry_below_3cm_and_quarter_axis_extent`|12|
|`LIFT_OBJECT: precomputed_arm_trajectory_unreachable`|7|
|`LIFT_OBJECT: object_lost_from_gripper`|6|
|`AXIAL_INSERT: stage_acceptance_timeout`|4|
|`VERIFY_RETENTION: stage_acceptance_timeout`|1|
|`LIFT_OBJECT: stage_acceptance_timeout`|1|
|`AXIAL_INSERT: precomputed_arm_trajectory_unreachable`|1|

流程成功但严格拒收：0 例。

## 耗时与重试

|任务|本轮耗时|基线耗时|使用重试|重试后完整成功|
|---|---:|---:|---:|---:|
|外部|1728 秒|2205 秒|45|12|
|筐内|997 秒|2614 秒|48|13|

批次耗时包含加载、初始化、规划、执行及输出；两类并行，不相加。成功或失败数不同，不能仅凭整批耗时归因。相同 100 环境前伸输入的优化对照为 172.28 → 43.09 秒，方案逐项完全一致。

|任务 / GPU|执行期进度最长间隔|
|---|---:|
|外部 / 0|33.0 秒|
|外部 / 1|26.4 秒|
|筐内 / 2|31.7 秒|
|筐内 / 3|43.0 秒|

最长间隔含两条进度记录间的所有工作，排除加载及第一个控制步，不等同于单函数耗时。

## 可复核数据

- [逐 seed CSV](../artifacts/pick_recovery_400_20261105T220959/seed_results.csv) · [完整结果 JSON](../artifacts/pick_recovery_400_20261105T220959/results.json)
- [源码摘要](../artifacts/pick_recovery_400_20261105T220959/source_manifest.json) · [机器人 USD 摘要](../artifacts/pick_recovery_400_20261105T220959/robot_asset_manifest.json)
- [启动记录](../artifacts/pick_recovery_400_20261105T220959/launch.json) · [数据目录](../artifacts/pick_recovery_400_20261105T220959/run_roots.json)
- [缓存检查](../artifacts/pick_recovery_400_20261105T220959/geometry_cache_integrity.json) · [进度间隔](../artifacts/pick_recovery_400_20261105T220959/runtime_progress_intervals.json)
- [修复、小样本物理及性能证据](pick_success_recovery_validation_zh.md)
- [交付一致性复核](../artifacts/pick_recovery_400_20261105T220959/completion_audit.json) · [与回退版本的文件差异](../artifacts/pick_recovery_400_20261105T220959/changed_since_regression.json)

运行记录额外核对：186 个外部、199 个筐内场景留下前伸规划记录（含后续重试失败的场景），记录均为 65 个轴向、50 个深度，选中倾角不超过 20 度。[运行期采样核对](../artifacts/pick_recovery_400_20261105T220959/runtime_planning_invariants.json)。
