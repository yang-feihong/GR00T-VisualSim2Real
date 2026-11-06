# 预抓取、前伸失败样本：当前版本物理复测结果

2026-11-05，92 个原失败样本全部完成物理复测。**不能全部解决：53 个曾通过原失败阶段，23 个完成整个抓取并通过标准数据验收。外部前伸仍有明显问题。**

这里的分母只包含上轮失败子集，不代表当前版本对全部场景的总体成功率。

## 原失败阶段是否通过

|任务|原失败阶段|原样本数|本轮曾通过原阶段|完整抓取成功并通过数据验收|
|---|---|---:|---:|---:|
|外部|预抓取|19|17|1|
|外部|前伸|16|0|0|
|筐内|预抓取|5|5|3|
|筐内|前伸|52|31|19|
|合计|—|92|53|23|

“曾通过”要求记录有实际阶段到位后的转换：预抓取转入前伸，或前伸转入闭合。不是规划产生轨迹就算通过。通过后抬起脱落、重试再失败的样本仍算完整抓取失败。

预抓取原失败 24 例中，22 例实际通过预抓取。未通过的是外部 54（仍找不到可达且满足夹爪间隙的预抓取路线）、179（本次初始化未通过，未执行到预抓取）。

前伸原失败 68 例中，31 例实际通过前伸，均为筐内；19 例最终完成整个抓取。外部这 16 例没有通过前伸。

## 重点：之前对准超时的 20 例

|原问题组|数量|本轮通过前伸|完整抓取成功|
|---|---:|---:|---:|
|外部：对准超时|9|0|0|
|筐内：对准超时|11|9|6|
|合计|20|9|6|

筐内未通过前伸的是 19、122，最终均为没有可用深度。其余 9 例通过前伸，其中 27 抬起脱落；159 前伸通过、抬起脱落后重试预抓取失败；170 闭合通过后，抬起轨迹被可达性检查拒绝。

另三例已经直线前伸但未到位的筐内 76、109、136，本次都通过前伸；76、109 完整成功，136 后续闭合超时。

## 为什么外部还没有解决

35 个外部样本中，30 个最终在前伸规划阶段被判“没有可用深度”。这包括部分本轮已经修好预抓取、随后卡在前伸的样本；不能把这些一概视为需要拨物。

用本轮真实前伸入口状态对外部 80、150 做了离线对照：保持同一场景、物体、夹爪、环境间隙与进入深度要求，只去掉新增的关节可达性限制，两例都能找到几何方案；加回可达性检查则被拒绝。

|样本|几何方案|首次被排除的过渡点高度|该点静态位置残差|静态朝向残差|
|---|---|---:|---:|---:|
|外部 80|有|36.09cm|1.62mm|0.00202|
|外部 150|有|35.55cm|0.80mm|0.00128|

这些过渡点高于 30cm，仍套用了 0.1mm / 0.0001 的严格静态检查。低处反馈入口确实保留了，但从预抓取到低处的过渡段仍会被排除。说明当前问题还涉及过渡路径的生成与静态检查精度，不能把“目标高度低于30cm时允许反馈”当作整个问题已经解决。也不能凭这些计算断言真实机械臂必然到不了。

本轮只确认了上述代表样本的这种原因，没有把所有 30 例都归入同一机制。作为对照，筐内 19、122 在本轮实际入口状态下，即使去掉关节可达性限制仍没有几何方案；与外部 80、150 不是同一种情况。

## 最终失败分布

|最终失败阶段及原因|外部|筐内|
|---|---:|---:|
|初始化未通过|1|0|
|预抓取：选点及选路后仍无方案（含抬起脱落后的重试）|1|4|
|前伸：无可用深度（环境与可达性综合判断）|30|18|
|前伸：进入过浅|1|6|
|闭合：未满足实际闭合条件，超时|1|2|
|抬起：轨迹被可达性检查拒绝|0|3|
|抬起：脱落，重试后仍未成功|0|2|
|失败合计|34|35|

## 复测设置、耗时和可比范围

- 外部 GPU 0、1，各 18、17 个并行环境；筐内 GPU 2、3，各 29、28 个。canonical，无 RGB、无录像，最多 5000 控制步，完整闭合、抬起、保持及一次重试流程。
- 使用本次冻结代码，规划与控制没有在实验过程中修改；冻结文件摘要已复核一致。
- 原物体与原场景身份逐例一致；沿用原实验场景描述，不重新抽一批物体替换。仍重新执行当前初始化、稳定过程、站位及轨迹生成，不是逐帧恢复旧物理状态的单变量对照；初始化可能重置摆放，物体自然稳定后的姿态也可能变化。
- 外部 35 例完整批次约 1902 秒；筐内 57 例约 1205 秒，两类并行。包含环境创建、初始化及记录输出，不把两类时间相加。部分候选路径计算耗时明显，需单独评估；不能用先前离线三例的约 0.1 秒代表本轮端到端耗时。
- 外部运行成功及严格验收均为 1/35；筐内均为 22/57；合计 23/92。一些样本通过原失败阶段后又在后续阶段失败，故原阶段通过数 53 不等于抓取成功数。
- 最初两次启动只遇到入口标记及冻结目录资源链接配置问题，发生在物理实验前，未产生样本结果。已修正启动配置；本轮结果来自第三次启动，四个 rank 正常完成，原始日志全部保留。

## 逐样本结果

|任务|seed|原失败阶段|本轮曾通过原阶段|完整抓取|最终失败阶段及原因|
|---|---:|---|---|---|---|
|外部|8|前伸|否|失败|AXIAL_INSERT / no_bilateral_depth_with_root_and_support_clearance|
|外部|9|前伸|否|失败|AXIAL_INSERT / no_bilateral_depth_with_root_and_support_clearance|
|外部|10|预抓取|是|失败|AXIAL_INSERT / no_bilateral_depth_with_root_and_support_clearance|
|外部|20|预抓取|是|失败|AXIAL_INSERT / no_bilateral_depth_with_root_and_support_clearance|
|外部|24|预抓取|是|失败|AXIAL_INSERT / no_bilateral_depth_with_root_and_support_clearance|
|外部|33|预抓取|是|失败|AXIAL_INSERT / no_bilateral_depth_with_root_and_support_clearance|
|外部|36|预抓取|是|失败|AXIAL_INSERT / no_bilateral_depth_with_root_and_support_clearance|
|外部|39|预抓取|是|失败|AXIAL_INSERT / no_bilateral_depth_with_root_and_support_clearance|
|外部|43|前伸|否|失败|AXIAL_INSERT / no_bilateral_depth_with_root_and_support_clearance|
|外部|46|预抓取|是|失败|AXIAL_INSERT / object_entry_below_3cm_and_quarter_axis_extent|
|外部|48|预抓取|是|失败|AXIAL_INSERT / no_bilateral_depth_with_root_and_support_clearance|
|外部|52|预抓取|是|成功|—|
|外部|54|预抓取|否|失败|MOVE_TO_GRASP / no_reachable_collision_free_pregrasp_route_after_position_search|
|外部|58|预抓取|是|失败|GRASP_OBJECT / stage_acceptance_timeout|
|外部|61|预抓取|是|失败|AXIAL_INSERT / no_bilateral_depth_with_root_and_support_clearance|
|外部|72|预抓取|是|失败|AXIAL_INSERT / no_bilateral_depth_with_root_and_support_clearance|
|外部|74|前伸|否|失败|AXIAL_INSERT / no_bilateral_depth_with_root_and_support_clearance|
|外部|80|预抓取|是|失败|AXIAL_INSERT / no_bilateral_depth_with_root_and_support_clearance|
|外部|85|前伸|否|失败|AXIAL_INSERT / no_bilateral_depth_with_root_and_support_clearance|
|外部|95|预抓取|是|失败|AXIAL_INSERT / no_bilateral_depth_with_root_and_support_clearance|
|外部|118|前伸|否|失败|AXIAL_INSERT / no_bilateral_depth_with_root_and_support_clearance|
|外部|119|前伸|否|失败|AXIAL_INSERT / no_bilateral_depth_with_root_and_support_clearance|
|外部|120|前伸|否|失败|AXIAL_INSERT / no_bilateral_depth_with_root_and_support_clearance|
|外部|126|前伸|否|失败|AXIAL_INSERT / no_bilateral_depth_with_root_and_support_clearance|
|外部|130|前伸|否|失败|AXIAL_INSERT / no_bilateral_depth_with_root_and_support_clearance|
|外部|135|预抓取|是|失败|AXIAL_INSERT / no_bilateral_depth_with_root_and_support_clearance|
|外部|146|预抓取|是|失败|AXIAL_INSERT / no_bilateral_depth_with_root_and_support_clearance|
|外部|150|前伸|否|失败|AXIAL_INSERT / no_bilateral_depth_with_root_and_support_clearance|
|外部|152|前伸|否|失败|AXIAL_INSERT / no_bilateral_depth_with_root_and_support_clearance|
|外部|160|前伸|否|失败|AXIAL_INSERT / no_bilateral_depth_with_root_and_support_clearance|
|外部|163|前伸|否|失败|AXIAL_INSERT / no_bilateral_depth_with_root_and_support_clearance|
|外部|179|预抓取|否|失败|INITIALIZATION / initial_state_admission_failed|
|外部|192|预抓取|是|失败|AXIAL_INSERT / no_bilateral_depth_with_root_and_support_clearance|
|外部|195|前伸|否|失败|AXIAL_INSERT / no_bilateral_depth_with_root_and_support_clearance|
|外部|197|前伸|否|失败|AXIAL_INSERT / no_bilateral_depth_with_root_and_support_clearance|
|筐内|7|预抓取|是|成功|—|
|筐内|9|预抓取|是|成功|—|
|筐内|11|前伸|否|失败|AXIAL_INSERT / no_bilateral_depth_with_root_and_support_clearance|
|筐内|12|前伸|否|失败|AXIAL_INSERT / no_bilateral_depth_with_root_and_support_clearance|
|筐内|13|前伸|是|成功|—|
|筐内|18|前伸|是|成功|—|
|筐内|19|前伸|否|失败|AXIAL_INSERT / no_bilateral_depth_with_root_and_support_clearance|
|筐内|20|前伸|否|失败|AXIAL_INSERT / object_entry_below_3cm_and_quarter_axis_extent|
|筐内|22|前伸|否|失败|AXIAL_INSERT / no_bilateral_depth_with_root_and_support_clearance|
|筐内|26|前伸|是|成功|—|
|筐内|27|前伸|是|失败|LIFT_OBJECT / object_lost_from_gripper|
|筐内|32|前伸|是|失败|MOVE_TO_GRASP / no_reachable_collision_free_pregrasp_route_after_position_search|
|筐内|40|预抓取|是|失败|MOVE_TO_GRASP / no_reachable_collision_free_pregrasp_route_after_position_search|
|筐内|46|预抓取|是|成功|—|
|筐内|48|前伸|是|失败|LIFT_OBJECT / object_lost_from_gripper|
|筐内|51|前伸|是|成功|—|
|筐内|55|前伸|是|成功|—|
|筐内|57|前伸|否|失败|AXIAL_INSERT / no_bilateral_depth_with_root_and_support_clearance|
|筐内|60|前伸|是|失败|AXIAL_INSERT / no_bilateral_depth_with_root_and_support_clearance|
|筐内|66|前伸|是|成功|—|
|筐内|67|前伸|否|失败|AXIAL_INSERT / no_bilateral_depth_with_root_and_support_clearance|
|筐内|69|前伸|否|失败|AXIAL_INSERT / no_bilateral_depth_with_root_and_support_clearance|
|筐内|74|前伸|是|成功|—|
|筐内|75|前伸|否|失败|AXIAL_INSERT / object_entry_below_3cm_and_quarter_axis_extent|
|筐内|76|前伸|是|成功|—|
|筐内|79|前伸|是|失败|MOVE_TO_GRASP / no_reachable_collision_free_pregrasp_route_after_position_search|
|筐内|83|前伸|否|失败|AXIAL_INSERT / no_bilateral_depth_with_root_and_support_clearance|
|筐内|84|前伸|否|失败|AXIAL_INSERT / object_entry_below_3cm_and_quarter_axis_extent|
|筐内|85|前伸|是|失败|AXIAL_INSERT / no_bilateral_depth_with_root_and_support_clearance|
|筐内|86|前伸|否|失败|AXIAL_INSERT / no_bilateral_depth_with_root_and_support_clearance|
|筐内|91|前伸|否|失败|AXIAL_INSERT / no_bilateral_depth_with_root_and_support_clearance|
|筐内|106|前伸|是|成功|—|
|筐内|108|前伸|是|成功|—|
|筐内|109|前伸|是|成功|—|
|筐内|111|前伸|是|失败|GRASP_OBJECT / stage_acceptance_timeout|
|筐内|112|前伸|是|成功|—|
|筐内|115|前伸|否|失败|AXIAL_INSERT / no_bilateral_depth_with_root_and_support_clearance|
|筐内|122|前伸|否|失败|AXIAL_INSERT / no_bilateral_depth_with_root_and_support_clearance|
|筐内|124|前伸|否|失败|AXIAL_INSERT / no_bilateral_depth_with_root_and_support_clearance|
|筐内|135|前伸|否|失败|AXIAL_INSERT / object_entry_below_3cm_and_quarter_axis_extent|
|筐内|136|前伸|是|失败|GRASP_OBJECT / stage_acceptance_timeout|
|筐内|137|前伸|否|失败|AXIAL_INSERT / object_entry_below_3cm_and_quarter_axis_extent|
|筐内|139|前伸|是|成功|—|
|筐内|142|前伸|是|失败|LIFT_OBJECT / precomputed_arm_trajectory_unreachable|
|筐内|143|前伸|是|成功|—|
|筐内|157|前伸|是|成功|—|
|筐内|159|前伸|是|失败|MOVE_TO_GRASP / no_reachable_collision_free_pregrasp_route_after_position_search|
|筐内|161|前伸|是|成功|—|
|筐内|170|前伸|是|失败|LIFT_OBJECT / precomputed_arm_trajectory_unreachable|
|筐内|175|前伸|是|失败|LIFT_OBJECT / precomputed_arm_trajectory_unreachable|
|筐内|176|预抓取|是|失败|AXIAL_INSERT / no_bilateral_depth_with_root_and_support_clearance|
|筐内|178|前伸|否|失败|AXIAL_INSERT / no_bilateral_depth_with_root_and_support_clearance|
|筐内|179|前伸|是|成功|—|
|筐内|181|前伸|是|成功|—|
|筐内|187|前伸|否|失败|AXIAL_INSERT / no_bilateral_depth_with_root_and_support_clearance|
|筐内|188|前伸|是|成功|—|
|筐内|195|前伸|否|失败|AXIAL_INSERT / object_entry_below_3cm_and_quarter_axis_extent|

## 证据

- [逐例结果与原始 summary 路径](../artifacts/pick_failure_retest_20261105T164425/results.json)
- [汇总与完整性检查](../artifacts/pick_failure_retest_20261105T164425/finalized.json)
- [精确 seed、原输入与启动命令](../artifacts/pick_failure_retest_20261105T164425/launch.json)
- [冻结代码摘要](../artifacts/pick_failure_retest_20261105T164425/source_manifest.json)
- [代表样本：几何与关节检查对照](../artifacts/pick_failure_retest_20261105T164425/diagnostics/replanned.json)
- [外部高处过渡段检查](../artifacts/pick_failure_retest_20261105T164425/diagnostics/high_segment_checks.json)

本轮没有为了使实验通过而修改控制逻辑或实际到位标准。结果表明预抓取和部分筐内前伸有改善，但外部前伸及部分后续环节仍未解决。
