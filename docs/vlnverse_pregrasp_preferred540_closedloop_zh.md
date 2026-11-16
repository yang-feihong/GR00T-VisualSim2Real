# VLNVerse 400 seed：截至预抓位的闭环实验

**预抓完成 265/400，累计成功率 66.25%。**

本轮复用上一轮优先540门池的推门200、拉门200个seed；逐seed门资产一致。四卡各一个持久仿真进程、100环境单批并行。

**截止阶段为 `MOVE_TO_PREGRASP` 原有验收完成，随后直接成功结束，不进入张爪或把手操作。** 这是前缀成功率，不是完整开门成功率。

|方向|总数|通过Approach|完成预抓|累计成功率|Approach通过后的预抓成功率|
|---|---:|---:|---:|---:|---:|
|推门|200|190|107|53.50%|56.32%|
|拉门|200|192|158|79.00%|82.29%|
|合计|400|382|265|66.25%|69.37%|

## 失败分类

|失败原因（原始运行字段）|推门|拉门|
|---|---:|---:|
|`approach_handle_acceptance_timeout`|0|1|
|`approach_no_predicted_collision_free_pose_and_route_after_50_samples`|10|7|
|`pregrasp_no_reachable_pitch`|61|7|
|`pregrasp_path_planning_failed`|22|27|

|路径失败细分|推门|拉门|
|---|---:|---:|
|共享有限搜索未找到路线|22|26|
|重采样后碰撞预检拒绝|0|1|

预抓俯仰候选可达性筛选失败（47）发生于原候选族验证；路径规划失败（40）的具体来源已按运行诊断细分到上表，不能将它们全部写成实际碰撞；共享有限搜索未找到路线也不证明不存在可行路线。本轮没有预抓执行验收超时；预抓失败均发生在执行前的候选筛选或路线校验。

代码与范围：预抓终点选择不变；共享EE路网按固定底座预测，双夹爪OBB检查门板／把手／门框／房间，保留起始接触退出规则。原2mm／0.025rad下发采样后再次检查几何，再沿用原IK和执行验收；其余阶段策略未修改。

运行完成要求：400条逐seed元数据与标准数据分片全部落盘，两批启动器均退出0；不把启动异常计为任务失败。原始失败阶段在路径规划前失败时可能仍记录为 `APPROACH_HANDLE`，本表按具体失败原因归入预抓规划；Approach通过数使用成功、预抓专用失败码或执行阶段记录计算。

[逐seed结果与未满足条件](../datasets/auto_open/analysis/pregrasp_preferred540_closedloop_20261113/final_report.json) · [运行配置与源码归档](../datasets/auto_open/analysis/pregrasp_preferred540_closedloop_20261113/plan.json) · [源码与选门一致性](../datasets/auto_open/analysis/pregrasp_preferred540_closedloop_20261113/source_consistency_receipt.json)

## 失败逐seed清单

|方向|seed|场景|门|失败原因|记录的失败阶段|
|---|---:|---|---|---|---|
|拉门|13|kujiale_0199|D5|`pregrasp_path_planning_failed`|APPROACH_HANDLE|
|拉门|18|kujiale_0199|D3|`approach_no_predicted_collision_free_pose_and_route_after_50_samples`|APPROACH_HANDLE|
|拉门|27|kujiale_0200|D7|`pregrasp_path_planning_failed`|APPROACH_HANDLE|
|拉门|30|kujiale_0200|D6|`pregrasp_path_planning_failed`|APPROACH_HANDLE|
|拉门|32|kujiale_0200|D4|`pregrasp_path_planning_failed`|APPROACH_HANDLE|
|拉门|35|kujiale_0200|D4|`approach_no_predicted_collision_free_pose_and_route_after_50_samples`|APPROACH_HANDLE|
|拉门|37|kujiale_0200|D4|`approach_no_predicted_collision_free_pose_and_route_after_50_samples`|APPROACH_HANDLE|
|拉门|38|kujiale_0200|D7|`pregrasp_path_planning_failed`|APPROACH_HANDLE|
|拉门|39|kujiale_0200|D4|`pregrasp_path_planning_failed`|APPROACH_HANDLE|
|拉门|47|kujiale_0252|D3|`pregrasp_path_planning_failed`|APPROACH_HANDLE|
|拉门|49|kujiale_0252|D3|`pregrasp_path_planning_failed`|APPROACH_HANDLE|
|拉门|56|kujiale_0252|D3|`pregrasp_path_planning_failed`|APPROACH_HANDLE|
|拉门|58|kujiale_0252|D3|`pregrasp_path_planning_failed`|APPROACH_HANDLE|
|拉门|69|kujiale_0221|D18|`pregrasp_path_planning_failed`|APPROACH_HANDLE|
|拉门|75|kujiale_0221|D18|`pregrasp_path_planning_failed`|APPROACH_HANDLE|
|拉门|82|kujiale_0182|D5|`pregrasp_path_planning_failed`|APPROACH_HANDLE|
|拉门|84|kujiale_0182|D10|`pregrasp_path_planning_failed`|APPROACH_HANDLE|
|拉门|90|kujiale_0182|D5|`pregrasp_path_planning_failed`|APPROACH_HANDLE|
|拉门|100|kujiale_0218|D3|`pregrasp_path_planning_failed`|APPROACH_HANDLE|
|拉门|105|kujiale_0218|D3|`approach_no_predicted_collision_free_pose_and_route_after_50_samples`|APPROACH_HANDLE|
|拉门|108|kujiale_0218|D3|`pregrasp_path_planning_failed`|APPROACH_HANDLE|
|拉门|111|kujiale_0218|D3|`approach_no_predicted_collision_free_pose_and_route_after_50_samples`|APPROACH_HANDLE|
|拉门|112|kujiale_0218|D3|`pregrasp_path_planning_failed`|APPROACH_HANDLE|
|拉门|115|kujiale_0218|D8|`pregrasp_path_planning_failed`|APPROACH_HANDLE|
|拉门|117|kujiale_0218|D3|`approach_no_predicted_collision_free_pose_and_route_after_50_samples`|APPROACH_HANDLE|
|拉门|120|kujiale_0096|D3|`pregrasp_path_planning_failed`|APPROACH_HANDLE|
|拉门|122|kujiale_0096|D8|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|拉门|123|kujiale_0096|D3|`pregrasp_path_planning_failed`|APPROACH_HANDLE|
|拉门|129|kujiale_0096|D3|`pregrasp_path_planning_failed`|APPROACH_HANDLE|
|拉门|130|kujiale_0096|D3|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|拉门|131|kujiale_0096|D3|`approach_no_predicted_collision_free_pose_and_route_after_50_samples`|APPROACH_HANDLE|
|拉门|133|kujiale_0096|D3|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|拉门|134|kujiale_0096|D8|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|拉门|135|kujiale_0096|D8|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|拉门|136|kujiale_0096|D3|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|拉门|137|kujiale_0096|D8|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|拉门|142|kujiale_0082|D3|`pregrasp_path_planning_failed`|APPROACH_HANDLE|
|拉门|147|kujiale_0082|D1|`pregrasp_path_planning_failed`|APPROACH_HANDLE|
|拉门|166|kujiale_0070|D2|`pregrasp_path_planning_failed`|APPROACH_HANDLE|
|拉门|171|kujiale_0070|D2|`pregrasp_path_planning_failed`|APPROACH_HANDLE|
|拉门|173|kujiale_0070|D3|`pregrasp_path_planning_failed`|APPROACH_HANDLE|
|拉门|192|kujiale_0219|D6|`approach_handle_acceptance_timeout`|APPROACH_HANDLE|
|推门|0|kujiale_0199|D5|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|1|kujiale_0199|D6|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|7|kujiale_0199|D5|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|8|kujiale_0199|D6|`approach_no_predicted_collision_free_pose_and_route_after_50_samples`|APPROACH_HANDLE|
|推门|9|kujiale_0199|D3|`approach_no_predicted_collision_free_pose_and_route_after_50_samples`|APPROACH_HANDLE|
|推门|10|kujiale_0199|D5|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|11|kujiale_0199|D5|`approach_no_predicted_collision_free_pose_and_route_after_50_samples`|APPROACH_HANDLE|
|推门|12|kujiale_0199|D6|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|18|kujiale_0199|D3|`pregrasp_path_planning_failed`|APPROACH_HANDLE|
|推门|25|kujiale_0200|D4|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|26|kujiale_0200|D7|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|32|kujiale_0200|D4|`approach_no_predicted_collision_free_pose_and_route_after_50_samples`|APPROACH_HANDLE|
|推门|38|kujiale_0200|D7|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|47|kujiale_0252|D3|`pregrasp_path_planning_failed`|APPROACH_HANDLE|
|推门|49|kujiale_0252|D3|`pregrasp_path_planning_failed`|APPROACH_HANDLE|
|推门|56|kujiale_0252|D3|`pregrasp_path_planning_failed`|APPROACH_HANDLE|
|推门|60|kujiale_0221|D18|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|61|kujiale_0221|D18|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|62|kujiale_0221|D18|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|63|kujiale_0221|D18|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|64|kujiale_0221|D18|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|65|kujiale_0221|D18|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|66|kujiale_0221|D18|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|67|kujiale_0221|D18|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|68|kujiale_0221|D18|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|69|kujiale_0221|D18|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|70|kujiale_0221|D18|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|71|kujiale_0221|D18|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|72|kujiale_0221|D18|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|73|kujiale_0221|D18|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|74|kujiale_0221|D18|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|75|kujiale_0221|D18|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|76|kujiale_0221|D18|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|77|kujiale_0221|D18|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|78|kujiale_0221|D18|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|79|kujiale_0221|D18|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|80|kujiale_0182|D10|`approach_no_predicted_collision_free_pose_and_route_after_50_samples`|APPROACH_HANDLE|
|推门|85|kujiale_0182|D10|`pregrasp_path_planning_failed`|APPROACH_HANDLE|
|推门|89|kujiale_0182|D10|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|90|kujiale_0182|D5|`pregrasp_path_planning_failed`|APPROACH_HANDLE|
|推门|94|kujiale_0182|D5|`pregrasp_path_planning_failed`|APPROACH_HANDLE|
|推门|96|kujiale_0182|D9|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|100|kujiale_0218|D3|`approach_no_predicted_collision_free_pose_and_route_after_50_samples`|APPROACH_HANDLE|
|推门|101|kujiale_0218|D8|`approach_no_predicted_collision_free_pose_and_route_after_50_samples`|APPROACH_HANDLE|
|推门|102|kujiale_0218|D3|`pregrasp_path_planning_failed`|APPROACH_HANDLE|
|推门|103|kujiale_0218|D8|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|104|kujiale_0218|D3|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|105|kujiale_0218|D3|`pregrasp_path_planning_failed`|APPROACH_HANDLE|
|推门|106|kujiale_0218|D8|`pregrasp_path_planning_failed`|APPROACH_HANDLE|
|推门|108|kujiale_0218|D3|`pregrasp_path_planning_failed`|APPROACH_HANDLE|
|推门|110|kujiale_0218|D3|`approach_no_predicted_collision_free_pose_and_route_after_50_samples`|APPROACH_HANDLE|
|推门|111|kujiale_0218|D3|`approach_no_predicted_collision_free_pose_and_route_after_50_samples`|APPROACH_HANDLE|
|推门|112|kujiale_0218|D3|`pregrasp_path_planning_failed`|APPROACH_HANDLE|
|推门|114|kujiale_0218|D8|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|115|kujiale_0218|D8|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|117|kujiale_0218|D3|`approach_no_predicted_collision_free_pose_and_route_after_50_samples`|APPROACH_HANDLE|
|推门|118|kujiale_0218|D3|`pregrasp_path_planning_failed`|APPROACH_HANDLE|
|推门|120|kujiale_0096|D3|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|122|kujiale_0096|D8|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|123|kujiale_0096|D3|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|125|kujiale_0096|D3|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|126|kujiale_0096|D3|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|127|kujiale_0096|D3|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|128|kujiale_0096|D3|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|129|kujiale_0096|D3|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|130|kujiale_0096|D3|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|131|kujiale_0096|D3|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|133|kujiale_0096|D3|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|134|kujiale_0096|D8|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|135|kujiale_0096|D8|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|136|kujiale_0096|D3|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|137|kujiale_0096|D8|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|138|kujiale_0096|D3|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|139|kujiale_0096|D8|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|145|kujiale_0082|D4|`pregrasp_path_planning_failed`|APPROACH_HANDLE|
|推门|151|kujiale_0082|D4|`pregrasp_path_planning_failed`|APPROACH_HANDLE|
|推门|153|kujiale_0082|D3|`pregrasp_path_planning_failed`|APPROACH_HANDLE|
|推门|154|kujiale_0082|D1|`pregrasp_path_planning_failed`|APPROACH_HANDLE|
|推门|163|kujiale_0070|D3|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|164|kujiale_0070|D2|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|165|kujiale_0070|D3|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|167|kujiale_0070|D3|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|170|kujiale_0070|D3|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|171|kujiale_0070|D2|`pregrasp_path_planning_failed`|APPROACH_HANDLE|
|推门|173|kujiale_0070|D3|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|179|kujiale_0070|D3|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|180|kujiale_0219|D4|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|182|kujiale_0219|D4|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|
|推门|183|kujiale_0219|D8|`pregrasp_path_planning_failed`|APPROACH_HANDLE|
|推门|184|kujiale_0219|D4|`pregrasp_path_planning_failed`|APPROACH_HANDLE|
|推门|187|kujiale_0219|D6|`pregrasp_path_planning_failed`|APPROACH_HANDLE|
|推门|188|kujiale_0219|D8|`pregrasp_path_planning_failed`|APPROACH_HANDLE|
|推门|198|kujiale_0219|D8|`pregrasp_no_reachable_pitch`|APPROACH_HANDLE|

400条输出全部落盘，两批启动器退出码均为0；运行期间源码指纹未变，逐seed选门400/400与上一轮一致。本批两处派生缓存均已由启动器清理。
