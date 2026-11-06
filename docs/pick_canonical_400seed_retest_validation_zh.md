# 外部、筐内抓取400 seed canonical复测结果

完整复测已完成，合计严格通过 **239/400（59.75%）**。两类各200 seed，准备、初始化和执行失败全部保留在分母中。

|任务|运行成功|严格验收|上一轮严格验收|变化|
|---|---:|---:|---:|---:|
|外部|122/200|122/200（61.0%）|97/200（48.5%）|+12.5个百分点|
|筐内|117/200|117/200（58.5%）|118/200（59.0%）|-0.5个百分点|

## 设置和版本

- seed 0–199；外部GPU 0、1，筐内GPU 2、3，每卡请求100 seed并行环境。未等待同卡已有任务结束。
- canonical无相机，不录像、不补图；每seed最多5000步，执行到成功或失败，保留一次掉落重试。
- 本轮主要改动：统一初始化并保持支撑物；闭合沿用开门1N有效接触和5帧记忆；首次比较原轴向及≤20°倾斜、选择最大进入深度，并拒绝同时小于3cm和物体该轴尺度1/4的浅进入。筐内拨物仍未实现。
- 使用当前采样重新生成场景，没有沿用旧的准备拒绝记录。初始化重采样规则改变，因此本轮不是只改变单一参数、固定全部初始摆放的对照。

## 分卡结果

|任务|GPU|请求|运行成功|严格通过|
|---|---:|---:|---:|---:|
|外部|0|100|62|62|
|外部|1|100|60|60|
|筐内|2|100|62|62|
|筐内|3|100|55|55|

## 最终失败分布

|阶段|外部|筐内|上一轮外部|上一轮筐内|
|---|---:|---:|---:|---:|
|初始化/准备|28|0|50|0|
|预抓取|19|5|21|4|
|前伸|16|52|4|22|
|闭合|0|1|27|49|
|抬起|12|25|1|6|
|保持|0|0|0|1|
|恢复|2|0|0|0|
|靠近|1|0|0|0|

### 外部具体失败原因

|阶段与原因|数量|
|---|---:|
|初始化阶段未通过（含重采样耗尽）|25|
|预抓取到位超时|16|
|抬起脱落，重试未能完成|11|
|前伸到位超时|9|
|全部轴向均无可行前伸深度|5|
|预抓取时发生非足部异常场景碰撞|3|
|采样未找到可用初始场景|3|
|前伸时发生非足部异常场景碰撞|2|
|恢复等待或到位超时|2|
|靠近时发生非足部异常场景碰撞|1|
|抬起到位超时|1|

这 25 个进一步分为：22 个在初始化中重采样耗尽、2 个最终稳定检查未过、1 个最终支撑和稳定检查未过。22 个此前均有稳定检查未过记录，但不等于物体一直在动。2026-11-05 补充了[四个代表 seed 的初始化 debug 视频](pick_initialization_failure_debug_zh.md)，将真实掉落、机身坐标影响和干扰物支撑异常分开说明；这是重新仿真，未改写本轮 canonical 结果。

### 筐内具体失败原因

|阶段与原因|数量|
|---|---:|
|进入深度不足（同时小于3cm及物体轴向尺度1/4）|20|
|抬起脱落，重试未能完成|17|
|全部轴向均无可行前伸深度|16|
|前伸到位超时|14|
|抬起到位超时|8|
|预抓取到位超时|5|
|闭合验收超时|1|
|目标或机身超出背筐安全边界|1|
|前伸时发生非足部异常场景碰撞|1|

## 主要变化

外部初始化/准备失败从50降到28，闭合失败从27降到0；预抓取仍有19个失败，前伸16、抬起12。筐内闭合失败从49降到1，但前伸从22增至52、抬起从6增至25，最终成功率下降0.5个百分点。前伸新增的20个进入过浅拒绝属于本轮要求的失败判定，尚未实现后续拨物。

外部通过初始化后成功率为122/172（70.9%），上一轮为97/150（64.7%）。这些只是本轮样本的阶段统计，初始化重采样与多项改动同时存在，不能据此单独量化某一个改动的贡献。

## 一次掉落重试

|任务|使用重试的样本|重试后最终成功|
|---|---:|---:|
|外部|28|14|
|筐内|47|20|

失败表统计最终失败阶段；首次脱落后重试成功的样本仍计成功。

## 耗时

|任务|本轮完整批次墙钟|上一轮墙钟|
|---|---:|---:|
|外部|2205秒|1451秒|
|筐内|2614秒|1447秒|

墙钟包括准备、环境加载、初始化、控制、规划和数据写出；外部这里只统计修正后的完整重跑，不包含下述被中止的外部首批。两类与同卡已有任务并行，上表不是纯GPU核函数性能对比。

## 实验发现并修正：同层地面编号误拒绝

外部首批初始化有84个拒绝涉及支撑物编号。检查发现，原场景地板与仿真补充地面在同一高度重叠，光线命中编号切换会被当成换了支撑物；这些编号差异均发生在地面上。

修正为：两次均命中地面且高度差小于2cm，允许它们作为同层地面的别名；家具仍严格比较具体实例，不同高度地面不合并。30项初始化回归测试通过。只中止并重跑本任务外部两卡，筐内与其他GPU任务保持运行。外部修正版197个物理场景有172个通过初始化、25个拒绝，另有3个准备失败；未再出现地面编号误拒绝。

最终外部200 seed来自修正后的完整重跑，筐内200 seed来自最初批次；该修正只作用于外部初始化。被中止外部首批不计入成功率，其目录和记录另行保留。

## 关注样本

|任务/seed|物体|最终结果|失败阶段/原因|重试次数|
|---|---|---|---|---:|
|外部/80|018_plum|失败|MOVE_TO_GRASP / stage_acceptance_timeout|0|
|外部/102|gso_Perricone_MD_Face_Finishing_Moisturizer|成功|— / —|1|
|筐内/126|016_pear|失败|LIFT_OBJECT / object_lost_from_gripper|1|
|筐内/98|gso_Kong_Puppy_Teething_Rubber_Small_Pink|成功|— / —|0|
|筐内/128|gso_Schleich_Bald_Eagle|失败|LIFT_OBJECT / object_lost_from_gripper|1|
|筐内/12|012_strawberry|失败|AXIAL_INSERT / no_bilateral_depth_with_root_and_support_clearance|0|

## 数据与可复核记录

- [逐seed CSV](../artifacts/pick_canonical_retest_20261104T204322/seed_results.csv) · [统计JSON](../artifacts/pick_canonical_retest_20261104T204322/results.json)。
- [启动参数](../artifacts/pick_canonical_retest_20261104T204322/launch.json) · [最终目录](../artifacts/pick_canonical_retest_20261104T204322/run_roots.json)。
- [筐内/首批源码快照](../artifacts/pick_canonical_retest_20261104T204322/source_snapshot.tar.gz) · [外部最终源码快照](../artifacts/pick_canonical_retest_20261104T204322/external_round2_source_snapshot.tar.gz)。
- [地面别名修正差异](../artifacts/pick_canonical_retest_20261104T204322/external_ground_alias_fix.patch) · [中止首批原因](../artifacts/pick_canonical_retest_20261104T204322/external_superseded.json)。
- 外部：[完整验收报告](../datasets/pick/canonical/auto_open_pick_external_v1_seeds0-199_canonical_no_camera_20261104T211305/acceptance_report.json) · [分卡记录](../datasets/pick/canonical/auto_open_pick_external_v1_seeds0-199_canonical_no_camera_20261104T211305/rank_assignment.json)。
- 筐内：[完整验收报告](../datasets/pick/canonical/auto_open_pick_basket_v1_seeds0-199_canonical_no_camera_20261104T204323/acceptance_report.json) · [分卡记录](../datasets/pick/canonical/auto_open_pick_basket_v1_seeds0-199_canonical_no_camera_20261104T204323/rank_assignment.json)。

## 完整性核对

两类各200个唯一seed，四卡各100个请求，分卡无重复、无遗漏；400份最终summary均与严格验收结果一致。

[最终完整性核对](../artifacts/pick_canonical_retest_20261104T204322/final_integrity_check.json)。

外部重跑启动后有以下文件发生变化，原始快照和哈希清单均已保留：`gr00t/rl/auto_open/cli.py`、`gr00t/rl/auto_open/control.py`、`gr00t/rl/auto_open/runtime.py`、`gr00t/rl/auto_open/tensor_fsm.py`、`gr00t/rl/auto_open/tensor_stage_planning.py`、`gr00t/rl/scripts/doorman_auto_open.py`、`gr00t/rl/scripts/run_auto_open.sh`。

## 并行编辑导致的启动脚本收尾异常

两批都已打印“AutoOpen none phase completed”并生成完整manifest和200条严格验收记录，随后共享`run_auto_open.sh`在运行期间被并行编辑，正在运行的shell在第539行续读时发生语法错误。当前文件单独执行`bash -n`通过；问题发生在运行中的脚本文件发生变化。不能把这次shell退出描述为正常返回0。

已按各批启动时的冻结快照补齐`workflow_source.json`，重新核对200个seed与通过列表。启动源码指纹按原脚本的文件列表、容器路径及sha256sum规则重建；快照列表之外的3个旧文件确认修改时间早于实验启动。未重新运行物理仿真，未修改成功/失败标签或验收报告。抓取专用模块在外部最终重跑启动后未变化；共享入口/开门模块的并行变动列表见完整性记录。

[收尾恢复记录](../artifacts/pick_canonical_retest_20261104T204322/launcher_completion_recovery.json)。
