# 当前修改后的400 seed完整验证

> 后续已增加抬起连续转腕：[7例原状态复算、9例物理复测及新视频](pick_lift_rotation_validation_zh.md)。下文400 seed是这项修改前的对照结果，不据定向复测改写283/400统计。

更新：2026-11-06 14:18。本文只分析13:40启动、两类数据时间戳均为`20261106T134045`的最终同版本实验。外部/筐内各200 seed，每类两张卡、每卡100环境并行canonical，无相机，最大5000步。未拼接中间实验。

|任务|对照轮次|本轮严格成功|新增成功|原成功退步|净变化|
|---|---:|---:|---:|---:|---:|
|外部|138/200|148/200|22|12|+10|
|筐内|124/200|135/200|16|5|+11|
|合计|262/400（65.5%）|283/400（70.75%）|38|17|+21|

所有400个seed都有最终记录；两类主流程均退出0，控制成功数与严格数据验收成功数一致。源码冻结于`artifacts/pick_system_fixes_400_20261106T134044/source`，四个rank运行来源一致，冻结源码与11份机器人USD未变。修改留在工作区，未暂存。

## 149为什么拒绝，以及现在怎样

旧149起点继承了约5mm位置误差和0.013rad姿态误差，位置超过4mm规划标准；不是已证明被环境挡住。原轨迹在旧状态离线复算已从拒绝变为通过。本轮外部149：**成功**，重试1次。

抓取运动阶段允许有限的已有起点误差在前5cm内逐渐消退：起点位置误差最多12mm、姿态误差最多0.06rad；正常姿态求解精度仍计入衔接容差，终点恢复4mm/1e-4rad，关节限位不放宽。低处前伸反馈保留。近障碍原始起点未穿透时，可沿间隙逐渐增大的路径退开，前3cm内恢复6mm间隙，终点6mm；不允许把任意新路点当作可逃离的起点。

## 本轮各项修改的效果与边界

|修改|实际检查与结论|
|---|---|
|倾斜与前伸方向分开|俯抓水平对准后竖直向下；侧抓在垂直于原水平前伸方向的平面内对准后水平前伸；检查/执行同一参考，原反馈保留。|
|重试保持张爪|恢复后不强制先合再开；逐seed开度及重试入口控制记录见阶段检查。|
|靠近双阈值|10cm/0.15rad触发，进入2cm/0.05rad停车；停车后允许外阈值内稳定。72旧状态控制检查消除了瞬间底盘指令；本轮实际结果见下表与新视频。|
|目标和验收分离|规划净抬升至少100mm、离地至少300mm；验收至少90mm、290mm；删除物体底部高过筐沿的要求。|
|起点可连续离开|覆盖预抓取、对准、前伸、抬起、恢复的发布检查，不在第0点强求消除已有误差；终点和关节约束保留。|
|恢复阶段精确点位误拦|轨迹完成、实际EE至少30cm、实际间隙至少6mm、张爪与稳定性满足后允许重试；不再要求落到任意恢复参考点12mm以内。|

外部检查到187份最终前伸规划：对准轴向偏移最大0.034704mm，前伸横向偏移最大0.071264mm。与对照轮次初始场景描述不一致的seed：无。

筐内检查到199份最终前伸规划：对准轴向偏移最大0.000000mm，前伸横向偏移最大0.000000mm。与对照轮次初始场景描述不一致的seed：无。

审计中11个已安全退开却被精确恢复点位阻塞的案例，本轮进入后续重新抓取的有11个（29、50、83、86、117、122、159、163、164、165、181）；最终成功5个。阶段恢复通过不计为整任务成功。

|案例|本轮结果|实际记录|
|---|---|---|
|外部149|成功|重试1次；末次抬升终态净升110.17mm|
|外部72|抬起失败：precomputed_arm_trajectory_unreachable|重试0次；抬起规划拒绝，未执行抬起|
|筐内53|成功|重试0次；末次抬升终态净升98.42mm|
|筐内10|抬起失败：object_lost_from_gripper|重试1次；末次抬升终态净升0.46mm|
|筐内58|抬起失败：object_lost_from_gripper|重试1次；末次抬升终态净升1.76mm|
|外部122|成功|重试1次；末次抬升终态净升294.09mm|

外部本轮成功中，最终高度记录未满足旧100mm净升/300mm离地标准的seed：27、61、130；其中属于新增成功的是27、61、130。

筐内本轮成功中，最终高度记录未满足旧100mm净升/300mm离地标准的seed：24、53、160；其中属于新增成功的是53。

因此成功率变化同时包含控制改进和用户要求的验收规则调整，不能全部归为规划算法提高；也未通过放宽夹持/终端保持来伪造成功。本轮成功但未满足旧6mm筐沿要求的seed：无。

## 失败、退步和仍未解决的内容

|最终失败阶段|外部对照→本轮|筐内对照→本轮|
|---|---:|---:|
|初始化|9 → 9|0 → 0|
|机器狗靠近|9 → 0|0 → 0|
|预抓取|5 → 4|1 → 1|
|前伸|14 → 14|41 → 34|
|闭合|0 → 4|0 → 0|
|抬起|20 → 18|32 → 29|
|保持|0 → 0|2 → 1|
|掉落恢复|5 → 3|0 → 0|


外部新增成功（22）：9、16、24、27、29、41、45、61、66、79、81、83、85、100、118、130、133、141、149、151、182、183。

外部原成功退步（12）：55、63、84、86、108、117、139、142、159、169、176、193。

筐内新增成功（16）：0、5、6、9、18、31、32、36、39、41、53、72、114、127、130、136。

筐内原成功退步（5）：20、37、58、87、142。

|任务/seed|本轮最终失败|逐帧证据|
|---|---|---|
|外部55|抬起失败：object_lost_from_gripper|第1次物体最高升15.1mm、EE升20.8mm；第2次物体最高升190.0mm、EE升199.5mm|
|外部63|抬起失败：precomputed_arm_trajectory_unreachable|见逐seed规划与验收记录；不能据失败标签判定物理无解|
|外部84|抬起失败：object_lost_from_gripper|第1次物体最高升158.5mm、EE升169.6mm；第2次物体最高升203.6mm、EE升214.7mm|
|外部86|抬起失败：object_lost_from_gripper|第1次物体最高升5.3mm、EE升20.4mm；第2次物体最高升59.6mm、EE升79.1mm|
|外部108|抬起失败：object_lost_from_gripper|第1次物体最高升47.3mm、EE升56.9mm；第2次物体最高升34.3mm、EE升43.4mm|
|外部117|抬起失败：object_lost_from_gripper|第1次物体最高升5.7mm、EE升16.7mm；第2次物体最高升4.5mm、EE升15.8mm|
|外部139|闭合失败：unexpected_nonfoot_scene_contact_over_20N_for_3_frames|第1次物体最高升54.4mm、EE升64.6mm；unexpected_scene_contact_n单独阻塞9帧；fixed_jaw_contact_age_frames单独阻塞2帧；moving_jaw_contact_age_frames单独阻塞3帧；gripper_speed_rad_s单独阻塞81帧|
|外部142|抬起失败：object_lost_from_gripper|第1次物体最高升18.4mm、EE升25.0mm；第2次物体最高升52.6mm、EE升62.4mm|
|外部159|前伸失败：precomputed_arm_trajectory_unreachable|第1次物体最高升10.3mm、EE升20.1mm|
|外部169|前伸失败：precomputed_arm_trajectory_unreachable|axial_motion_started单独阻塞1帧|
|外部176|抬起失败：object_lost_from_gripper|第1次物体最高升50.4mm、EE升59.4mm；第2次物体最高升12.8mm、EE升20.6mm|
|外部193|前伸失败：stage_acceptance_timeout|第1次物体最高升216.4mm、EE升226.2mm；low_target_actual_height_error_m单独阻塞22帧；axial_motion_started单独阻塞1帧|
|筐内20|抬起失败：object_lost_from_gripper|第1次物体最高升0.7mm、EE升14.9mm；第2次物体最高升5.9mm、EE升22.4mm|
|筐内37|保持失败：object_lost_from_gripper|第1次物体最高升11.5mm、EE升17.3mm；第2次物体最高升110.9mm、EE升111.0mm；object_pose_stable单独阻塞16帧|
|筐内58|抬起失败：object_lost_from_gripper|第1次物体最高升17.8mm、EE升27.9mm；第2次物体最高升107.3mm、EE升109.7mm；path_complete单独阻塞47帧|
|筐内87|抬起失败：object_lost_from_gripper|第1次物体最高升39.5mm、EE升47.8mm；第2次物体最高升26.3mm、EE升32.1mm|
|筐内142|抬起失败：object_lost_from_gripper|第1次物体最高升64.6mm、EE升70.7mm；第2次物体最高升23.6mm、EE升40.0mm|

逐帧复核的重点结论：

- 外部149本轮一次重试后成功；72已通过前伸和闭合，抬起预计算轨迹在第162个采样点出现求解大误差而被拒绝，未实际执行抬起。63在抬起第178点、169在对准第287点拒绝，均不是第0点误拦。72、63、169仍属于当前在线规划/求解没有给出可执行路径，不能据此判定必须拨物。
- 43次外部重试靠近的底盘指令全程为零；入口q5目标变化最大约0.000035rad，旧72瞬时约0.215rad的重规划跳变未在这些重试出现。本轮未动态覆盖“重试时已超外阈值”的分支，该分支由状态机测试覆盖。
- 原11个安全恢复精确点位误拦案例全部进入重试；最终成功29、50、83、122、164。86、117、165、181随后失去夹持，159前伸轨迹求解拒绝，163前伸到位超时。不能把11个恢复通过写成救回11个完整任务。
- 筐内53前伸阶段目标双指接触力记录均为零，完整抓取通过，终态净升98.42mm；10的两次抬起均未持续带动物体，第二次最高只升7.34mm，当前已不是旧高度验收超时。
- 筐内58第二次曾升107.35mm，随后回落；37第二次曾升110.95mm，在保持时回落。142两次最高约64.57/23.57mm，20约0.70/5.94mm，87约39.49/26.27mm。这5个退步不是单纯精度门槛造成的失败，必须继续解决持物稳定性。
- 外部84对比补修前的同场景记录：首次掉落和恢复结束时间相同（1909、2063步），并非恢复提前。第1905帧物体位置先出现0.122mm分歧，底盘指令全程一致，机械臂目标首次微差到第2100帧才出现（约2.4e-7rad）；第二次闭合开始相差2帧。能确认实际重试夹持对微小状态变化敏感，尚无单项修改导致退步的因果证明，不能误归因于恢复验收。见[84逐帧差异证据](../artifacts/pick_system_fixes_400_20261106T134044/external84_divergence.json)。
- 筐内156由前伸轨迹拒绝推进到实际抬起后失去夹持，最终仍失败。解除前一阶段阻塞不等于抓取成功。


退步案例逐项核对同场景、阶段、物体与EE高度、接触记录。物体曾抬起后回落的案例属于实际持物失败，不能归因于严格高度门槛，也不能用恢复/预抓取通过替代成功。前伸未选出深度、预抓取/抬起候选被拒绝，只能说明当前候选与求解未通过，尚不能统一认定物理无解或必须拨物。

|任务|本轮最终失败原因|数量|
|---|---|---:|
|外部|LIFT_OBJECT: object_lost_from_gripper|15|
|外部|AXIAL_INSERT: no_bilateral_depth_with_root_and_support_clearance|8|
|外部|INITIALIZATION: initial_state_admission_failed|6|
|外部|MOVE_TO_GRASP: no_reachable_collision_free_pregrasp_route_after_position_search|4|
|外部|RECOVER_DROPPED_OBJECT: no_reachable_clear_drop_retreat|3|
|外部|INITIALIZATION: No valid initial scene in GPU placement batch|3|
|外部|AXIAL_INSERT: object_entry_below_3cm_and_quarter_axis_extent|2|
|外部|LIFT_OBJECT: precomputed_arm_trajectory_unreachable|2|
|外部|GRASP_OBJECT: stage_acceptance_timeout|2|
|外部|AXIAL_INSERT: precomputed_arm_trajectory_unreachable|2|
|外部|AXIAL_INSERT: stage_acceptance_timeout|2|
|外部|LIFT_OBJECT: unexpected_nonfoot_scene_contact_over_20N_for_3_frames|1|
|外部|GRASP_OBJECT: episode_step_budget_exhausted|1|
|外部|GRASP_OBJECT: unexpected_nonfoot_scene_contact_over_20N_for_3_frames|1|
|筐内|LIFT_OBJECT: object_lost_from_gripper|24|
|筐内|AXIAL_INSERT: no_bilateral_depth_with_root_and_support_clearance|22|
|筐内|AXIAL_INSERT: object_entry_below_3cm_and_quarter_axis_extent|12|
|筐内|LIFT_OBJECT: precomputed_arm_trajectory_unreachable|5|
|筐内|MOVE_TO_GRASP: no_reachable_collision_free_pregrasp_route_after_position_search|1|
|筐内|VERIFY_RETENTION: object_lost_from_gripper|1|

## 耗时与次生问题

|任务|对照耗时|本轮耗时|变化|控制阶段最长50步间隔|
|---|---:|---:|---:|---:|
|外部|1792秒|1639秒|-8.5%|31.4秒|
|筐内|943秒|979秒|+3.8%|23.7秒|

耗时包含场景准备、初始化、执行及记录；最长50步间隔排除初始化到第1步的区间。共享GPU/CPU任务及视频回放可能影响墙钟时间，这组对比不是独占算法微基准。

本轮审计过程中修正了内阈值反复启动、近30cm补偿释放路径超容量、前伸阶段起点残差衔接、恢复点位精度误拦。超容量按seed隔离，不用CUDA全批断言。最终批次无CUDA错误或轨迹容量失败；202项相关测试通过。中途诊断与中止数据均未纳入上表。

## 最新视频

六段全部从本轮canonical的物理状态记录补图，不推进物理；每个视角标seed/原控制帧号，另标仿真时间和阶段。每4控制帧采样、12.5fps，按原速度播放，覆盖至该记录末尾。逐帧解码、原记录SHA和恢复误差校验通过。渲染测试完成后Isaac卸载发生退出异常，不能写成渲染进程正常退出；视频文件本身已独立完整解码验证。

### 外部149：成功

验证起点衔接修复，包含首次抬起、恢复、完整重试与最终结果。 原控制帧967～2224，片长25.20秒。

<video controls preload="metadata" width="100%" poster="../artifacts/pick_system_fixes_400_20261106T134044/videos/external_149/poster.jpg" src="../artifacts/pick_system_fixes_400_20261106T134044/videos/external_149/external_149_system_fix_six.mp4"></video>

[打开视频](../artifacts/pick_system_fixes_400_20261106T134044/videos/external_149/external_149_system_fix_six.mp4)

### 外部72：抬起失败：precomputed_arm_trajectory_unreachable

从本轮控制记录首帧开始，展示实际靠近及后续结果；不包含此前场景初始化。 原控制帧0～977，片长19.60秒。

<video controls preload="metadata" width="100%" poster="../artifacts/pick_system_fixes_400_20261106T134044/videos/external_72/poster.jpg" src="../artifacts/pick_system_fixes_400_20261106T134044/videos/external_72/external_72_system_fix_six.mp4"></video>

[打开视频](../artifacts/pick_system_fixes_400_20261106T134044/videos/external_72/external_72_system_fix_six.mp4)

### 筐内53：成功

从前伸前开始，展示对准、固定竖直前伸、闭合、抬起和保持。 原控制帧141～1096，片长19.12秒。

<video controls preload="metadata" width="100%" poster="../artifacts/pick_system_fixes_400_20261106T134044/videos/basket_53/poster.jpg" src="../artifacts/pick_system_fixes_400_20261106T134044/videos/basket_53/basket_53_system_fix_six.mp4"></video>

[打开视频](../artifacts/pick_system_fixes_400_20261106T134044/videos/basket_53/basket_53_system_fix_six.mp4)

### 筐内10：抬起失败：object_lost_from_gripper

从首次抬起前开始，包含两次尝试及最终结果。 原控制帧625～1450，片长16.56秒。

<video controls preload="metadata" width="100%" poster="../artifacts/pick_system_fixes_400_20261106T134044/videos/basket_10/poster.jpg" src="../artifacts/pick_system_fixes_400_20261106T134044/videos/basket_10/basket_10_system_fix_six.mp4"></video>

[打开视频](../artifacts/pick_system_fixes_400_20261106T134044/videos/basket_10/basket_10_system_fix_six.mp4)

### 筐内58：抬起失败：object_lost_from_gripper

检查先前退步的案例，展示首次抬起、恢复及第二次尝试。 原控制帧389～1492，片长22.08秒。

<video controls preload="metadata" width="100%" poster="../artifacts/pick_system_fixes_400_20261106T134044/videos/basket_58/poster.jpg" src="../artifacts/pick_system_fixes_400_20261106T134044/videos/basket_58/basket_58_system_fix_six.mp4"></video>

[打开视频](../artifacts/pick_system_fixes_400_20261106T134044/videos/basket_58/basket_58_system_fix_six.mp4)

### 外部122：成功

恢复流程检查案例，展示首次抬起后如何退开并重新抓取。 原控制帧1688～4220，片长50.72秒。

<video controls preload="metadata" width="100%" poster="../artifacts/pick_system_fixes_400_20261106T134044/videos/external_122/poster.jpg" src="../artifacts/pick_system_fixes_400_20261106T134044/videos/external_122/external_122_system_fix_six.mp4"></video>

[打开视频](../artifacts/pick_system_fixes_400_20261106T134044/videos/external_122/external_122_system_fix_six.mp4)

## 证据

[外部逐seed结果](../artifacts/pick_system_fixes_400_20261106T134044/external_results.json) · [筐内逐seed结果](../artifacts/pick_system_fixes_400_20261106T134044/basket_results.json) · [退步前后逐帧对比](../artifacts/pick_system_fixes_400_20261106T134044/regression_comparison.json) · [阶段效果检查](../artifacts/pick_system_fixes_400_20261106T134044/stage_effects_audit.json) · [耗时检查](../artifacts/pick_system_fixes_400_20261106T134044/runtime_audit.json) · [源码/资产一致性](../artifacts/pick_system_fixes_400_20261106T134044/source_audit.json) · [视频完整性](../artifacts/pick_system_fixes_400_20261106T134044/video_validation.json)
