# 当前版本完整取放评估：两组各200 seed

当前落放验收已取消外部预选落点半径8cm限制：实际落稳在正确支撑面上，即使偏离预选落点也通过支撑面验收。下列400seed统计为修改前实测结果，保留原始统计；其中21例仅因落点距离被拒收的情况，在当前规则下不再因此失败。尚未重跑后续退爪和复位，不能直接把这21例计为完整流程成功。

2026-11-11，四卡完成400个请求。两种任务各使用seed 0–199，每卡100个环境，完整流程10000控制步上限，无相机物理采集，记录物理末端及关节状态。场景采样、初始化和普通任务失败均计入分母，不使用替代seed。成功包含抓取、落放验收和最终返回中位，控制器成功数与严格数据验收数一致。

|任务|成功|失败|完整成功率|
|---|---:|---:|---:|
|外部抓取→筐内放置|107/200|93|**53.5%**|
|筐内抓取→外部放置|100/200|100|**50.0%**|
|合计|207/400|193|**51.75%**|

GPU0、1运行外部取→筐内放；GPU2、3运行筐内取→外部放。释放末端高度相对场景地面不低于30cm，背筐支撑高度参考实际筐底。现有放置搜索规则见[放置规划现状](pick_place_planning_zh.md)。

## 放置规划及执行到达情况

|任务|申请放置规划|端点、路径及发布检查通过|实际进入松爪|完整成功|
|---|---:|---:|---:|---:|
|外部取→筐内放|113|113（100%）|110|107|
|筐内取→外部放|131|127（96.9%）|125|100|
|合计|244|240（98.4%）|235|207|

每个请求按至少到达一次计数。240例规划通过的请求都只实际验算了1条完整路径；4例在端点筛选阶段没有合格候选，没有消耗完整路径搜索。有限候选没有通过不能证明场景确实无解。

156例未到放置规划；4例放置规划未通过；5例规划通过后未到松爪；235例到达松爪后有28例未完成后续验收或复位。当前整体成功率的主要损失已经发生在抓取、持物及松爪验收环节。

## 最终退出阶段

|最终退出阶段|外部取→筐内放|筐内取→外部放|
|---|---:|---:|
|场景采样／初始化|5|7|
|机器狗靠近／重试靠近|11|0|
|切换筐后准备|0|4|
|机械臂对准|4|1|
|前伸|9|0|
|闭合夹爪|33|12|
|抬升|15|3|
|抬升后保持|1|0|
|失物恢复／恢复入口|5|33|
|持物搬运|7|11|
|放置规划／到位|0|4|
|松爪落放验收|2|22|
|侧放后退爪|0|3|
|返回中位|1|0|
|合计|93|100|

每个请求只计一次。筐内组原日志有3例最终阶段写作 `FAILURE`，原因均为 `no_reachable_clear_drop_retreat`，表中归入“恢复入口”，原始标签仍保留在逐例数据中。最终阶段不能替代最初原因：例如对准接触后仍可能到抬升才退出，恢复退出前也可能先发生持物相对位移。

## 失败原因与独立问题

### 对准阶段目标接触：外部89

本轮381例具有可检查的对准阶段记录。外部89是唯一出现非零目标手指力的请求，固定指峰值约0.597N，其余可检查请求未检出该读数；相对机身单帧位移超过3mm的独立筛查也没有新增疑点。目标力来自目标过滤的物理接触传感器，因此不能因其低于1N就忽略。该例最终退出在抬升阶段，对准接触作为独立严重问题标注，不重复计入失败总数。

接触源帧为1591，该步目标平移约0.02mm，末端与发布位置的偏差约0.3mm。这里确认的是目标手指接触；该核查不能单凭手指传感器逐一排除其他机械臂部位的接触。

### 持物“失物”标签不等于已经脱落

现有失物判据是：物体相对夹爪的平移偏差达到15mm，连续10帧，随后进入最多一次恢复。它不要求先确认双指载荷已经消失。

筐内3在抬升时触发该判据：相对平移约15.2mm，双指仍有35.4／40.1N负载，触发前连续10帧都有双侧负载；物体参考点相对抬升开始还上升了约-0.6mm。该请求在恢复入口结束，原始记录止于触发帧，不能写成‘已经掉到地面’。另一方面，筐内1在实际失物事件时双指力已归零，两类证据在视频中分别呈现。

筐内恢复阶段／入口共有33例最终退出，其中17例触发物体中心离开背筐水平范围或机身安全范围条件，16例没有通过恢复退让规划。它们是恢复退出原因；判定前的相对位移、目标力和阶段记录保存在逐例证据中。

### 筐内取外部放的22例松爪验收

- **21例已经落稳在同一支撑面**：底面与实际支撑面间隙绝对值约0.5–3.3mm，速度小于0.003m/s，双指已经卸载；距预选落点的水平距离为83.4–147.2mm，超过现有半径8cm容差，所以没有通过 `placed_on_intended_support`。不能将其写成落到了错误支撑面。
- **另1例为筐内166**：支撑面身份一致，水平偏差48.3mm，目标速度很小，但几何验收计算的底面间隙约32.9mm，超过15mm。当前证据不足以把它解释成物体真实悬空，仍需核对物体碰撞几何与支撑参考。

本轮保留原验收结果。这21例在验收退出后没有继续完成复位，不能直接加回完整成功数。

### 外部取筐内放的2例松爪验收

外部27在开爪阶段仍有双侧对向负载，末时目标手指力约156／189N，未满足卸载及筐内支撑条件；外部96未满足筐内支撑条件。规划通过、开爪环境净空通过，并不保证被夹物体实际能脱离夹口并落稳。

### 前伸9例：7例不收敛，2例目标计算异常

外部20、87、106、134、142、146、192一直没有到达前伸终点，最终到10000步上限。它们末10秒实际运动跨度约94–283mm，结束时目标点位置误差约7–208mm；持续运动使1.5秒静止终止条件没有成立。按相同阈值重放末10秒观测，最长静止段约0.06–0.56秒，均未触发停止。

外部20的末10秒运动跨度约261mm，末时发布目标与实际位置相差约586mm，属于明显的反馈不收敛／振荡，不能只归为“检查次数耗尽”或“静止卡住”。这次测量期间没有修改前伸控制。

另2例为外部1、22的根部距离计算超过256次迭代，使用既有评估隔离将请求计为失败，不生成替代轨迹。外部22的球仍在约75cm高的家具上；冻结几何沿当前前伸直线0–60cm、每0.5mm复算，根部距离最小约17.3mm，未达到6mm目标，之后距离增大。该视频止于对准末段，没有实际前伸运动。

### 闭合、靠近、初始化及其他退出

- 闭合退出共45例（外部33、筐内12）：没有建立验收要求的持续双侧目标接触。典型筐内2体现单侧接触，逐例传感器力、接触持续帧和条件日志可查。
- 外部靠近退出11例：5例注视机械臂轨迹没有通过碰撞／可达性检查，3例恢复后的摆放没有允许的抓取模式，3例触发非足部场景接触判据。对准退出的外部4例为3例预抓取路线搜索未通过及1例场景接触；筐内对准1例为场景接触。这些阶段不按“前伸反馈失败”解释。
- 场景准备失败两组各5例，seed均为35、36、54、102、184。各自1000个几何候选中，家具支撑／平稳支撑筛选没有通过，所请求支撑类型的候选数为0；它们没有进入物理抓取。不能只写“尝试次数耗尽”。
- 另2例筐内物理初始化失败为46、125：最终阻断项都是非足部意外接触，力读数约46.2N和259.7N；物体支撑、15帧稳定等条件已通过。125的摆放姿态类别变化已按规则允许使用最终姿态，不是姿态类别导致拒绝。
- 外部197在抬升后保持阶段没有建立“双侧对向接触”条件；两侧力模长较大本身不足以证明该几何接触条件成立。外部103在回中位验收时机械臂／物体稳定条件未同时通过，末时目标世界速度约0.065m/s，超过0.03m/s标准。

## 典型视频

以下均从本轮原始物理记录恢复，不重新运行控制器或推进物理仿真。筐内取外部放时，两路目标侧／顶视角随目标转到前方，同时保留背筐视角。画面标明原始帧、时间、阶段及目标双指力；分段选段按源时间显示跳转。

### 外部0：完整成功

该请求完成完整取放；选段展示放置运动和松爪。

<video controls preload="metadata" width="100%" poster="../datasets/pick/analysis/pick_place_400_repaired_20261111/videos/external0/external0_success_poster.jpg">
  <source src="../datasets/pick/analysis/pick_place_400_repaired_20261111/videos/external0/external0_success.mp4" type="video/mp4">
  <a href="../datasets/pick/analysis/pick_place_400_repaired_20261111/videos/external0/external0_success.mp4">打开视频</a>
</video>

[打开原视频](../datasets/pick/analysis/pick_place_400_repaired_20261111/videos/external0/external0_success.mp4)

### 筐内0：完整成功

该请求完成完整取放；选段展示新的可达释放点运动和松爪。

<video controls preload="metadata" width="100%" poster="../datasets/pick/analysis/pick_place_400_repaired_20261111/videos/basket/basket0_success_poster.jpg">
  <source src="../datasets/pick/analysis/pick_place_400_repaired_20261111/videos/basket/basket0_success.mp4" type="video/mp4">
  <a href="../datasets/pick/analysis/pick_place_400_repaired_20261111/videos/basket/basket0_success.mp4">打开视频</a>
</video>

[打开原视频](../datasets/pick/analysis/pick_place_400_repaired_20261111/videos/basket/basket0_success.mp4)

### 外部89：对准阶段接触目标

固定指峰值约0.60N；最终抬升退出不掩盖这次对准接触。

<video controls preload="metadata" width="100%" poster="../datasets/pick/analysis/pick_place_400_repaired_20261111/videos/external89/external89_alignment_target_contact_poster.jpg">
  <source src="../datasets/pick/analysis/pick_place_400_repaired_20261111/videos/external89/external89_alignment_target_contact.mp4" type="video/mp4">
  <a href="../datasets/pick/analysis/pick_place_400_repaired_20261111/videos/external89/external89_alignment_target_contact.mp4">打开视频</a>
</video>

[打开原视频](../datasets/pick/analysis/pick_place_400_repaired_20261111/videos/external89/external89_alignment_target_contact.mp4)

### 筐内3：双指仍受力时触发失物判定

末帧双指约35／40N，相对平移超过15mm，记录在恢复入口结束。

<video controls preload="metadata" width="100%" poster="../datasets/pick/analysis/pick_place_400_repaired_20261111/videos/basket3_criterion/basket3_relative_drift_with_bilateral_load_poster.jpg">
  <source src="../datasets/pick/analysis/pick_place_400_repaired_20261111/videos/basket3_criterion/basket3_relative_drift_with_bilateral_load.mp4" type="video/mp4">
  <a href="../datasets/pick/analysis/pick_place_400_repaired_20261111/videos/basket3_criterion/basket3_relative_drift_with_bilateral_load.mp4">打开视频</a>
</video>

[打开原视频](../datasets/pick/analysis/pick_place_400_repaired_20261111/videos/basket3_criterion/basket3_relative_drift_with_bilateral_load.mp4)

### 筐内1：实际目标接触丢失

双指力归零，物体相对夹爪的位置明显偏离；与筐内3区别呈现。

<video controls preload="metadata" width="100%" poster="../datasets/pick/analysis/pick_place_400_repaired_20261111/videos/basket/basket1_object_loss_poster.jpg">
  <source src="../datasets/pick/analysis/pick_place_400_repaired_20261111/videos/basket/basket1_object_loss.mp4" type="video/mp4">
  <a href="../datasets/pick/analysis/pick_place_400_repaired_20261111/videos/basket/basket1_object_loss.mp4">打开视频</a>
</video>

[打开原视频](../datasets/pick/analysis/pick_place_400_repaired_20261111/videos/basket/basket1_object_loss.mp4)

### 筐内2：闭合接触未通过

没有建立持续双侧目标接触；分段覆盖闭合初段与退出前。

<video controls preload="metadata" width="100%" poster="../datasets/pick/analysis/pick_place_400_repaired_20261111/videos/basket/basket2_closing_contact_failure_poster.jpg">
  <source src="../datasets/pick/analysis/pick_place_400_repaired_20261111/videos/basket/basket2_closing_contact_failure.mp4" type="video/mp4">
  <a href="../datasets/pick/analysis/pick_place_400_repaired_20261111/videos/basket/basket2_closing_contact_failure.mp4">打开视频</a>
</video>

[打开原视频](../datasets/pick/analysis/pick_place_400_repaired_20261111/videos/basket/basket2_closing_contact_failure.mp4)

### 外部20：前伸不收敛

末段实际运动跨度较大，持续追加的命令未使实际位置收敛到规划终点。

<video controls preload="metadata" width="100%" poster="../datasets/pick/analysis/pick_place_400_repaired_20261111/videos/external20/external20_insertion_oscillation_poster.jpg">
  <source src="../datasets/pick/analysis/pick_place_400_repaired_20261111/videos/external20/external20_insertion_oscillation.mp4" type="video/mp4">
  <a href="../datasets/pick/analysis/pick_place_400_repaired_20261111/videos/external20/external20_insertion_oscillation.mp4">打开视频</a>
</video>

[打开原视频](../datasets/pick/analysis/pick_place_400_repaired_20261111/videos/external20/external20_insertion_oscillation.mp4)

### 外部22：前伸目标计算异常

球仍在家具上；片段展示对准末段，尚未执行前伸。

<video controls preload="metadata" width="100%" poster="../datasets/pick/analysis/pick_place_400_repaired_20261111/videos/external22/external22_root_target_exception_poster.jpg">
  <source src="../datasets/pick/analysis/pick_place_400_repaired_20261111/videos/external22/external22_root_target_exception.mp4" type="video/mp4">
  <a href="../datasets/pick/analysis/pick_place_400_repaired_20261111/videos/external22/external22_root_target_exception.mp4">打开视频</a>
</video>

[打开原视频](../datasets/pick/analysis/pick_place_400_repaired_20261111/videos/external22/external22_root_target_exception.mp4)

### 外部27：松爪未卸载

开爪阶段仍有双侧对向负载，物体没有完成落入背筐的验收。

<video controls preload="metadata" width="100%" poster="../datasets/pick/analysis/pick_place_400_repaired_20261111/videos/external27/external27_release_not_unloaded_poster.jpg">
  <source src="../datasets/pick/analysis/pick_place_400_repaired_20261111/videos/external27/external27_release_not_unloaded.mp4" type="video/mp4">
  <a href="../datasets/pick/analysis/pick_place_400_repaired_20261111/videos/external27/external27_release_not_unloaded.mp4">打开视频</a>
</video>

[打开原视频](../datasets/pick/analysis/pick_place_400_repaired_20261111/videos/external27/external27_release_not_unloaded.mp4)

### 筐内67：落稳后超出8cm落点容差

球落在同一地面支撑上，水平偏差约129mm，因此仍计失败。

<video controls preload="metadata" width="100%" poster="../datasets/pick/analysis/pick_place_400_repaired_20261111/videos/basket/basket67_release_roll_outside_tolerance_poster.jpg">
  <source src="../datasets/pick/analysis/pick_place_400_repaired_20261111/videos/basket/basket67_release_roll_outside_tolerance.mp4" type="video/mp4">
  <a href="../datasets/pick/analysis/pick_place_400_repaired_20261111/videos/basket/basket67_release_roll_outside_tolerance.mp4">打开视频</a>
</video>

[打开原视频](../datasets/pick/analysis/pick_place_400_repaired_20261111/videos/basket/basket67_release_roll_outside_tolerance.mp4)

### 筐内70：有限放置候选未通过

放置规划入口退出；有限候选的失败不证明场景确实无解。

<video controls preload="metadata" width="100%" poster="../datasets/pick/analysis/pick_place_400_repaired_20261111/videos/basket/basket70_release_pose_collision_poster.jpg">
  <source src="../datasets/pick/analysis/pick_place_400_repaired_20261111/videos/basket/basket70_release_pose_collision.mp4" type="video/mp4">
  <a href="../datasets/pick/analysis/pick_place_400_repaired_20261111/videos/basket/basket70_release_pose_collision.mp4">打开视频</a>
</video>

[打开原视频](../datasets/pick/analysis/pick_place_400_repaired_20261111/videos/basket/basket70_release_pose_collision.mp4)

## 数据及核验

400个 `(任务, seed)` 请求均有最终记录，两组各覆盖0–199，四批正常结束。控制器成功与严格验收没有不一致。全部视频核对逐帧解码、帧数、帧率、源记录与视频哈希，以及状态恢复误差。

源码核查覆盖127个抓取及共享流程文件。抓取／放置代码起止哈希均未变；共享 `auto_open/cli.py` 在运行期间发生变更，因此不能宣称整个源码目录逐字不变。四批在该变更之前均已完成参数解析并进入物理循环，且四批记录的启动源码指纹相同；运行进程没有重新加载该CLI。核查记录保留各批开始时间与文件变更时间。

[逐seed结果CSV](../datasets/pick/analysis/pick_place_400_repaired_20261111/trials.csv) · [严格结果与阶段统计](../datasets/pick/analysis/pick_place_400_repaired_20261111/results.json) · [放置阶段漏斗](../datasets/pick/analysis/pick_place_400_repaired_20261111/placement_funnel.json) · [逐例失败证据](../datasets/pick/analysis/pick_place_400_repaired_20261111/failure_facts.json) · [对准目标接触核查](../datasets/pick/analysis/pick_place_400_repaired_20261111/alignment_contact_audit.json) · [初始化详细原因](../datasets/pick/analysis/pick_place_400_repaired_20261111/initialization_failure_details.json) · [实际支撑面与8cm条件复算](../datasets/pick/analysis/pick_place_400_repaired_20261111/release_support_probe.json) · [筐内3失物判据证据](../datasets/pick/analysis/pick_place_400_repaired_20261111/seed3_criterion_evidence.json) · [7例前伸不收敛复算](../datasets/pick/analysis/pick_place_400_repaired_20261111/all_insertion_timeout_evidence.json) · [根部距离异常冻结复算](../datasets/pick/analysis/pick_place_400_repaired_20261111/root_exception_probe.json) · [四批原始记录归档](../datasets/pick/analysis/pick_place_400_repaired_20261111/sources.json) · [源码核查](../datasets/pick/analysis/pick_place_400_repaired_20261111/source_verification.json) · [视频校验](../datasets/pick/analysis/pick_place_400_repaired_20261111/video_validation.json)
