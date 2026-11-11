# 筐内与外部抓取：GPU0、GPU3各200 seed评估

**当前流程入口：** [当前抓取流程与成功率](pick_search_repair_v2_validation_zh.md)。下文为本报告日期对应的实验结果。

最新重测已完成：筐内155/200（77.5%）、外部31/200（15.5%），见[2026年11月11日报告（含8段嵌入视频）](pick_alignment_400_20261111_validation_zh.md)。以下保留本文件原实验版本结果。

本报告记录该400 seed实验时的结果与机制；当前机械臂对准实现及本次修复验证见[可达起点搜索与固定轨迹发布](pick_alignment_reachability_validation_zh.md)，本页成功率未作替换。

400个请求全部结束。成功须同时通过控制器和数据严格验收；场景采样、初始化失败均计入分母。

|任务|成功／请求|失败|成功率|
|---|---:|---:|---:|
|筐内抓取|149/200|51|**74.5%**|
|外部抓取|113/200|87|**56.5%**|

|最终失败阶段|筐内|外部|合计|
|---|---:|---:|---:|
|AXIAL_INSERT|0|5|5|
|GRASP_OBJECT|8|12|20|
|INITIALIZATION|1|5|6|
|LIFT_OBJECT|8|9|17|
|MOVE_TO_GRASP|20|52|72|
|RECOVER_DROPPED_OBJECT|14|4|18|

最终阶段只是失败停留的环节，不能直接当作物理根因。以下典型案例结合记录与视频解释；掉落恢复失败须追溯首次触发恢复的阶段。

## 全部失败的证据分组

以下分组互斥，共138例。对准未到位、前伸未收敛是记录支持的控制结果；典型视频进一步说明部分案例的关节约束及振荡机制，不将单个案例原因外推给整组。

|证据分组|筐内|外部|
|---|---:|---:|
|对准阶段已接触目标（严重流程失败）|10|1|
|闭合无任何一指达到1N|5|5|
|抬起失物后退出候选均被拒绝|11|4|
|所选对准目标未在时限内实现|8|46|
|抬起相对漂移触发失物|8|9|
|初始化异常非足部接触|1|0|
|对准异常非足部接触|2|5|
|前伸未到终点且未连续停滞|0|5|
|候选中无合格支撑|0|5|
|闭合仅一指达到1N|3|7|
|抬起失物后恢复未在时限内完成|3|0|

闭合20例均没有任何一帧双指同时对目标达到1N：其中10例两指峰值均不足1N，另10例只有一指达到1N。这支持“没有建立目标双侧夹持”，并不能仅由接触力判断究竟夹住了哪个干扰物。

外部5例在物理初始化前已被场景候选筛选拒绝：seed 35、36、54、102、184，每例1000个候选，`flat_supported`和`furniture_support`通过数都为0；因此首个明确瓶颈是候选没有通过平面支撑判定，并非物体等待落稳耗尽。尚不能凭这些计数区分真实几何支撑不足和支撑检测遗漏。它们没有控制记录，不能交付物理初始化视频。筐内seed 23最后失败检查为异常非足部接触。

抬起终止17例、由抬起进入恢复后终止18例，合计35例的上游事件都是失物判定；判据为相对手腕漂移，不能一概称为物体已掉落。[逐例证据及分类](../datasets/pick/analysis/pick_only_400_gpu03_20261110/failure_causes.json)。

## 对准阶段接触目标：严重流程失败

**该类失败单独统计，不再归入普通对准超时。** 本轮失败请求中已确认11例：筐内10例（seed 9、16、29、79、95、111、119、136、172、195），外部1例（seed 37）。这11例的最终停止阶段均为`MOVE_TO_GRASP`；上面的阶段统计仍按最终阶段，证据分组则优先单列碰物，同一请求不重复计数。接触事件不等于已证明它是最终超时的唯一原因，但它本身已经违反对准阶段应避开目标的要求。

核查覆盖138个失败请求中具备对准记录的132例，其余6例在场景采样／初始化即失败。10例由对准期间目标专用手指接触力至少1N确认；筐内16两指记录均为0N，但视频显示末端下探碰物，目标在约8秒突然移位，因此仍归入已确认碰物。1N用于本次离线证据核查，不是新增控制规则。机械臂其他部位的目标逐对接触未完整记录，低于该力值或未被两指传感器覆盖的接触仍可能漏检，**11例是已确认下限，不代表全部碰物数**。本项未审计262个成功请求。

这一问题不能归咎于物体抓取稳定性：碰物发生在前伸、闭合之前，先破坏了待抓物体的原始位姿。流程层面已确认存在“未找到避碰对准路径仍回退直连”的缺口；筐内16还存在明显执行偏离与振荡。其他案例是否同样由路径回退、实际轨迹偏离或其他原因造成，尚需逐例几何核查，不能仅凭接触记录统一归因。典型视频与机制见下方筐内16。

[逐例接触证据与核查范围](../datasets/pick/analysis/pick_only_400_gpu03_20261110/alignment_contact_audit.json)。


### 碰物机制核查：规划放行、执行下探与接触漏判

**这11例包含不同的接触形成过程，但共享两项流程缺陷：未通过对准路径检查仍继续执行；目标手指接触在对准阶段被异常接触检查扣除。筐内16的直接触发则是关节命令变化带来的实际末端下探。**

#### 筐内16：向上的笛卡尔命令，转成了向下的实际运动

按原始控制时间还原，目标在下探前仍停留在原位置：

|时刻|发布末端Z|实际末端Z|发生的事情|
|---|---:|---:|---|
|5.06秒|约0.850m|尚未验收到位|命令首次到达规划预抓取目标；之后筐内旧版目标跟踪开始追加补偿|
|7.78秒|0.890m|0.840m|q4接近上限；命令相对原目标已向上追加约39mm|
|7.80秒|0.890m|0.840m|q2目标从约2.359rad开始连续增加，q3目标从约−2.331rad连续减小|
|7.92秒|0.890m|0.793m|q2目标升至约2.779rad，q3目标降至约−2.751rad；每拍变化被限制在0.06rad，但已形成一串相反方向的关节运动|
|7.98秒|0.890m|0.708m|末端已下探到目标附近，比命令低182mm；目标尚未发生随后那段明显移位|
|8.00秒|0.890m|0.690m|目标开始突发移位，之后单拍位移最高30.5mm|

因此，因果顺序是**所选腕姿在关节约束附近无法被稳定跟踪 → 上层仍追加有界位置补偿 → 底层逆解输出q2、q3连续大幅修正 → 实际末端下探 → 目标被碰动**。不是先看到目标移动，再追着移动目标执行；对准参考没有因这段目标移动而重新生成。3rad/s限制约束的是关节目标每拍变化，它没有保证组合后的末端运动方向或避碰。

现有数据已确认关节目标变化先于下探及物体移位。底层采用带关节约束的微分逆解，同时处理位置和姿态误差；当前记录没有保存该次逆解的雅可比、限位激活集合、滤波后内部目标与限速前关节目标，尚不能把7.80秒数值突变进一步唯一定位到某个内部判断。旧版补偿参与了命令变化，但尚未做移除补偿的反事实执行，不能宣称它单独造成全部振荡。

![筐内16：关节目标变化先于末端下探和目标位移；橙线7.80秒，红线8.00秒](../datasets/pick/analysis/pick_only_400_gpu03_20261110/basket16_alignment_contact_sequence.png)

#### 11例不是同一种运动过程

8例筐内案例（16、29、79、95、111、136、172、195）在发布命令已首次到达预抓取目标之后才确认接触；接触时实际末端比发布位置低约54～323mm。它们属于“到达命令终点后，实际运动仍失控或不收敛”的案例组。筐内16已有上述时间序列证明；其他7例不能仅因分组相同便认定内部逆解突变原因完全一致。

另3例在命令尚未走到终点时接触：筐内9、119和外部37。筐内9首次达到1N时，TCP位置误差仅约1.4mm、姿态误差约0.32°，说明**即使较好跟踪已发布路径，也可能碰物**；这例重点是被放行的通路及起始接触状态，而不能主要归咎于大幅执行漂移。它在记录起点已有约0.108N目标接触，当前证据不能把全部接触都说成对准后新发生。筐内119首次接触时位置偏差约32mm；外部37约85mm，并贴近q5限位，执行偏差同样参与了接触形成。

11例的`transit_collision_free_route_found`均为false，但这个标记是几何与可达性联合检查的结果，不能单凭false判定是几何碰撞还是可达性失败。已确认的通用缺陷在于：`plan_rule_grasp`对未通过检查的行仍发布起终点直连路径，`_install_arm_path`又对`pregrasp`直接安装，绕过其余路径的发布验收。规划检查未通过没有阻止未经验证的对准运动发生；这不构成“确实无解”的证据。

#### 为什么碰了还继续，最终却报普通超时

`unexpected_contact_forces`在所有阶段都从手指总接触力中减去目标专用接触力，没有区分当前是对准还是闭合／持物；随后对准只对剩余非足部力检查“≥20N持续3帧”。所以，**已记录到的目标手指接触本身被过滤掉了**。筐内95、119对准期间目标手指峰值超过130N，却仍最终记为对准超时，也说明目标接触并没有被作为独立事件处理。其他接触是否同时达到剩余力阈值须单独判断。

筐内16是另一种传感盲区：目标两指通道均为0N，视频与目标状态却显示碰物；现有记录不足以确定是哪一个非传感碰撞体先接触。碰物发生后仍按原固定参考执行，未触发目标位姿失效处理，最后14秒才以阶段超时结束。原报告仅按最终阶段及两指力解释，正是漏报这一严重事件的原因。

以上为本轮记录与原版本代码核查结论，未修改控制流程。[11例时间序列与规划证据](../datasets/pick/analysis/pick_only_400_gpu03_20261110/alignment_contact_mechanisms.json)。


## 典型失败：机制与视频

视频均来自本轮原始记录，按保存状态恢复后渲染六个视角；不重新执行控制器，不重新模拟一次来替代原失败。播放为实时速度，部分片段做了跳切，原始帧号和接触力标在画面上。接触力来自目标专用传感记录，不能把未接触目标等同于夹爪里没有任何干扰物。

### 外部1：热狗面包，对准未到位

发布目标最终等于规划目标，但实际仍差124.5mm；最后2秒末端运动范围仅0.36mm，腕部关节贴近URDF限位。属于所选目标在当前控制状态下无法实现，不能据此证明其他起点或腕姿也无解。

<video controls preload="metadata" width="100%" poster="../datasets/pick/analysis/pick_only_400_gpu03_20261110/videos/external1_pregrasp_not_reached/external1_pregrasp_not_reached_poster.jpg">
  <source src="../datasets/pick/analysis/pick_only_400_gpu03_20261110/videos/external1_pregrasp_not_reached/external1_pregrasp_not_reached.mp4" type="video/mp4">
  <a href="../datasets/pick/analysis/pick_only_400_gpu03_20261110/videos/external1_pregrasp_not_reached/external1_pregrasp_not_reached.mp4">打开六视角视频</a>
</video>

[打开原视频](../datasets/pick/analysis/pick_only_400_gpu03_20261110/videos/external1_pregrasp_not_reached/external1_pregrasp_not_reached.mp4)

### 筐内16：面团球，对准下探碰物并发生振荡

**对准阶段已经碰到并扰动目标，不能只归为对准振荡。** 视频约8.0秒（原始控制帧约399～400），末端下探到目标所在位置，随后目标被明显带离原位；全程701个控制帧都在`MOVE_TO_GRASP`，未进入前伸或闭合。目标相对机身单个20ms步的位移最高30.5mm，相对初始位置的最大偏移约265.5mm。

该例规划记录为`transit_collision_free_route_found=false`，当前对准规划在未找到避碰路径时仍回退到直接连接起点与预抓取位姿的路径。这说明对准执行并没有避碰保证；实际运动又出现大幅偏离和振荡，使机械臂在尚未开始前伸时就进入了物体区域。末端最后2秒运动范围313.3mm，结束仍差177.9mm；q4贴近限位。旧版筐内有界目标跟踪仍在，最终命令偏移56.8mm。不能把这些现象简化成“物体难抓”。

目标专用两指传感值全程为0N，只说明这两个传感部位未记录到目标接触，不能排除末端其他碰撞体碰物；视频和目标突然运动必须一起核查。现有记录未保存目标与各机械臂连杆的逐对接触，不能凭这份记录精确指定碰撞连杆。此前报告遗漏了这次明显碰物，仅强调最终超时和振荡，归因不完整。[本例状态核查](../datasets/pick/analysis/pick_only_400_gpu03_20261110/basket16_contact_audit.json)。

<video controls preload="metadata" width="100%" poster="../datasets/pick/analysis/pick_only_400_gpu03_20261110/videos/basket16_pregrasp_oscillation/basket16_pregrasp_oscillation_poster.jpg">
  <source src="../datasets/pick/analysis/pick_only_400_gpu03_20261110/videos/basket16_pregrasp_oscillation/basket16_pregrasp_oscillation.mp4" type="video/mp4">
  <a href="../datasets/pick/analysis/pick_only_400_gpu03_20261110/videos/basket16_pregrasp_oscillation/basket16_pregrasp_oscillation.mp4">打开六视角视频</a>
</video>

[打开原视频](../datasets/pick/analysis/pick_only_400_gpu03_20261110/videos/basket16_pregrasp_oscillation/basket16_pregrasp_oscillation.mp4)

### 外部30：面霜罐，前伸不收敛

前伸持续89.16秒；最后2秒运动范围688.1mm。末端距规划终点414.2mm，发布命令距终点701.1mm，说明补偿仍在积累。持续运动会重置“连续不动”计时，因此无法按停滞规则结束，最终耗尽整轮步数。

<video controls preload="metadata" width="100%" poster="../datasets/pick/analysis/pick_only_400_gpu03_20261110/videos/external30_insertion_nonconvergence/external30_insertion_nonconvergence_poster.jpg">
  <source src="../datasets/pick/analysis/pick_only_400_gpu03_20261110/videos/external30_insertion_nonconvergence/external30_insertion_nonconvergence.mp4" type="video/mp4">
  <a href="../datasets/pick/analysis/pick_only_400_gpu03_20261110/videos/external30_insertion_nonconvergence/external30_insertion_nonconvergence.mp4">打开六视角视频</a>
</video>

[打开原视频](../datasets/pick/analysis/pick_only_400_gpu03_20261110/videos/external30_insertion_nonconvergence/external30_insertion_nonconvergence.mp4)

### 外部6：面霜罐，单侧接触

固定指对目标始终0N，活动指峰值118.2N、结束仍57.9N；实际距规划前伸终点约13.9mm，随后闭合也没有形成双侧夹持。问题发生在包覆与接触建立，不是拿稳后滑落。

<video controls preload="metadata" width="100%" poster="../datasets/pick/analysis/pick_only_400_gpu03_20261110/videos/external6_unilateral_target_contact/external6_unilateral_target_contact_poster.jpg">
  <source src="../datasets/pick/analysis/pick_only_400_gpu03_20261110/videos/external6_unilateral_target_contact/external6_unilateral_target_contact.mp4" type="video/mp4">
  <a href="../datasets/pick/analysis/pick_only_400_gpu03_20261110/videos/external6_unilateral_target_contact/external6_unilateral_target_contact.mp4">打开六视角视频</a>
</video>

[打开原视频](../datasets/pick/analysis/pick_only_400_gpu03_20261110/videos/external6_unilateral_target_contact/external6_unilateral_target_contact.mp4)

### 筐内13：泡沫砖，相对运动触发失物

最后一次抬起时相对手腕漂移16.8mm，触发15mm持续10帧的失物规则；结束两指仍为2.58N、8.32N，物体中心仍在0.691m。它确有相对滑移，但最终“失物”不能直接解释成完全脱离或掉到地面。

<video controls preload="metadata" width="100%" poster="../datasets/pick/analysis/pick_only_400_gpu03_20261110/videos/basket13_relative_motion_loss/basket13_relative_motion_loss_poster.jpg">
  <source src="../datasets/pick/analysis/pick_only_400_gpu03_20261110/videos/basket13_relative_motion_loss/basket13_relative_motion_loss.mp4" type="video/mp4">
  <a href="../datasets/pick/analysis/pick_only_400_gpu03_20261110/videos/basket13_relative_motion_loss/basket13_relative_motion_loss.mp4">打开六视角视频</a>
</video>

[打开原视频](../datasets/pick/analysis/pick_only_400_gpu03_20261110/videos/basket13_relative_motion_loss/basket13_relative_motion_loss.mp4)

### 筐内10：魔方，失物后恢复失败

先由抬起触发恢复，随后六个固定姿态的竖直退出候选全部未通过。视频展示前伸、闭合和抬起至触发恢复；恢复候选计算在下一物理帧前失败，没有实际退出动作可播放。抬升5～16cm的候选终点已有约10mm间隙，但退出前段最小间隙仅约1.94～2.29mm；不能把这六条候选失败解释成不存在侧向或旋转退出路径。

<video controls preload="metadata" width="100%" poster="../datasets/pick/analysis/pick_only_400_gpu03_20261110/videos/basket10_recovery_failure/basket10_recovery_failure_poster.jpg">
  <source src="../datasets/pick/analysis/pick_only_400_gpu03_20261110/videos/basket10_recovery_failure/basket10_recovery_failure.mp4" type="video/mp4">
  <a href="../datasets/pick/analysis/pick_only_400_gpu03_20261110/videos/basket10_recovery_failure/basket10_recovery_failure.mp4">打开六视角视频</a>
</video>

[打开原视频](../datasets/pick/analysis/pick_only_400_gpu03_20261110/videos/basket10_recovery_failure/basket10_recovery_failure.mp4)

对准的通用问题不能只归结为“超时”：当前预抓取起点的可达位置搜索、替代起点尝试以及对准不良重规划仍未恢复；预抓取路径发布还绕过了可达性验收。上述两类对准案例说明，撤销新增积分反馈并没有保证所选参考能在关节约束下实现。现有记录足以确认所选参考未实现，尚未做足以证明全部替代姿态无解的搜索。

3rad/s的关节目标限速在以上六例记录中生效：最大单拍目标变化不超过0.060001rad（20ms周期）。这限制了关节命令突变，但不能替代末端位置闭环的收敛，也不是实际物理关节速度的硬上限。

![前伸不收敛：目标接触力、实际与发布目标误差、物体与末端高度](../datasets/pick/analysis/pick_only_400_gpu03_20261110/external30_insertion_nonconvergence_metrics.png)

![泡沫砖：目标接触力、抬起阶段相对漂移与高度；相对漂移仅在抬起和持有阶段显示，每次重抓重新设参考](../datasets/pick/analysis/pick_only_400_gpu03_20261110/basket13_relative_motion_loss_metrics.png)

[典型案例量化证据](../datasets/pick/analysis/pick_only_400_gpu03_20261110/representative_case_details.json) · [视频选段定义](../datasets/pick/analysis/pick_only_400_gpu03_20261110/video_cases.json)

6个MP4均通过逐帧解码、帧数与25fps核对、原始记录及视频SHA256核对，恢复状态最大误差小于1e−5；[视频验证记录](../datasets/pick/analysis/pick_only_400_gpu03_20261110/video_validation.json)。


[逐seed结果](../datasets/pick/analysis/pick_only_400_gpu03_20261110/trials.csv) · [汇总数据](../datasets/pick/analysis/pick_only_400_gpu03_20261110/results.json) · [完整性核查](../datasets/pick/analysis/pick_only_400_gpu03_20261110/completion_audit.json) · [失败逐例状态](../datasets/pick/analysis/pick_only_400_gpu03_20261110/failure_facts.json)

审计：400个(group, seed)唯一，控制器成功数与严格验收成功数一致，无本轮采集的CUDA内存／磁盘／Python异常。146个抓取及其共用源文件哈希保持一致；其他会话的非抓取改动使全仓指纹不同。前两批的启动脚本尾部异常发生在100条记录及验收报告写完之后，保留原记录并用固定脚本启动后续批次，没有重跑已完成seed，也没有补造缺失的整仓指纹。[抓取源文件审计](../datasets/pick/analysis/pick_only_400_gpu03_20261110/grasp_source_audit.json)。

本轮配置：GPU0筐内、GPU3外部，各分两批100环境；seed 0～199。新采样、新执行，不复用上一轮试验结果。关节目标限速3rad/s，高处停车间距40～50cm；初始化15帧位置阈值1cm、姿态阈值1°，移除通过状态差分触发复核，落姿类别重试用尽允许最后实际姿态；对准阶段已撤掉新增前伸累加反馈，前伸保留固定直线及轴向、侧向反馈。

使用启动时保存的准入目录和姿态分组目录。单批最大5000控制步；每seed最多8次初始化检查，每次等待最多300步。

[配置快照](../datasets/pick/analysis/pick_only_400_gpu03_20261110/run_conditions.json) · [代码快照哈希](../datasets/pick/analysis/pick_only_400_gpu03_20261110/source_hashes.json) · [准入台账快照](../datasets/pick/analysis/pick_only_400_gpu03_20261110/admission_registry.json)
