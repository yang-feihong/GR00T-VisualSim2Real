# 四类抓取与取放任务：失败机制与视频

本报告针对2026-11-09的800个请求：目标池108个物体，各任务seed 0–199。**重点是抓取路径的选择与执行、实际持物接触的可靠性；松爪放下本身不是主要损失来源。** 本轮只分析，没有修改生产流程。

|任务|成功／请求|成功率|
|---|---:|---:|
|筐内取物|109/200|54.5%|
|外部取物|153/200|76.5%|
|筐内取→外部放|70/200|35.0%|
|外部取→筐内放|112/200|56.0%|

六项针对性核查与修改验证见[抓取定点验证报告](pick_targeted_changes_validation_zh.md)，其中筐边案例按实际窄缝补充归因，圆柱体附接触受力图。

## 先看哪些问题值得优先处理

按已保存记录中是否出现失物／恢复事件重新归并，每个失败请求只计一次：

|失败链条|筐内取物|外部取物|筐内取→外部放|外部取→筐内放|合计|
|---|---:|---:|---:|---:|---:|
|失物或失物恢复链，包含重抓后再次失败|29|21|74|46|170|
|尚未出现失物，就因无合格深度／伸入不足结束|56|10|36|17|119|
|场景采样／初始化拒绝|1|10|10|8|29|
|其他：靠近、预抓取、闭合、轨迹拒绝、落放等|5|6|10|17|38|
|全部失败|91|47|130|88|356|

前两类占失败的**81.2%**。这里的“失物链”是事件归并，不能直接解释为170次相同的物理滑落；“深度搜索拒绝”也不能解释为119个物理无解的场景。最终错误标签会遮住前因：例如筐内取外部放112最终报伸入不足，但它此前已经拿起，随后在搬运时掉落。

两类取放共400个请求，183个进入松爪落放，182个完成全部流程。**进入落放后完成率为99.5%；主要损失在抵达落放之前。** 这不是拿两类仅抓取的成功率直接相减得出的结论，而是逐次阶段到达记录。

## 1．规划拒绝：有实际空间约束，也有搜索遗漏

### 冰块：存在被当前朝向搜索遗漏的路径

**筐内取物11，冰块 `lightwheel_IceCube001`。** 原始诊断：最佳伸入10.32mm，需要13.99mm，因此没有开始前伸。这段原始视频只有2.92秒，展示到预抓取后停止；它不包含一次实际抓取。

离线检查保持记录中的机器人、物体、筐和干扰物状态，保留原有IK、6mm环境间隙及伸入门槛，只扩展夹爪绕世界竖直轴的朝向：

- 原朝向仍不能满足伸入要求；去掉筐体检查后可以，说明筐体限制了这组候选的深度。
- 扩展到绕竖直轴90°后，找到22个同时通过原规划条件及额外目标扫掠检查的候选。
- 一个候选倾斜5°，伸入27.20mm、该朝向要求11.75mm，环境路径间隙达到6mm，目标扫掠最小间隙7.72mm。

**归因：前伸阶段围绕既定朝向只搜索0–20°倾斜与深度，没有联合重新选择绕竖直轴的抓取朝向。这里不能判为物理无解。** 这个反例证明存在通过上述几何与可达性检查的路径，不等于已经完成物理抓取验证；本轮没有执行该替代控制。

<video controls preload="none" width="960" poster="../datasets/pick/analysis/pick_four_tasks_failure_20261109/replay_0/shallow_ice_poster.jpg" src="../datasets/pick/analysis/pick_four_tasks_failure_20261109/replay_0/shallow_ice.mp4"></video>

[播放冰块视频](../datasets/pick/analysis/pick_four_tasks_failure_20261109/replay_0/shallow_ice.mp4) · 原记录0–2.90秒，完整终止过程。

### 骰子：筐体造成约束，尚不能证明绝对无解

**筐内取物0，骰子 `062_dice`。** 原始50个深度候选都有双侧几何支撑、终点IK可接受，但最终没有可执行候选。取消IK检查仍然失败；保留房间、取消筐体检查后才出现满足深度的解。扩展0°、45°、90°、135°朝向，各检查65种倾斜、50个深度，仍未找到带筐体的合格路径。

**归因到目前可确认的一层：阻断来自筐体相关的环境／路径约束，不是骰子尺寸不合格，也不是单纯终点IK失败。** 这支持“当前机器人位置和所测路径族受限”，不能推出移动机身、改变预抓取位置后仍绝对无解。冰块与骰子的结果不能互相代替，更不能将这一结论外推到所有深度拒绝。

<video controls preload="none" width="960" poster="../datasets/pick/analysis/pick_four_tasks_failure_20261109/replay_0/blocked_dice_poster.jpg" src="../datasets/pick/analysis/pick_four_tasks_failure_20261109/replay_0/blocked_dice.mp4"></video>

[播放骰子视频](../datasets/pick/analysis/pick_four_tasks_failure_20261109/replay_0/blocked_dice.mp4) · 原记录0–2.46秒，完整终止过程；没有执行抓取。

离线探针的原朝向重算与原日志深度值约有1mm差异，因此原失败数值以上述原日志为准，反事实只用于判断可行候选是否存在。反例保留充足的目标间隙；没有用临界的亚毫米候选宣称可行。[朝向反事实数据](../datasets/pick/analysis/pick_four_tasks_failure_20261109/yaw_counterfactual.json) · [取消单项约束的探针](../datasets/pick/analysis/pick_four_tasks_failure_20261109/offline_probes.json)

## 2．前伸碰物：对准后又发生横向漂移

**外部取→筐内放159，睫毛膏包装盒 `gso_Perricone_MD_No_Mascara_Mascara`。** 计划是竖直向下，未使用倾斜。问题不是“倾斜导致前伸方向变斜”。

|原记录时刻|实际末端偏离规划竖直线的水平距离|物体状态|
|---|---:|---|
|20.00秒|1.39mm|物体未移动，对准基本成立|
|25.00秒|16.67mm|下降过程中逐渐偏离|
|31.14秒|30.94mm|固定爪首次出现约4.09N目标接触|
|34.00秒|39.91mm|目标已水平移位41.22mm|

同一冻结目标上，规划路径最小目标间隙约11.3mm；在首次接触的实际高度，沿规划竖直线仍有13.34mm间隙，实际姿态的几何间隙却已接近零。整个前伸阶段目标最大水平移位约83mm，最终超时。

**因果链：高位对准成立 → 下降时实际EE横向偏离 → 固定爪落到目标上 → 继续下压并推移目标 → 抓取参考失效、超时。** 当前逻辑在开始前伸前检查对准，但前伸执行中没有把持续的横向偏差作为暂停／重新对准条件；终点验收不通过也不能阻止过程中先碰物。末端目标跟踪的积分修正主要在路径完成后工作，无法保证整段下降都在已检查的几何通道内。

源码还显示，常规前伸的环境扫掠排除了待抓目标，目标主要通过终点夹爪内侧支撑模型约束；这是另一处覆盖缺口。但**这个案例的名义目标扫掠通过，直接证据指向执行漂移**，不能仅凭这处源码缺口就说它的规划路径必然撞物。

<video controls preload="none" width="960" poster="../datasets/pick/analysis/pick_four_tasks_failure_20261109/replay_2/insertion_target_hit_poster.jpg" src="../datasets/pick/analysis/pick_four_tasks_failure_20261109/replay_2/insertion_target_hit.mp4"></video>

[播放前伸碰物视频](../datasets/pick/analysis/pick_four_tasks_failure_20261109/replay_2/insertion_target_hit.mp4) · 原记录25.00–35.74秒；首次接触在视频约6.14秒。重点看左下近景。[几何对照与接触数据](../datasets/pick/analysis/pick_four_tasks_failure_20261109/target_contact_counterfactual.json)

## 3．筐边窄缝阻碍伸入，接触停留在物体上部

**筐内取物7，睫毛膏包装盒，同上。** 记录状态的几何核对表明，物体与相邻筐壁间隙约9.2mm，而固定指前端30mm范围内的最大厚度约25.6mm；再加正常6mm间隙约束，常规无接触伸入的空间不足。此案例应先归因为筐边窄缝限制，以下受力与滑移是未充分伸入后的表现。 第一次抬起阶段，EE最高上移15.84mm，物体最高只上移0.053mm；第二次仍是EE上移17.95mm、物体只上移0.554mm。物体基本留在筐底，不能描述成“已经拿起来后掉落”。

第一次抬起初始，两侧平均法向力约2.34N、4.52N，但由夹爪受力取反得到的目标竖直接触反力平均约**向下3.74N**，目标重力只有0.369N。接触点集中在物体上部附近。EE上升时，物体相对夹爪沿工具+X方向逐渐退出，首次持续失去双侧接触时已退出约10.54mm，并相对转动4.32°。

**机制：夹爪在上部形成了受力接触，却主要把物体压在支撑面上；支撑面参与承载，使“双侧接触且夹爪稳定”能够成立。开始提拉后，接触沿物体表面滑移、逐渐退出，而不是把重量传给夹爪。** 双侧受力证明接触存在，不能单独证明形成了脱离支撑面后可维持的抓持。

按“单次抬起中EE至少上移15mm、目标最高上移不足5mm”的保守指标，45个请求出现过这种分离运动，其中43个最终失败。这是运动证据筛出的范围；向下挤压的力学归因只对本案例作了上述核对。

<video controls preload="none" width="960" poster="../datasets/pick/analysis/pick_four_tasks_failure_20261109/replay_0/never_lifted_box_poster.jpg" src="../datasets/pick/analysis/pick_four_tasks_failure_20261109/replay_0/never_lifted_box.mp4"></video>

[播放未真正拿起视频](../datasets/pick/analysis/pick_four_tasks_failure_20261109/replay_0/never_lifted_box.mp4) · 原记录1.30–15.60秒，覆盖对准、闭合、首次提拉及失物；提拉从视频约10.48秒开始。重点看上方中间腕部视角与筐后近景。

## 4．确实拿起后失物：须区分滑移转动与接触骤失

### 滑移和转动可以在失物前已经出现

**外部取物52，魔方 `extwin_rubik_cube_010`，第二次尝试。** 提拉开始0.5、2.5、4秒后，相对夹爪的转动分别约1.8°、11.4°、17.7°，物体当时仅上移0.4、3.7、15.8mm。它先在支撑面附近发生持续转动／接触重排，才逐渐离面；最终上移约25mm，持续失去双侧接触时已经沿工具+X退出14.7mm、转动18.3°。

这说明闭合验收后的实际接触几何仍在改变，原始夹入深度不能当作全程不变。不能将最终自由落体后的转动冒充失物起因；也不能仅凭累计转动，就证明最后一次接触骤失完全由转动触发。现有汇总接触点不足以精确重建多个接触点的力矩分配，不据此指定某个棱角是唯一转轴。[提拉中的连续变化](../datasets/pick/analysis/pick_four_tasks_failure_20261109/cube010_rotation_history.json)

<video controls preload="none" width="960" poster="../datasets/pick/analysis/pick_four_tasks_failure_20261109/replay_3/lift_rotating_cube_loss_poster.jpg" src="../datasets/pick/analysis/pick_four_tasks_failure_20261109/replay_3/lift_rotating_cube_loss.mp4"></video>

[播放滑移转动视频](../datasets/pick/analysis/pick_four_tasks_failure_20261109/replay_3/lift_rotating_cube_loss.mp4) · 原记录59.80秒起的第二次抓取片段；持续失去双侧接触发生在65.92秒，即视频约6.12秒。

### 另一些案例在明显滑移之前，双侧接触力先骤降

以下三例都曾真正抬起，接触失效时高层指令持续要求闭合；实测夹爪随后继续向闭合方向运动，没有“主动张爪放掉”的证据。

|案例、物体|失物前已取得的进展|持续接触丢失时的相对变化¹|关键接触时刻|
|---|---|---|---|
|筐内取物29，番茄汤罐头 `005_tomato_soup_can`|首次抬起约81mm|1.35mm、0.24°|19.38秒约20.3/20.0N；19.40秒两侧近零|
|筐内取→外部放112，蛋黄酱 `lightwheel_Mayonnaise007`|抬起约110mm，保持通过，进入搬运|1.71mm、0.65°|44.84秒约17.5/14.3N；44.86秒近零|
|外部取→筐内放47，魔方 `extwin_rubik_cube_002`|抬起约284mm，保持通过，进入搬运|1.06mm、1.65°|42.74秒约4.38/3.91N；42.76秒两侧近零|

¹ 相对位姿以该次抬起／搬运阶段起点为基准，包含接触丢失的首帧；不是视频结束时已经掉落后的位移。

失去接触后，连续数帧竖直速度每20ms减少约0.196m/s，与重力自由落体相符。最初相对位移主要沿工具+X、从夹爪口退出，随后撞回筐或掉向外部。相对转动的大幅增长主要发生在接触失效之后。

罐头在失物前的目标竖直接触反力约0.74–0.92N，与0.876N重力相当，随后几乎归零；这支持承重接触突然失效，而不是此前一直没有托住重量。本轮目标使用刚体碰撞模型，没有物体软变形的实测状态，不能依据外观将失物解释为软物体被压扁。

**已确认的动力学顺序：双侧法向／摩擦支撑消失 → 重力加速下落 → 沿夹爪口退出，闭合追赶未能恢复接触。** 这三例不支持“先大幅滚转把自己滚出去”的说法。罐头失物前EE加速度约0.1m/s²量级，也没有足以单独解释突然甩脱的平移冲击证据。蛋黄酱在很小的腕姿变化下也会失物，故不能把所有搬运失物都归于大角度转腕。

![接触力、相对平移和竖直速度在失物前后的顺序](../datasets/pick/analysis/pick_four_tasks_failure_20261109/contact_loss_onset.png)

图中红线为持续接触丢失的首帧，横轴为相对时间；两侧法向力、目标在工具坐标系的平移、目标竖直速度分别列出。曲线回弹可以来自随后撞到筐体，并不代表夹爪重新夹稳。

**接触为何在那一个物理步失效，尚不能定案。** 当前控制是由接触阈值限制闭合位置目标的推进，并非持续的目标夹持力调节：仅抓取在双侧接触后停止继续推进；取放允许有限预紧，但超过8N便停止增加预紧。这个8N是继续预紧的判断阈值，不是实测夹持力上限。记录中已出现十几至二十牛的力，不能简单断言“再多夹一点就一定解决”。

现有记录为50Hz，没有物理子步的驱动目标、力矩、接触流形及约束求解状态；法向力加权的汇总接触点也不足以还原完整摩擦力矩。因此，“位置保持缺少接触裕量”“接触流形切换／求解数值问题”“子步内微小滑移后丢失接触”仍是需要区分的解释。**本轮不能把其中任何一个写成已证实的最终根因。** 八批日志没有接触缓冲溢出或PhysX容量错误记录，也不能据此将原因推给GPU显存或容量。

<video controls preload="none" width="960" poster="../datasets/pick/analysis/pick_four_tasks_failure_20261109/replay_1/lift_can_loss_poster.jpg" src="../datasets/pick/analysis/pick_four_tasks_failure_20261109/replay_1/lift_can_loss.mp4"></video>

[番茄汤罐头：抬起中失物](../datasets/pick/analysis/pick_four_tasks_failure_20261109/replay_1/lift_can_loss.mp4) · 原记录11.28–21.56秒，接触失效在视频约8.12秒。包括闭合后抬起、掉回筐与恢复开始。

<video controls preload="none" width="960" poster="../datasets/pick/analysis/pick_four_tasks_failure_20261109/replay_1/transfer_mayo_loss_poster.jpg" src="../datasets/pick/analysis/pick_four_tasks_failure_20261109/replay_1/transfer_mayo_loss.mp4"></video>

[蛋黄酱：保持后搬运失物](../datasets/pick/analysis/pick_four_tasks_failure_20261109/replay_1/transfer_mayo_loss.mp4) · 原记录40.00–46.94秒，搬运从43.20秒开始，接触失效在视频约4.86秒。

<video controls preload="none" width="960" poster="../datasets/pick/analysis/pick_four_tasks_failure_20261109/replay_2/transfer_cube_loss_poster.jpg" src="../datasets/pick/analysis/pick_four_tasks_failure_20261109/replay_2/transfer_cube_loss.mp4"></video>

[魔方002：保持后搬运失物](../datasets/pick/analysis/pick_four_tasks_failure_20261109/replay_2/transfer_cube_loss.mp4) · 原记录37.60–44.88秒，搬运从40.54秒开始，接触失效在视频约5.16秒。

## 5．掉到筐外后，恢复规则会把失物变成直接终止

**筐内取→外部放19，柠檬 `extwin_lemon_001`。** 目标抬起约112mm并通过保持；搬运期间腕姿累计改变约52°。持续接触丢失前，目标相对夹爪已位移约5mm、转动6°，随后下落到筐外。最终标签是“物体或机器人超出筐内安全边界”。

**归因：前置事件是搬运失物；终止的直接流程原因，是筐内恢复仍要求目标处于筐内安全范围。** 已经向外部搬运的物体掉到筐外，会触发这项前提，不能将它算作一个独立的初始化越界问题，也不能仅凭该标签解释成“本来就放不下”。本轮该最终标签共14例，需结合失物链统计，不能与前面的失物再次累加。

<video controls preload="none" width="960" poster="../datasets/pick/analysis/pick_four_tasks_failure_20261109/replay_1/transfer_outside_basket_poster.jpg" src="../datasets/pick/analysis/pick_four_tasks_failure_20261109/replay_1/transfer_outside_basket.mp4"></video>

[播放柠檬搬运掉到筐外视频](../datasets/pick/analysis/pick_four_tasks_failure_20261109/replay_1/transfer_outside_basket.mp4) · 原记录31.20–37.84秒；持续接触丢失在视频约6.40秒，记录随安全边界拒绝结束。

## 为什么通过物体筛选，仍然会掉

准入成绩测的是**原始尺度／质量、无筐壁和干扰物、舒服关节余量下，有限姿态与35–65cm高度网格的抓取、保持和转腕**；分母为符合条件且实际进入闭合的尝试，并不是所有场景请求。85%也允许一定比例的受控实验失败。

|本文失物案例的物体|准入基准完整成功／合格尝试|与当前任务的区别|
|---|---:|---|
|番茄汤罐头|49/56，87.5%|基准本身有7次失败；本例质量89g，并不是变重才掉|
|蛋黄酱|48/56，85.7%|基准本身有8次失败；本例质量122g，另有筐体与实际抓姿约束|
|魔方002|59/64，92.2%|基准本身有5次失败；本例质量86g，实际接触位置和搬运路径不同|

当前场景还有尺度扰动、不同支撑高度、有限空间中的受限抓姿与更广的搬运动作；本轮几何候选姿态抽样也不等同于准入实验的有限四姿态网格。**筛选降低的是物体固有难度风险，没有证明任何实际抓姿都稳定，更没有替代抓姿与执行轨迹的验证。** 这里既有可归因到对准／抓持条件的问题，也有尚未查明触发细节的接触骤失，现有证据不足以将它们全部归为应该继续排除物体。

## 次要项与证据边界

初始化29例中，9例没有采出合法初始场景；其余20例的最终拒绝检查分别为物体未满足连续15帧稳定窗口15例、异常非脚部接触4例、无可用非穿透重采样1例。稳定窗口涉及目标和干扰物，不能都算成目标难抓。初始化未进入控制记录，现存数据没有完整逐帧轨迹，因此没有把静态初态拼成所谓失败过程视频。[初始化检查明细](../datasets/pick/analysis/pick_four_tasks_failure_20261109/initialization_census.json)

其余低频闭合超时、机械臂轨迹不可达、靠近接触与落放超时保留在[完整分类](../datasets/pick/analysis/pick_four_tasks_failure_20261109/causal_census.json)，本轮没有逐一宣称最终根因，也没有据这些标签判断物理无解。

视频共9段，均逐帧恢复这轮原始机器人、关节、目标及干扰物状态，不重新执行控制或物理仿真。视频25fps，原记录50Hz，每两帧取一帧；标题显示原记录帧号／时刻。接触数据来自控制后的状态，视频恢复控制前的状态，比较时须留意最多一个控制帧的偏移。六视角包含腕部及场景近景，旁边均标明物体、任务和关键时刻；不支持内嵌视频的Markdown阅读器可使用每段下方链接。

[原800次结果](../datasets/pick/analysis/pick_four_tasks_20261109/trials.csv) · [本轮108物体准入快照](../datasets/pick/analysis/pick_four_tasks_20261109/admission_registry.json) · [逐次事件与诊断](../datasets/pick/analysis/pick_four_tasks_failure_20261109/case_census.json) · [分段物理运动统计](../datasets/pick/analysis/pick_four_tasks_failure_20261109/physical_attempts.json) · [接触与运动时序](../datasets/pick/analysis/pick_four_tasks_failure_20261109/dynamics_detail.json) · [视频解码与原始哈希核验](../datasets/pick/analysis/pick_four_tasks_failure_20261109/media_validation.json)
