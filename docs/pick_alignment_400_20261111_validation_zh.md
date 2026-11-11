# 当前抓取流程：筐内与外部各200 seed重测、失败归因与视频

2026年11月11日完成。**筐内155/200（77.5%），外部31/200（15.5%），合计186/400（46.5%）。**

| 任务 | 成功 | 失败 | 本轮成功率 | 上轮成功率 | 变化 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 筐内抓取 | 155/200 | 45 | **77.5%** | 74.5% | +3.0个百分点 |
| 外部抓取 | 31/200 | 169 | **15.5%** | 56.5% | -41.0个百分点 |
| 合计 | 186/400 | 214 | **46.5%** | 65.5% | -19.0个百分点 |

**外部抓取明显退化，主要损失发生在预抓取端点/路径搜索；已确认存在漏解。** 离线同状态诊断已分别证明“起点高度未覆盖”和“路径图未考虑可达性导致遗漏另一条路径”。另外仍有前伸反馈累积、接触改变目标、未建立承重抓持等问题，详见下文。

使用GPU0运行筐内、GPU3运行外部，各seed 0～199，`pick_only`、正式严格验收、每请求最多5000个正式控制步。初始化和规划拒绝均计入分母。成功要求完成抓取、净抬升至少90mm及终末保持，不包含放置。与上轮相同seed的场景/资产标识已核对；物理初始化存在差异，这里报告描述性变化，不将它当作严格相同初态的配对因果实验。

本轮抓取源文件未修改。外部后100个请求曾因前伸长度计算异常而整批中断，随后重跑；补跑评测封装只将同一已知异常隔离为该请求失败，不产生替代轨迹，不改变其他请求的控制流程或成功阈值。原中断批次不重复计入结果。完整异常记录见后文。

## 最终失败阶段

这一表是程序最终停止位置，不能代替根因。例如前伸已把物体带走，最终会落在闭合失败；抬升失稳后恢复失败，最终会落在恢复阶段。

| 最终失败阶段 | 筐内 | 外部 | 合计 |
| --- | ---: | ---: | ---: |
| 初始化（`INITIALIZATION`） | 1 | 5 | 6 |
| 机械臂对准/预抓取规划（`MOVE_TO_GRASP`） | 5 | 141 | 146 |
| 前伸（`AXIAL_INSERT`） | 0 | 3 | 3 |
| 闭合（`GRASP_OBJECT`） | 17 | 10 | 27 |
| 抬升（`LIFT_OBJECT`） | 8 | 5 | 13 |
| 失稳后的恢复（`RECOVER_DROPPED_OBJECT`） | 14 | 5 | 19 |
| **合计** | **45** | **169** | **214** |

## 跨阶段证据分型

每个失败请求只分配一个主型；恢复是后续结果，追溯到之前的抬升事件。以下是可复核的信号分型：位移、末端误差、力阈值不能单独证明唯一物理原因；下节对典型案例再结合视频、受力方向及离线反事实进行归因。

| 主型 | 筐内 | 外部 | 合计 | 判定证据 |
| --- | ---: | ---: | ---: | --- |
| 候选端点全被拒绝 | 0 | 139 | 139 | 合格端点数为0；须进一步区分逆解、姿态阈值与几何否决 |
| 已有端点，未找到通过路径 | 5 | 2 | 7 | 合格端点≥1，但送检路径全未通过 |
| 前伸中目标已明显下落 | 1 | 0 | 1 | 前伸中目标最大下降>200mm，随后闭合失败 |
| 前伸中目标移动，随后闭合失败 | 14 | 7 | 21 | 最后一次前伸目标最大位移>10mm，闭合未通过 |
| 到原终点但未形成双侧闭合 | 2 | 3 | 5 | 末端距终点≤12mm，目标位移≤10mm，闭合未通过 |
| 前伸跟踪不收敛 | 0 | 2 | 2 | 前伸阶段正式控制预算结束 |
| 前伸长度计算异常 | 0 | 1 | 1 | 根部距离迭代256次仍未给出长度，未发布该段轨迹 |
| 抬升相对滑移，末尾仍双侧接触 | 11 | 3 | 14 | 最后抬升末尾两指均≥1N，但相对运动触发失稳 |
| 抬升相对滑移/失去接触 | 11 | 6 | 17 | 最后抬升末尾至少一侧<1N |
| 非足端异常场景接触中止 | 0 | 1 | 1 | 场景接触力>20N连续3帧；不归为滑移 |
| 场景支撑采样未通过 | 0 | 5 | 5 | 尚未进入物理初始化 |
| 物理初始化准入未通过 | 1 | 0 | 1 | 物理初态检查未通过 |
| **合计** | **45** | **169** | **214** | 逐例来源、度量和阶段见分型JSON |

## 失败机制：先追溯上游，再看最终报错

### 1. 外部抓取的主要损失发生在发布对准轨迹之前

本轮预抓取搜索使用75个候选（15种朝向×5种位置），再选择最多6条路径送检。`MOVE_TO_GRASP`失败必须拆成“候选端点全被拒绝”和“已有端点，但没有通过验证的到达路径”。两者都不能直接解释成场景物理无解。

外部141例该阶段失败中，139例没有合格端点，2例已有端点但未找到通过路径。139例无端点中，136例为俯抓、3例为侧抓；其中87例所有候选都没有通过4mm位置残差，另外52例有位置通过的候选、但被其余条件组合否决。**129例的名义起点高度集中在地面上方约0.30m**，与下面同状态“上移起点即可找到合格路径”的证据一致，说明不是一个孤立物体特例。

为区分搜索遗漏与真实约束，诊断程序从本轮控制记录恢复第一次规划的状态，在同一场景中重新计算；不发布控制指令，不改变正式评测结果。四例的原始合格端点数均被复现。诊断有以下明确结论：

| 案例 | 原搜索发生什么 | 受控诊断 | 结论 |
| --- | --- | --- | --- |
| 外部0，瓶子032，俯抓 | 原候选没有合格端点，最小位置残差约6.4mm | 朝向和竖直前伸线保持不变，将起点上移100mm；得到28个合格端点，6条送检路径全部通过 | **起点轴向高度覆盖不足，确实漏解** |
| 外部34，玩具狗，俯抓 | 有1个合格端点；几何路径存在，但密集逆解验证失败，路径最大位置残差约534mm | 同一端点，让路径图搜索同时考虑边的可达性；得到4个路径节点，531个密集样本验证通过 | **原流程先选几何路径，再否决不可达路径，遗漏了另一条可达路径** |
| 外部1，热狗面包012，侧抓 | 一个候选位置残差3.21mm，但姿态残差向量约0.0156，被`1e-4`阈值拒绝 | 同一候选的实际姿态角误差约0.031rad，低于到位验收0.06rad；三种IK初值仍未得到原严格阈值下的合格端点 | **规划姿态容差明显严于到位验收；存在过度收紧嫌疑**。只验证了端点，不能由此声称整条路径合格 |
| 外部19，果汁012，侧抓 | 有6个候选通过位置、姿态和关节范围，但全部被夹爪几何检查否决 | 记录值`-1`来自活动指包围体边的相交标记 | **几何检查否决，不是逆解不可达**；该标记不是“穿入1米”，尚不能据此判定真实夹爪碰撞或保守包围体误判 |

上述结果证明至少两类流程漏解，尚未逐例证明全部141例都有合格路径。把起点上移100mm只是用于证明搜索遗漏的诊断变量，不是本轮修改方案，也不是主张所有物体统一抬高。外部34另一个诊断也发现起点上移可找到通过路径，但同端点换路径已经足以证明原路径搜索不完备。

[四例诊断完整结果](../datasets/pick/analysis/pick_alignment_400_20261111/route_probes/route_probe_results.json)。其中多初值IK、起点上移、路径图可达性均是离线诊断，不进入成功率。

**典型视频：外部0。** 视频中只有机器狗靠近；在切换到机械臂对准时，搜索失败，未发布对准轨迹。这里附视频用于说明失败发生的位置，不能靠视频本身判断可达性。

<video controls preload="metadata" width="100%" poster="../datasets/pick/analysis/pick_alignment_400_20261111/videos/external/external0_pregrasp_search_rejection_poster.jpg">
  <source src="../datasets/pick/analysis/pick_alignment_400_20261111/videos/external/external0_pregrasp_search_rejection.mp4" type="video/mp4">
</video>

[直接打开视频](../datasets/pick/analysis/pick_alignment_400_20261111/videos/external/external0_pregrasp_search_rejection.mp4)

### 2. 前伸受阻后，反馈累积和停滞判据共同放大误差

当前前伸指令是“理想轨迹位置＋累计反馈偏移”。每步偏移增量有上限，但累计偏移本身没有幅值上限或抗积分饱和。实际末端受限时，指令可以持续越过理想终点。停滞检测只要发现位置累计移动≥1mm或姿态变化≥0.01rad就重置计时；因此限位附近的摆动也会被算作“有运动”，即使它没有向目标收敛。

这不是对准阶段的反馈补偿。以下两个事件均发生在`AXIAL_INSERT`，对准已完成。

**筐内69，芥末瓶002：前伸阶段已把目标带出筐，最终闭合失败只是后果。**

- 规划轴向前伸201.30mm，受指尖到支撑面6mm限制；规划根部余量11.85mm。
- 第一处目标夹爪接触出现在记录帧361，当时侧向偏差约0.52mm。此时夹爪实际张角约59.8°，姿态误差约0.003rad，尚不是明显侧偏或张开不足。随后接触力达到数百牛，活动指法向力峰值约364N；受阻期间实际姿态误差进一步扩大到约0.65～0.69rad。
- 实际前进在约120～140mm附近受阻时，发布指令的轴向进度继续增加，曾接近495mm。
- 随后末端出现明显过冲。前伸结束时实际轴向进度418.98mm，超过规划长度约218mm；目标移动约726mm、下降约692mm。视频可见目标越过筐边落地。
- 此时q2、q4非常接近物理限位，q3也接近限位。进入闭合后两侧目标接触力均为0，物体早已不在夹口中。

**归因链：接触/机构约束导致跟踪受阻 → 反馈偏移继续积累 → 限位附近仍有运动，停滞检测未及时结束 → 实际运动过冲并接触带动物体 → 目标落地 → 空闭合失败。** 不是“已夹住后因材质太滑掉落”。完整的筐壁、物体、各连杆接触对没有记录，不能进一步分解每一面筐壁的冲量。

关节发布目标的单步变化仍约≤0.06rad/20ms，说明先前的目标限速确实生效；实际关节的最大单步变化约0.117rad，约5.84rad/s。发布目标限速不能被描述成物理关节速度的硬上限。

<video controls preload="metadata" width="100%" poster="../datasets/pick/analysis/pick_alignment_400_20261111/videos/basket/basket69_insertion_windup_target_drop_poster.jpg">
  <source src="../datasets/pick/analysis/pick_alignment_400_20261111/videos/basket/basket69_insertion_windup_target_drop.mp4" type="video/mp4">
</video>

[直接打开视频](../datasets/pick/analysis/pick_alignment_400_20261111/videos/basket/basket69_insertion_windup_target_drop.mp4)

![筐内69：接触力、指令与实际前伸量、相对位移和高度](../datasets/pick/analysis/pick_alignment_400_20261111/basket_pick_69_metrics.png)

**外部20，橡胶玩具：持续前伸而不闭合。**

规划长度152.82mm。首次目标接触时侧向偏差17.23mm，随后目标移动约128mm。结束时实际轴向进度约250mm、指令约457mm，侧偏31.6mm，距规划终点仍约102mm；q3贴近物理限位。最后2秒末端仍有约15.8mm摆动范围，停滞计时不断被运动重置，直到5000步总预算结束。计数耗尽是结束方式；机制是**受限状态下反馈仍累积、抖动被当作有效运动、目标已在接触中被带离原始参考位置**。

<video controls preload="metadata" width="100%" poster="../datasets/pick/analysis/pick_alignment_400_20261111/videos/external/external20_insertion_nonconvergence_poster.jpg">
  <source src="../datasets/pick/analysis/pick_alignment_400_20261111/videos/external/external20_insertion_nonconvergence.mp4" type="video/mp4">
</video>

[直接打开视频](../datasets/pick/analysis/pick_alignment_400_20261111/videos/external/external20_insertion_nonconvergence.mp4)

### 3. 到达原计划终点，不等于目标仍在夹口中

**筐内92，粗记号笔：前伸侧偏并接触改变了目标位置，最终只剩单侧受力。** 首次目标接触时，末端偏离理想直线约10.42mm；到前伸末尾虽然距离规划终点已约4mm，但目标相对前伸开始已经移动约35mm。闭合阶段固定指始终没有≥1N目标接触，活动指最终约8.89N。正确的机制描述是“真实前伸运动与目标位置发生变化，随后未形成双侧包夹”，不能写成“规划终点已到，所以对准和前伸没有问题”。本例的紫色果汁瓶是干扰物，目标是细长记号笔。

<video controls preload="metadata" width="100%" poster="../datasets/pick/analysis/pick_alignment_400_20261111/videos/basket/basket92_unilateral_closure_poster.jpg">
  <source src="../datasets/pick/analysis/pick_alignment_400_20261111/videos/basket/basket92_unilateral_closure.mp4" type="video/mp4">
</video>

[直接打开视频](../datasets/pick/analysis/pick_alignment_400_20261111/videos/basket/basket92_unilateral_closure.mp4)

**外部76，方糖002：确实到达原终点，但两侧都没有目标接触。** 前伸最终位置误差约0.86mm，目标基本没有移动；全过程两指对目标均为0N。该次俯抓被指尖到支撑面6mm截停，根部到目标仍有约76.4mm余量。视频中方糖位于合拢夹口的侧方；末尾实际张角已约0.0054rad，基本闭合，物体中心在工具系约为`[111, -20, +38]mm`，工具Z为闭合方向。说明“小物体＋当前夹爪姿态＋支撑面截停”的组合没有形成可捕获的包夹几何：原终点已到、夹爪也确实闭合，但目标没有落入闭合夹口。应检查全开夹口居中选择的直线，在被支撑面截停时是否仍能包住目标，不能把它归因于轴向反馈未到位或抓力不足。

<video controls preload="metadata" width="100%" poster="../datasets/pick/analysis/pick_alignment_400_20261111/videos/external/external76_at_goal_no_contact_poster.jpg">
  <source src="../datasets/pick/analysis/pick_alignment_400_20261111/videos/external/external76_at_goal_no_contact.mp4" type="video/mp4">
</video>

[直接打开视频](../datasets/pick/analysis/pick_alignment_400_20261111/videos/external/external76_at_goal_no_contact.mp4)

### 4. 双侧接触不等于已经建立承重力闭合

**筐内33，棉花糖005：夹爪上升，目标仍由筐底支撑，随后夹爪从目标旁滑开。** 最后一次抬升中TCP上升约31mm，目标只上升0.78mm；目标相对夹爪沿工具X方向位移约36.2mm。虽有181帧双侧≥1N接触，末尾已双侧归零。画面中的蓝色冰块是干扰物，目标为夹口处的棉花糖。

受力记录给出了比“夹得不牢”更具体的解释：抬升最初30帧，两指法向力作用到物体的合计竖直分量约**向下8.26N**，摩擦竖直分量约**向上6.66N**，合计仍向下约1.60N；目标重力约1.26N。接触法向并不是理想水平侧夹，向上的摩擦没有抵消接触法向的向下分量，目标继续由支撑面承托。夹爪上行时接触点相对目标滑动，最终失去接触。这一具体接触姿态没有形成承重抓持，不能据此否定该资产在其他姿态下的抓取审核。

<video controls preload="metadata" width="100%" poster="../datasets/pick/analysis/pick_alignment_400_20261111/videos/basket/basket33_no_loadbearing_lift_poster.jpg">
  <source src="../datasets/pick/analysis/pick_alignment_400_20261111/videos/basket/basket33_no_loadbearing_lift.mp4" type="video/mp4">
</video>

[直接打开视频](../datasets/pick/analysis/pick_alignment_400_20261111/videos/basket/basket33_no_loadbearing_lift.mp4)

**外部30，面霜罐：抬起后相对滑移和转动，逐渐丢失一侧接触。** 最后一次抬升中TCP上升69.3mm，目标上升42.3mm，相对位移35.6mm、相对转角54.5°，末尾固定指0N、活动指约9.87N。该段平均夹爪向上合力约0.80N，小于重力约0.98N；同时出现明显转动和单侧接触丢失。前伸时也存在接触：首次目标接触侧偏33.6mm，目标在前伸中移动约95.8mm。因而本例同时暴露“前伸过程中接触改变目标”和“闭合后的接触分布无法稳定承重”；不能只归因于罐体光滑。

<video controls preload="metadata" width="100%" poster="../datasets/pick/analysis/pick_alignment_400_20261111/videos/external/external30_lift_slip_poster.jpg">
  <source src="../datasets/pick/analysis/pick_alignment_400_20261111/videos/external/external30_lift_slip.mp4" type="video/mp4">
</video>

[直接打开视频](../datasets/pick/analysis/pick_alignment_400_20261111/videos/external/external30_lift_slip.mp4)

### 5. 部分“失物”是相对运动触发拒收，结束时仍在双侧接触

**筐内13，泡沫块061。** 最后一次抬升TCP上升51.89mm、目标上升36.12mm。目标在工具系相对位移16.66mm，其中工具X方向15.94mm，转角22.14°；末尾两侧接触力仍有2.72N、4.15N。这与15mm相对位移持续10帧的失物规则相符，但证据不支持“此刻已完全脱离夹爪”。应记为**带相对滑移/转动的抓持被判失稳**。目前也没有完成所要求的90mm净抬升和最终保持，不能擅自改算成功。

抓取物体需要的是接触位置、法向、摩擦和力矩共同支持承重；双侧有力只证明存在接触。受力点位于两侧、甚至总向上力某时超过重力，也不能单独证明转动受约束或之后可以持续保持。

<video controls preload="metadata" width="100%" poster="../datasets/pick/analysis/pick_alignment_400_20261111/videos/basket/basket13_relative_seating_poster.jpg">
  <source src="../datasets/pick/analysis/pick_alignment_400_20261111/videos/basket/basket13_relative_seating.mp4" type="video/mp4">
</video>

[直接打开视频](../datasets/pick/analysis/pick_alignment_400_20261111/videos/basket/basket13_relative_seating.mp4)

[七例详细轨迹与物理量](../datasets/pick/analysis/pick_alignment_400_20261111/representative_case_details.json) · [三例法向/摩擦竖直分量](../datasets/pick/analysis/pick_alignment_400_20261111/contact_load_balance.json)。这些力只包含夹爪与目标的接触，不包含筐底、桌面及干扰物的全部支撑反力；平均力也不能替代瞬时动力学平衡。

外部147在抬升最初15帧因非足端异常场景接触中止：该检查最大约23.18N，末尾连续3帧超过20N。同期目标相对夹爪位移仅约0.07mm，末尾仍双侧受力，因此已单列为“异常场景接触”，不归到滑移失物。现有记录缺少完整接触对，尚未确定具体相碰的场景表面。

## 对准碰撞审计

本轮共审计249个实际执行过机械臂对准的请求，发现两指—目标≥1N接触0例，另有单步目标位移>3mm但无夹爪力证据的待核案例0例。对准规划未发布即失败的请求不虚计为‘检查过轨迹’。

检查包括成功请求。传感器证据覆盖两指与目标之间的力；另用目标单帧位移筛查异常。目标位移本身不是碰撞证明，未发现夹爪接触也不等于全机械臂所有连杆绝无碰撞。原始常规记录没有逐连杆—目标的完整接触对，不能把本次结果写成“已经证明全程无碰撞”。

[完整对准审计](../datasets/pick/analysis/pick_alignment_400_20261111/alignment_contact_audit.json)。本轮没有给对准阶段加入任何反馈补偿。

## 初始化与运行异常

筐内23在最后一次初始化检查时，目标/干扰物在筐内、支撑、稳定性均通过，摆放类别也已按最终姿态回退；实际未通过的是非足端异常接触，观测约127.4N。其重试历史还出现过越筐和无法生成无穿入摆放。这里不能写成“姿态类别不匹配”或单纯“重试次数耗尽”；记录未保存足够的逐接触对数据，无法指明127.4N具体来自哪个连杆与哪个表面。

外部35、36、54、102、184在场景采样阶段即未生成合格物理初态。每例1000个候选中都有家具表面候选，但家具支撑、可用家具边缘和最终要求的支撑类型通过数为0。已知机制是**当前场景几何与支撑筛选未给出满足请求的家具放置候选**，而非落地后一直滚动。这五例没有进入物理仿真，不能提供不存在的初始化物理视频；候选统计保存在逐例事实中。

外部seed100～199的原始批次在前伸长度计算中触发`Root-distance iteration exceeded 256 steps`，整个进程退出，因而原批次没有完整验收结果。该批次保留，未将中间成功数计入最终结果。随后用相同seed重新运行，评测封装只捕获这一个已知异常，定位未收敛的行、保存冻结参考状态并将该请求记失败；其余行继续执行原方法。没有将异常算成功、提供替代轨迹或放宽任何阈值。封装源文件可在[评测工具目录](../datasets/pick/analysis/pick_alignment_400_20261111/analysis_tools/isolate_entry.py)审阅。

补跑准确定位到**外部179，银色Android公仔**。沿保存的同一冻结直线以1mm间距扫描0～1m，根部距离最小约**11.80mm**，发生在前进约212mm处，此后距离增大。终止条件要求≤6mm；该例是侧抓，支撑面长度上限为无穷。现有迭代没有处理“已过最近点但仍达不到阈值”，继续增长到18.16m后抛异常。**18.16m是失败的计算中间值，没有生成并发布这段物理轨迹。** 这里揭示的是“当前已选直线与有限根部表面的最近距离达不到终止阈值，代码却假定一直前进必然达到”的设计缺口，不是证明物体整体无可抓路径，也不是简单的256次次数不够。

![外部179：沿已选直线的根部距离，经过最近点仍高于6mm](../datasets/pick/analysis/pick_alignment_400_20261111/external_179_root_distance_curve.png)

[冻结状态及异常现场](../datasets/pick/analysis/pick_alignment_400_20261111/exception_evidence/seed_179.json) · [同状态几何扫描](../datasets/pick/analysis/pick_alignment_400_20261111/runtime_exception_geometry_probe.json)。该请求计入本轮失败。

## 视频、原始记录与可信度

视频是直接恢复本轮原始控制记录的可视化回放，未重新执行控制器、未步进物理。每帧文字给出seed、原始帧号、仿真时刻、阶段和两指目标接触力；多段剪辑保留原始帧号跳转，播放速度为真实仿真时间。六视角画面中的目标可能被夹爪遮挡，应同时核对腕部和筐侧/后方视角。

8段视频均已完整解码校验，帧数、25fps、1920×1056分辨率和来源哈希一致；回放物理步数与控制器调用均为0。恢复状态的最大数值差为0.122mm量级（世界坐标平移的浮点量化），未用回放重新评定物理成功。已检查封面和关键事件帧。[视频校验清单](../datasets/pick/analysis/pick_alignment_400_20261111/video_validation.json)。

原始控制记录归档在`/mnt/data2/yangfeihong/pick_alignment_400_20261111/canonical`。报告目录保存逐例事实、汇总、视频和来源哈希；运行中断的原批次单独保留，不重复计入400个请求。

- [400请求结果及失败阶段](../datasets/pick/analysis/pick_alignment_400_20261111/results.json)
- [逐例事实与初始化诊断](../datasets/pick/analysis/pick_alignment_400_20261111/trial_facts.json)
- [互斥证据分型与每例依据](../datasets/pick/analysis/pick_alignment_400_20261111/mechanism_classification.json)
- [完整性核对](../datasets/pick/analysis/pick_alignment_400_20261111/completion_audit.json)
- [本轮抓取源码未变化核对](../datasets/pick/analysis/pick_alignment_400_20261111/source_audit.json)
- [原始控制记录归档清单](../datasets/pick/analysis/pick_alignment_400_20261111/archive_manifest.json)
