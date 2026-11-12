# VLNVerse 推门200＋拉门200实验与代码原因分析

本轮之后的场景、公共机器人接口和采集链路重构见[架构与核验边界](../gr00t/rl/README.MD)。这是后续框架维护，不改变以下400轮实验结果和原始视频。

本报告仅记录本轮机器人开门实验。历史选门、资产修订与门机构验收见[资产适配报告](vlnverse_single_leaf_asset_adaptation_zh.md)，不并入本轮结果。实验于2026年11月11日至12日执行，推门、拉门各seed 0～199，四卡并行。

**400/400轮已得到真实控制终态；推门0/200成功，拉门0/200成功。主要不足在运行时靠近路线与插入规划，而非已经实测到压把手／开门阶段后失败。** 启动异常修复后原seed补跑，没有计入完成数。本轮推拉控制逻辑和控制验收阈值未改；本次报告修订只读取既有数据、分析代码，没有重启仿真。

|终止原因|推门|拉门|合计|暴露的代码不足|
|---|---:|---:|---:|---|
|靠近把手超时|120|107|227|靠近目标与路线不查询房间障碍，受阻后没有换路线／换站位机制|
|插入间距小于5mm|68|92|160|逆解可行不等于净空可行，发布路径前没有按执行期同一判据检查整条路径|
|预抓轨迹逆解未通过|5|0|5|固定底座上只搜5个俯仰，全部不通过即退出，没有底座与机械臂联合调整|
|手指接触力超过600N|7|1|8|靠近时保持初始机械臂姿态，避让距离只考虑把手附近几何，未覆盖门框及房间碰撞体|
|合计|200|200|400||

400轮均进入靠近，160轮到达插入；压把手、推拉门、通过门洞均为0轮。靠近阶段终止240轮，插入阶段终止160轮。下文区分“日志直接证明的终止机制”“代码可确认的能力缺口”和“尚不能逐例证明的物理原因”，不将所有碰撞共现都当作唯一根因。

## 一、靠近超时227轮：控制器追踪的是几何站位，没有房间避障路线

**原因链：按把手和法向生成站位 → 按固定规则退让／平移／转向 → 腿、机身或机械臂与房间物体接触 → 继续追踪原目标 → 20秒后仍未到站。** 墙、椅子、马桶等物体在旧Doorman布置中较少出现，在完整VLNVerse房间里成为主要限制。

代码依据：

- [lifecycle.py:146](/mnt/data1/yangfeihong/docker/doorman_docker_package/GR00T-VisualSim2Real/gr00t/rl/auto_open/lifecycle.py:146)：名义站位为`grasp_center_pos[:2] + 0.85 * normal`。[geometry.py:312](/mnt/data1/yangfeihong/docker/doorman_docker_package/GR00T-VisualSim2Real/gr00t/rl/auto_open/geometry.py:312)只根据初始闭爪前伸量与把手的高度关系扩大站距；它没有查询墙、家具，也没有确认站位附近能否容纳机器人。
- [base_trajectory.py:22](/mnt/data1/yangfeihong/docker/doorman_docker_package/GR00T-VisualSim2Real/gr00t/rl/auto_open/base_trajectory.py:22)：路线仅由初始位置、目标站位、目标朝向和门法向计算，最多构造先沿法向退让、再到目标的两段路线。函数没有房间碰撞几何输入。
- [tensor_fsm.py:671](/mnt/data1/yangfeihong/docker/doorman_docker_package/GR00T-VisualSim2Real/gr00t/rl/auto_open/tensor_fsm.py:671)调用上述路线；[motion_math.py:188](/mnt/data1/yangfeihong/docker/doorman_docker_package/GR00T-VisualSim2Real/gr00t/rl/robot_control/motion_math.py:188)依据位置／朝向误差及速度反馈生成命令，未使用环境障碍查询来改道。靠近状态没有受阻后重新选站位或绕行分支。

记录依据：227轮均未通过到站和稳定确认。170轮终止距离≥100mm，57轮为20～100mm，最近也有21.364mm；**没有一轮结束时已进入20mm到站内圈**。接触摘要排除普通脚掌地面支撑后，227轮均有其他接触，其中130轮涉及墙、39轮涉及椅子、31轮涉及马桶，类别相互重叠。推门seed 0／2腿部碰墙，seed 3腿部碰椅子；拉门seed 2／4腿部碰马桶。

[control.py:22](/mnt/data1/yangfeihong/docker/doorman_docker_package/GR00T-VisualSim2Real/gr00t/rl/auto_open/control.py:22)要求进入20mm、0.05rad内圈后建立25帧到站窗口，并按[execution.py:217](/mnt/data1/yangfeihong/docker/doorman_docker_package/GR00T-VisualSim2Real/gr00t/rl/robot_control/execution.py:217)确认稳定。因此这里不能说“都到位了，只因稳定太严格而失败”。另一方面，57轮末距离较近，[motion_math.py:188](/mnt/data1/yangfeihong/docker/doorman_docker_package/GR00T-VisualSim2Real/gr00t/rl/robot_control/motion_math.py:188)还包含平移0.15m/s、转动0.2rad/s的最小命令补偿；其与内圈切换的匹配是需要针对轨迹验证的收敛风险，现有统计不能证明这57轮都由此造成。

**明确不足是运行阶段缺少障碍感知的站位／路线规划及受阻恢复。** 当前记录尚不能分清每轮到底是目标站位被占据、某段路线穿过障碍，还是接触后的跟踪偏差，因此不把227轮全部写成同一个已证实的物理根因。初始化“出生点到门的位置线段无阻挡”仍按用户要求保留；这项检查不负责证明运行路线和身体扫掠无碰撞，不能把执行层缺陷归为初始化检查范围不足。

后续改进应落在运行时靠近目标与路径生成层：核验候选站位、实际退让／转向路径和机器人扫掠几何，并对受阻轨迹重新规划。本轮未实施。

### 推门seed 0：靠近时腿部碰墙

<video controls preload="metadata" width="100%" poster="../datasets/auto_open/analysis/vlnverse_push200_pull200_20261111/debug_videos/push/push_approach_wall_seed0_preview.jpg">
  <source src="../datasets/auto_open/analysis/vlnverse_push200_pull200_20261111/debug_videos/push/push_approach_wall_seed0_six.mp4" type="video/mp4">
  <a href="../datasets/auto_open/analysis/vlnverse_push200_pull200_20261111/debug_videos/push/push_approach_wall_seed0_six.mp4">打开视频</a>
</video>

### 推门seed 3：靠近时碰椅子

<video controls preload="metadata" width="100%" poster="../datasets/auto_open/analysis/vlnverse_push200_pull200_20261111/debug_videos/push/push_approach_chair_seed3_preview.jpg">
  <source src="../datasets/auto_open/analysis/vlnverse_push200_pull200_20261111/debug_videos/push/push_approach_chair_seed3_six.mp4" type="video/mp4">
  <a href="../datasets/auto_open/analysis/vlnverse_push200_pull200_20261111/debug_videos/push/push_approach_chair_seed3_six.mp4">打开视频</a>
</video>

### 拉门seed 4：靠近时碰马桶

<video controls preload="metadata" width="100%" poster="../datasets/auto_open/analysis/vlnverse_push200_pull200_20261111/debug_videos/pull/pull_approach_toilet_seed4_preview.jpg">
  <source src="../datasets/auto_open/analysis/vlnverse_push200_pull200_20261111/debug_videos/pull/pull_approach_toilet_seed4_six.mp4" type="video/mp4">
  <a href="../datasets/auto_open/analysis/vlnverse_push200_pull200_20261111/debug_videos/pull/pull_approach_toilet_seed4_six.mp4">打开视频</a>
</video>

## 二、插入失败160轮：规划检查与执行保护没有闭环

**直接原因不是“检测到碰撞”，而是插入途中几何间距首次低于5mm就立即失败；规划器没有在发布路径之前确保不会走到这个终止条件。**

代码依据：

- [tensor_stage_planning.py:438](/mnt/data1/yangfeihong/docker/doorman_docker_package/GR00T-VisualSim2Real/gr00t/rl/auto_open/tensor_stage_planning.py:438)构造0／5／10／15／20°俯仰加各seed扰动；[tensor_stage_planning.py:554](/mnt/data1/yangfeihong/docker/doorman_docker_package/GR00T-VisualSim2Real/gr00t/rl/auto_open/tensor_stage_planning.py:554)对候选轨迹族做位置／姿态逆解误差检查，选择第一个通过者。该候选筛选没有将门板5mm净空作为候选可行性判据。
- [tensor_stage_planning.py:685](/mnt/data1/yangfeihong/docker/doorman_docker_package/GR00T-VisualSim2Real/gr00t/rl/auto_open/tensor_stage_planning.py:685)计算垂向调整、把手轴向边界修正后，生成`arm_forward_path`并转入插入状态。[tensor_stage_planning.py:460](/mnt/data1/yangfeihong/docker/doorman_docker_package/GR00T-VisualSim2Real/gr00t/rl/auto_open/tensor_stage_planning.py:460)检查容量、有限数值和逆解结果，未按执行阶段同一几何点集逐路径采样检查5mm门板净空；本次`plan_center`调用也没有传`inverse_tolerance_m`启用该参数对应的精度门槛。
- [geometry.py:581](/mnt/data1/yangfeihong/docker/doorman_docker_package/GR00T-VisualSim2Real/gr00t/rl/auto_open/geometry.py:581)将固定指、移动指、TCP、腕部点集沿门法向投影，取最小值再减去门板半厚度；这是平面投影的保守间距，不是到有限门板碰撞表面的真实最近距离。
- [tensor_fsm.py:1050](/mnt/data1/yangfeihong/docker/doorman_docker_package/GR00T-VisualSim2Real/gr00t/rl/auto_open/tensor_fsm.py:1050)直接执行`panel_clearance < 0.005 → fail(code=10)`。没有先保持安全位置、回退或试下一个俯仰候选的分支。

记录依据：160轮终止间距2.705～4.970mm，中位数3.988mm；其中**102轮的5个预抓候选全部通过逆解检查，仍在插入时失败**。79轮全程没有正常脚掌支撑以外的接触，81轮记录到其他接触，不能把这160轮都当成门板实碰。

拉门seed 6是最清楚的对照：5个俯仰候选全部逆解通过；插入第42步间距从首步85.591mm降到4.902mm，立即触发失败。末端位置误差5.397mm、姿态误差0.00882rad、底座速度0.00895m/s均通过该阶段相应条件，整个片段只有正常脚掌地面支撑。机械臂尚未稳定是同帧另一个未满足条件，实际终止由间距保护直接触发，不能反写成稳定失败或真实碰撞。

**可以确认的是规划与执行约束不一致，以及遇到净空问题时没有重选候选。** 仅凭末帧间距仍不能断定是目标几何本身净空不足、执行跟踪超调，还是间距代理对该姿态过于保守；必须比较理想路径与实际路径的同点集净空，才可逐例分配这三个原因。因此本报告不声称“160轮都是假碰撞”，也不建议直接降低5mm阈值来掩盖问题。

后续应以执行层同一几何、参考系和阈值检查候选目标及整条路径，保留跟踪误差裕量，按净空与可达性共同选候选。本轮未实施。

### 拉门seed 6：没有异常接触，仍被间距保护终止

<video controls preload="metadata" width="100%" poster="../datasets/auto_open/analysis/vlnverse_push200_pull200_20261111/debug_videos/pull/pull_insert_clearance_without_contact_seed6_preview.jpg">
  <source src="../datasets/auto_open/analysis/vlnverse_push200_pull200_20261111/debug_videos/pull/pull_insert_clearance_without_contact_seed6_six.mp4" type="video/mp4">
  <a href="../datasets/auto_open/analysis/vlnverse_push200_pull200_20261111/debug_videos/pull/pull_insert_clearance_without_contact_seed6_six.mp4">打开视频</a>
</video>

### 推门seed 5：同时有门框接触的插入失败

<video controls preload="metadata" width="100%" poster="../datasets/auto_open/analysis/vlnverse_push200_pull200_20261111/debug_videos/push/push_insert_frame_seed5_preview.jpg">
  <source src="../datasets/auto_open/analysis/vlnverse_push200_pull200_20261111/debug_videos/push/push_insert_frame_seed5_six.mp4" type="video/mp4">
  <a href="../datasets/auto_open/analysis/vlnverse_push200_pull200_20261111/debug_videos/push/push_insert_frame_seed5_six.mp4">打开视频</a>
</video>

## 三、预抓规划失败5轮：有限姿态候选不通过，被当作整轮无解

**这里的代码不足是搜索范围与恢复机制有限，不能把错误名“没有可达俯仰”理解成这扇门物理上不可达。**

[tensor_stage_planning.py:438](/mnt/data1/yangfeihong/docker/doorman_docker_package/GR00T-VisualSim2Real/gr00t/rl/auto_open/tensor_stage_planning.py:438)只生成5个俯仰，[tensor_stage_planning.py:554](/mnt/data1/yangfeihong/docker/doorman_docker_package/GR00T-VisualSim2Real/gr00t/rl/auto_open/tensor_stage_planning.py:554)在当前已到站底座姿态上，检查插入、压把手及三种开门／回把手分支的整组轨迹。每个候选只要任一采样位置误差>4mm或姿态误差范数>0.0001就被拒绝，5个候选全拒绝后直接`fail(47)`；不会为此改变底座站距、横向位置或朝向再搜索。这里0.0001比较的是逆解返回的姿态误差向量范数，不能仅凭这个数就声称真实机械臂必须达到0.0001rad控制精度。

5轮分别为推门seed 14（0100 D11）、114（0203 D3）、120（0177 D4）、151／159（0270 D5）。seed 14各候选失败采样数为125、135、146、161、180；其余4轮也全部5候选为false。它们已经通过靠近到站检查，末到站距离约19.5～54.6mm；不是启动失败。

**能确认“当前底座和有限姿态族下规划没有通过”，不能确认“所有可能底座／姿态均无解”。** 原保存诊断缺少采样到具体轨迹分支的标记，尚不能确定是哪一段导致各候选失败，也不能将每次逆解不通过都称为物理不可达。这是诊断记录本身的不足。

后续应保留分支、采样位置、逆解残差与关节限位，并在底座站位和腕部姿态之间做联合候选搜索，验证现有求解器是否遗漏可行解；不靠放宽阈值宣布解决。本轮未实施。

### 推门seed 14：到站后预抓轨迹族逆解全部未通过

<video controls preload="metadata" width="100%" poster="../datasets/auto_open/analysis/vlnverse_push200_pull200_20261111/debug_videos/push_extra/push_pregrasp_unreachable_seed14_preview.jpg">
  <source src="../datasets/auto_open/analysis/vlnverse_push200_pull200_20261111/debug_videos/push_extra/push_pregrasp_unreachable_seed14_six.mp4" type="video/mp4">
  <a href="../datasets/auto_open/analysis/vlnverse_push200_pull200_20261111/debug_videos/push_extra/push_pregrasp_unreachable_seed14_six.mp4">打开视频</a>
</video>

## 四、手指力超限8轮：保护正常触发，前面的碰撞预防不足

**超过600N的终止本身有真实接触支持；不足在于靠近阶段已把保持初始姿态的夹爪带到了门框附近，而控制器直到大接触力出现才退出。**

[tensor_fsm.py:671](/mnt/data1/yangfeihong/docker/doorman_docker_package/GR00T-VisualSim2Real/gr00t/rl/auto_open/tensor_fsm.py:671)在靠近期间一直发布`initial_arm_joint_target`并闭爪。[geometry.py:312](/mnt/data1/yangfeihong/docker/doorman_docker_package/GR00T-VisualSim2Real/gr00t/rl/auto_open/geometry.py:312)测量的是闭爪前伸量与把手高度关系，不是对门框、装饰件、墙体、家具的全场景扫掠检查；[base_trajectory.py:22](/mnt/data1/yangfeihong/docker/doorman_docker_package/GR00T-VisualSim2Real/gr00t/rl/auto_open/base_trajectory.py:22)也不检查这些物体。[runtime.py:370](/mnt/data1/yangfeihong/docker/doorman_docker_package/GR00T-VisualSim2Real/gr00t/rl/auto_open/runtime.py:370)对所有活动阶段读取手指接触力，超过600N直接失败。它是力保护，并不替代几何防碰规划。

8轮全部终止于靠近阶段，均记录到夹爪／腕部接触且涉及门框。推门seed 22移动指与门框`source_0039`的接触峰值935.154N，与该轮手指力保护对应；不是把正常脚掌支撑力误算成手指力。该轮此前已有腿部撞墙，说明手指力超限是终止事件，最早路径问题出现在更前面。

代码可确认的缺口与第一类共享：**运行时路线和保持臂姿态的扫掠防碰不足**。不把门框接触归咎于“门板初始禁入清场未做”，因为后者检查的是门板初始包围范围，不能保证机器人夹爪经过门框旁时安全。后续应检查携臂路线，必要时先转为安全臂姿再靠近；本轮未实施，600N保护保留。

### 推门seed 22：移动指碰门框，峰值约935N

<video controls preload="metadata" width="100%" poster="../datasets/auto_open/analysis/vlnverse_push200_pull200_20261111/debug_videos/push_extra/push_finger_force_935N_seed22_preview.jpg">
  <source src="../datasets/auto_open/analysis/vlnverse_push200_pull200_20261111/debug_videos/push_extra/push_finger_force_935N_seed22_six.mp4" type="video/mp4">
  <a href="../datasets/auto_open/analysis/vlnverse_push200_pull200_20261111/debug_videos/push_extra/push_finger_force_935N_seed22_six.mp4">打开视频</a>
</video>

## 后续修复优先级

|优先级|修改位置与目标|需要怎样证明有效|
|---|---|---|
|1|靠近站位、路线与保持臂姿的扫掠检查；受阻可重新规划|在相同seed回归中实际绕开墙／家具并到站，不能只延长超时|
|2|预抓与插入的候选路径统一使用执行层净空约束|规划通过的路径在发布前满足净空，并核对实际跟踪误差；不删5mm保护|
|3|底座站位与预抓姿态联合搜索，保存分支失败诊断|区分有限搜索失败、逆解求解失败和真实关节限制，并展示找到的可执行路径|

第一、四类共享靠近规划缺口，合计235轮的终止都发生在相关阶段，但这不是逐轮物理根因已全部证明的数量。插入160轮是另一个独立、占比很高的瓶颈；单修靠近不会让这160轮自动成功。**本轮只分析和修订文档，不修改推拉控制，不重跑实验。**

场景／任务解耦的代码结构与迁移范围见[框架说明](../gr00t/rl/README.MD)。本轮统计及视频来源不变。

## 实验后修订：VLNVerse地面显示与原场景灯光

本次修订发生在400轮实验完成后，属于场景渲染层，不改变上述控制终态、推拉逻辑、接触记录或物理碰撞体。

此前抓取入口已隐藏默认辅助地面的可视网格，开门入口漏用了同一处理，导致辅助地面与原场景地板重叠显示。开门诊断相机还配置了强度60000／80000的任务补光；虽然原VLNVerse灯光已载入，但最终画面混入了任务灯光。开门沿用祖先路径的照明绑定，未复用抓取在RGB渲染时对实际几何逐项绑定的做法。不能把这些问题描述成VLNVerse原场景自身的地板或打光问题，也不能据此认定原400轮发生了新增的物理地面碰撞。

现在抓取、开门及其状态回放统一调用场景层 `configure_vlnverse_scene_rendering`：隐藏默认辅助地面可视网格，保留默认地面与原场景地板碰撞体；停用相机任务补光及默认备用穹顶灯；保留原场景灯光的位置、强度、曝光、颜色，在全部机器人／目标／门装配完成后统一绑定照明和阴影，RGB使用逐几何显式绑定，并隔离相邻环境。没有增加按任务选择灯光的开关。

定向USD检查7项通过，验证原灯参数、原场景地板和辅助地面碰撞属性不变，任务补光关闭，机器人及任务物体受到本环境原灯照明，相邻环境不串光。此项尚未提供新版画面的目视核验；上方7段视频仍为修订前渲染，未将旧视频冒充新版效果。

[场景渲染公共实现](../gr00t/rl/simulator/isaacsim/scene_rendering.py) · [修订核验](../datasets/auto_open/analysis/vlnverse_push200_pull200_20261111/scene_rendering_revision_validation.json)

## 实验范围与数据溯源

使用正式1187扇门目录，启动、复位和基础设施异常不计作控制完成，均修复后原seed补跑。确认CUDA OOM后复用抓取的相邻20seed共用场景方案；此前57轮有效结果保留，后续343轮分组，机器人随机化仍使用独立episode seed。实际覆盖32扇门、32场景，不是400扇不同门；统计是这400个实验请求的结果，不外推为1187扇全库成功率。四卡分别完成112、89、112、87轮。

7段视频均为本轮原始状态记录回放，1920×1056、25fps、六机位。回放时物理步数、控制调用均为0，已完整解码并核对源轨迹及视频哈希。上方使用与本地取放报告相同的HTML `video` 嵌入方式，附封面与播放器备用链接。

推拉控制模块42文件哈希不变；按授权修改过启动与记录基础设施：心跳宽限120秒、显存准入与分波、20seed选场复用、VLNVerse复位候选预算512→8192（原随机流前缀、分布与拒绝条件保留）、接触记录容量256→4096。不能声称运行代码全部未改。53项启动回归通过，正式门目录未变；400轮终态和7段视频最终核验通过，问题清单为空。该核验表示实验记录完整，**不表示机器人开门成功**。

[逐seed台账](../datasets/auto_open/analysis/vlnverse_push200_pull200_20261111/per_seed_results.csv) · [400轮终态](../datasets/auto_open/analysis/vlnverse_push200_pull200_20261111/result_analysis.json) · [本次代码原因复核与逐例证据索引](../datasets/auto_open/analysis/vlnverse_push200_pull200_20261111/code_failure_cause_analysis.json) · [原始接触摘要](../datasets/auto_open/analysis/vlnverse_push200_pull200_20261111/failure_evidence_summary.json) · [逐轮轨迹摘要](../datasets/auto_open/analysis/vlnverse_push200_pull200_20261111/raw_evidence/) · [完整交付核验](../datasets/auto_open/analysis/vlnverse_push200_pull200_20261111/completion_verification.json) · [视频核验](../datasets/auto_open/analysis/vlnverse_push200_pull200_20261111/video_validation.json) · [控制逻辑哈希审计](../datasets/auto_open/analysis/vlnverse_push200_pull200_20261111/protected_logic_audit.json) · [授权启动改动](../datasets/auto_open/analysis/vlnverse_push200_pull200_20261111/authorized_infrastructure_changes.json) · [启动失败及历史调度](../datasets/auto_open/analysis/vlnverse_push200_pull200_20261111/supervisor_progress.json)
