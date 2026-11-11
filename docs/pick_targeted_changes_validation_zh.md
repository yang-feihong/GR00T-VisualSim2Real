# 抓取目标直线与执行反馈

**抓取使用一条固定起点、方向、腕姿的前伸目标直线。执行根据实际偏差修正命令；到达终点或持续纠偏仍不动，就结束前伸并闭爪。抓持是否成立，由闭爪后的双侧受力判断。** 筐内、外部、仅抓取和取放共用这条链路。

## 目标轨迹

|要素|当前定义|
|---|---|
|张开角度|60°|
|起点|准备起点时计算一次两指相对物体的横向位置，优先两侧等裕量|
|窄空间|靠壁侧裕量可以更小；缝隙不足时，将这一侧手指对准缝隙中心，理想路线允许与目标或筐壁相交|
|方向|侧抓沿世界水平面；俯抓沿世界竖直向下|
|腕姿|前伸全程固定，不在前伸规划中搜索或更换腕姿|
|终点|根部到物体的三维距离达到6mm；俯抓还可由两指尖端到支撑面的距离达到6mm确定终点，先到者生效|

根部指夹口底部朝向物体的有限实体内掌表面，采用真实碰撞网格的三维最短距离。夹爪轴向伸入量、目标直线行程、根部间隙是三个不同量，分别记录。

起点一旦选定，目标直线就不会随深度重新侧移。实际位置或腕姿出现跟踪偏差时，也不会据此重定义这条目标线。前伸目标的发布不以IK、碰撞、最低伸入比例、预计摩擦或预计闭合支撑进行拒绝；物体目标位姿不做推移。

## 执行与闭爪

实际命令是目标直线上的参考位姿叠加反馈修正。轴向与侧向均根据误差累积反向纠偏；修正命令不写回目标直线。

到达目标终点，或持续纠偏但实际位姿不再响应，就停止前伸，在实际停止位姿闭爪。当前反馈用0.5mm误差死区，命令修正每轴限速20mm/s；终点位置容差4mm。持续纠偏时，位置不足1mm、姿态不足0.01rad的变化保持1.5秒，判为不再响应。机械臂对准到前伸起点的过程独立处理：搜索可达起点，验证到达路径，按时序发布已验证轨迹，不追加反馈补偿；到位按12mm／0.06rad／稳定连续10帧验收。详见[对准流程与验证](pick_alignment_reachability_validation_zh.md)。

前伸中的接触、受力或阶段计时不作为拒收条件。开爪持续受阻时仍保持60°目标，并继续流程。结束前伸后保持实际停止位置，避免闭爪时继续追逐受阻的终点。

闭爪接受条件为两侧分别达到1N受力，沿用5帧接触记忆与10帧确认。预计摩擦、接触点方向、末端误差、夹爪速度和接触峰值均不构成额外抓持拒收条件。闭爪后仍不能形成双侧受力，才在抓持阶段结束该次尝试。

## 当前案例视频

视频覆盖到达前伸起点、张开、直线前伸及闭爪，画面顶部标注实际q6角度与阶段；六个视角包含物体侧视、俯视及机器人后视。由本次物理核查的原始状态逐帧回放，播放为正常速度，截止闭爪判断，不包含后续抬升。

**高尔夫球058／筐内28：q6旋转仍存在，尚未解决。** 起点准备时q6由0.3°变为−26.5°；前伸结束为−23.6°，闭爪结束为−16.2°。球被判为方向不敏感，规划未追加物体方向对齐；但末端姿态规则没有约束实际q6保持原值。具体关节旋转成因仍需进一步核查，不能把固定前伸腕姿视为已解决q6旋转。

[高尔夫球058／筐内28视频](../datasets/pick/analysis/pick_straight_insertion_20261110/videos/golf_ball058_basket28_current.mp4)（13.52秒；前2.96秒为起点准备）

<video controls preload="none" width="960" poster="../datasets/pick/analysis/pick_straight_insertion_20261110/videos/golf_ball058_basket28_current_poster.jpg" src="../datasets/pick/analysis/pick_straight_insertion_20261110/videos/golf_ball058_basket28_current.mp4"></video>

[睫毛膏包装盒／筐内7视频](../datasets/pick/analysis/pick_straight_insertion_20261110/videos/mascara_box_basket7_current.mp4)（10.12秒）

<video controls preload="none" width="960" poster="../datasets/pick/analysis/pick_straight_insertion_20261110/videos/mascara_box_basket7_current_poster.jpg" src="../datasets/pick/analysis/pick_straight_insertion_20261110/videos/mascara_box_basket7_current.mp4"></video>

[回放来源、文件校验值和状态还原核查](../datasets/pick/analysis/pick_straight_insertion_20261110/videos/replay_manifest.json)。

## 初始化验收

筐内和外部共用以下规则：先按审核台账等概率抽主要落姿组，再抽组内细分姿态用于摆放；物理落稳后，按台账中最接近的细分姿态判断所属组。同组内滚动或转动通过姿态项，跨组变化不通过。运行时不重新发现或合并落姿类别。支撑、位置、实际静止和异常接触仍分别检查。

每个seed最多8次初始化验收，包含初次检查、重试、失败的重采样提案和最终复查。其中预留1次用于已通过环境的最终复查，所以持续失败时最多使用7次，不会为了用满额度再试一次。额度用尽后状态又变化，不能沿用过期的通过结果，也不再追加检查。逐次验收值记录检查序号与上限。

两类任务每次等待上限统一为300个仿真步；达到稳定条件可提前检查，不强制等待满300步。仿真中的逐帧稳定性观测不属于额外的验收重试。

临时版本与工作区均通过50项检查，覆盖CPU／GPU组内通过、跨组拒绝、重采样提案计数、复查计数和实际初始化驱动的总次数上限。另4项既有布局测试在修改前同样失败，已单独保留基线记录，没有扩大修改范围。对1,957条已有初始化物理检查记录的GPU核查中，1,029条原先拒绝的细分朝向变化仍属于抽中的组，其中971条仅因此项被拒绝；这是检查记录数，不是seed数，也不是新的任务成功率。

[修复验证与源码校验值](../datasets/pick/analysis/pick_initialization_group_fix_20261110/validation.json) · [已有物理记录核查](../datasets/pick/analysis/pick_initialization_group_fix_20261110/recorded_checks.json) · [工作区测试](../datasets/pick/analysis/pick_initialization_group_fix_20261110/workspace_validation.log)

## 当前仅抓取评估（2026-11-10）

两类任务各200 seed（0–199），四卡各100环境并行；PICK_OPERATION=pick_only。完成抬升与保持并通过严格数据验收才计为成功。场景采样、初始化与后续失败均计入200个请求的分母。使用本次快照的准入物体池与主要落姿组等概率采样，不使用定点案例的状态恢复。姿态验收按抽中的主要落姿组判断，每个seed最多8次初始化检查；筐内与外部每次等待上限均为300步，满足稳定条件提前检查。

|任务|严格成功／请求|成功率|控制器成功|
|---|---:|---:|---:|
|筐内抓取|145/200|**72.5%**|145|
|外部抓取|125/200|**62.5%**|125|

|最终失败阶段|筐内抓取|外部抓取|
|---|---:|---:|
|AXIAL_INSERT|1|7|
|GRASP_OBJECT|17|19|
|INITIALIZATION|7|22|
|LIFT_OBJECT|7|11|
|MOVE_TO_GRASP|14|13|
|RECOVER_DROPPED_OBJECT|8|3|
|VERIFY_RETENTION|1|0|

本轮保留已完成的三个100seed批次，只补跑发生计算停滞的外部0–99批次。补跑修复冻结前伸参考物体与机身状态，并限制根部距离数值迭代次数；四批包含两版代码，不能把总体差异归因于单项修改。失败归因和视频见本轮专项报告。最终失败阶段用于定位环节，不等于已确认根因；恢复失败需结合触发恢复的阶段解释。

[逐seed结果](../datasets/pick/analysis/pick_only_400_groupfix_20261110/trials.csv) · [统计与原因](../datasets/pick/analysis/pick_only_400_groupfix_20261110/results.json) · [完整性核查](../datasets/pick/analysis/pick_only_400_groupfix_20261110/completion_audit.json) · [采集来源](../datasets/pick/analysis/pick_only_400_groupfix_20261110/sources.json) · [源码指纹](../datasets/pick/analysis/pick_only_400_groupfix_20261110/source_hashes.json) · [落姿目录快照](../datasets/pick/analysis/pick_only_400_groupfix_20261110/settled_pose_registry.json)

## 验证

**154项CPU／CUDA、状态机及相邻流程检查通过。** 覆盖目标直线固定、轴向与侧向纠偏、靠壁允许相交、受阻后进入闭爪、抓持仅按双侧受力接受，以及理想参考不被实际偏差重定义。

真实碰撞体核查包含5个场景；100环境在同一GPU批次计算，均由根部或俯抓支撑面条件确定终点，目标轨迹横向偏离为零。一次100环境核查耗时约1.79秒，属于规划计算，不是仿真采集吞吐率。

物理核查从各案例已记录的预抓取状态开始，在闭爪判断处结束。**5例全部进入闭爪，前伸阶段拒收为零；4例通过双侧受力确认，1例在闭爪阶段未持续满足双侧受力。** 此处统计抓持环节，不代表四类任务的完整成功率。

|任务／物体／seed|规划根部间隙|规划指尖—支撑面间隙|终点依据|闭爪双侧受力|
|---|---:|---:|---|---|
|筐内取物／睫毛膏包装盒／7|6.0001mm|14.48mm|根部|通过|
|筐内取物／高尔夫球058／28|15.00mm|6.00mm|支撑面|通过|
|筐内取→外部放／蛋黄酱007／112|6.0019mm|29.40mm|根部|通过|
|外部取物／魔方010／52|10.82mm|6.00mm|支撑面|通过|
|外部取→筐内放／睫毛膏包装盒／159|6.0194mm|39.69mm|根部|未持续满足|

包装盒7的目标直线行程为100.43mm，是世界竖直方向的行程，不是夹爪轴向伸入量。上述距离是规划终点的几何测量；四位小数用于核对计算结果，不代表物理执行精度。

[物理核查数据](../datasets/pick/analysis/pick_straight_insertion_20261110/physical_contract_validation.json) · [真实碰撞体核查](../datasets/pick/analysis/pick_straight_insertion_20261110/current_geometry_validation.json) · [100环境GPU批次](../datasets/pick/analysis/pick_straight_insertion_20261110/gpu_batch_validation.json) · [工作区检查记录](../datasets/pick/analysis/pick_straight_insertion_20261110/workspace_validation.log) · [重试与相邻流程检查](../datasets/pick/analysis/pick_straight_insertion_20261110/adjacent_validation.log)

实现入口：[起点、直线终点与反馈](../gr00t/rl/pick/straight_insertion.py)、[规划发布](../gr00t/rl/pick/tensor_planning.py)、[执行及闭爪交接](../gr00t/rl/pick/tensor_fsm.py)。验证源码与工作区文件校验值见[验证目录](../datasets/pick/analysis/pick_straight_insertion_20261110/promotion.json)。
