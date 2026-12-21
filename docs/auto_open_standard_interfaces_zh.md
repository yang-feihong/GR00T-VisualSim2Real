# 共用控制与数据接口

本页相关章节：

- [规划位置标准](#planning-tolerance)
- [EE记录与夹爪限速](#ee-recording)
- [机械臂与门锁物理配置](#dynamics)
- [相机取图与补图](#rendering)
- [鱼眼边缘增强](#fisheye-border)

## 开门阶段名称

阶段采用动作名称；名称不代表已建立接触，也不代表另一种控制接口。数值ID固定，运行时不提供旧名称别名；历史采集文件保持原样，新日志与入口参数使用下列名称。

| ID | 名称 | 行为 |
|---|---|---|
| 1 | `APPROACH_HANDLE` | 底盘到握把操作站位 |
| 2 | `MOVE_TO_PREGRASP` | 避让把手后到预抓取点 |
| 3 | `OPEN_GRIPPER` | 张开夹爪 |
| 4 | `INSERT_AROUND_HANDLE` | 前伸使把手进入夹爪槽内 |
| 5 | `GRASP_HANDLE` | 闭爪并形成稳定夹持 |
| 6 | `PRESS_HANDLE` | 下压把手释放锁舌 |
| 7 | `OPEN_DOOR_WITH_HANDLE` | 握住把手绕门轴推/拉出门缝 |
| 8 | `RESET_HANDLE` | 把手旋转复位 |
| 9 | `RELEASE_HANDLE` | 张爪并解除上下爪对把手的约束 |
| 10 | `WITHDRAW_FROM_HANDLE` | 从把手处后撤 |
| 11 | `STOW_ARM_AND_CLOSE_GRIPPER` | 收臂到收纳位并闭爪 |
| 12 | `MOVE_TO_PANEL_STATION` | 推门链路到首次推板站位 |
| 13 | `MOVE_TO_PANEL_STANDOFF` | 夹爪到门板外预留间隙位置，不要求接触 |
| 14 | `PUSH_PANEL_OPEN` | 推门板直至门角足够或需要换站 |
| 15 | `STOW_ARM_AFTER_PUSH` | 推门链路推板后收臂 |
| 16 | `ADVANCE_TO_NEXT_PUSH_STATION` | 推门链路前进到下一推板站位 |
| 17 | `PASS_THROUGH_DOORWAY` | 对准门框并穿门 |
| 18/19 | `SUCCESS` / `FAILURE` | 成功/失败终态 |
| 20 | `MOVE_TO_GAP_STATION` | 后退20 cm后到门缝操作站位 |
| 21 | `INSERT_INTO_DOOR_GAP` | 闭爪对准并伸入门缝 |
| 22 | `PRY_DOOR_OPEN` | 保持夹爪世界朝向，绕门轴拨门 |
| 23 | `STOW_ARM_AFTER_PULL` | 拉门链路拨门或推板后收臂 |
| 24 | `FOLLOW_WALL_TO_PANEL` | 沿预计算肩部轨迹贴近门板，推进受门角限制 |

`APPROACH_HANDLE` 在原有底盘到位、稳定条件满足后，额外保持当前阶段目标至少0.3秒，再进入把手操作；期间到位或稳定条件失效则重新计时，不重设EE目标。50Hz下以16个连续采样点覆盖0.3秒。此调整供下一轮采集使用，已采集数据继续有效，不追加追溯验收条件。

下一轮VLNVerse采集的 `door_latch_state`、`post_door_latch_state` 与 `handle_unlocked` 事件读取原生门锁状态机实际施加的锁定状态，保留解锁与重锁的历史记忆。`door_latch_position` 仍是锁舌位置，不能用缩回不足20mm推断门已重新锁住。`door_latch_state_definition` 在来源元数据中标明版本2及 `native_physics_locked_state`；尚无原生门锁驱动的旧式程序门沿用位置口径，并标明 `legacy_bolt_retraction_20mm`。已有数据不追溯改写。

## 分层

推门、拉门及后续任务使用相同的目标规划、控制执行和验收工具。阶段只负责选择目标、定义任务反馈及任务完成条件；不实现另一套速度控制器、逆映射、坐标转换或稳定窗口。

| 层 | 标准工具 | 阶段提供的内容 |
|---|---|---|
| 直接目标 | `arm_pose_target`、`base_target` | 目标位姿及参考坐标系 |
| 候选/路径规划 | `PosePlanningMixin._inverse_pose_bank`、`first_feasible`、`best_feasible` | 批量位姿、有效长度、任务几何条件及排序规则 |
| 底盘轨迹 | `BasePoseTrajectory.install/sample` | 路点、速度上限、可选进度门控 |
| 机械臂轨迹 | `PaddedPathBank.install_tensor/current/sample_at`、`arm_trajectory` | 已验证的位姿序列、长度及推进方式 |
| 机械臂关节 | `arm_joint_target` | 关节目标 |
| 夹爪 | `gripper_target` | 开合目标 |
| 稳定 | `update_robot_stability`、`TensorStabilityWindow` | 通用配置及任务附加条件 |
| 验收/诊断 | `record_acceptance`、`consecutive_steps` | 有名称、数值、比较符和阈值的任务条件，以及稳定结果 |

目标点不必是固定终点。根据门角/门速计算当前参考位姿，仍属于目标点模式；根据任务反馈选择预计算轨迹的采样位置，仍属于轨迹模式。反馈只修改参考或进度，不增加新的执行模式。

## 控制执行

`execution.py` 是唯一命令写入层；`TensorCommandBuffers.flush` 是唯一环境写入出口。阶段不能直接修改 `buffers.base/ee_cart/ee_quat/arm_joint/gripper`，也不能直接给环境写 teleop 命令。

### 底盘

`base_target(state, rows, xy, yaw, buffers, ...)` 统一把世界系平面位姿参考转换成低层机身系 `vx/vy/wz`。可选参数包括参考速度、验收目标、到位窗口启用、任务停止条件和运动允许条件。

`_track_station` 和 `_base_hold_command` 是标准站位/保持配置的便利调用，均进入同一个 `base_target`，不是独立控制器。轨迹的每个样本也进入同一个接口。

- 站位配置保留向目标方向的最低非零速度，以及反向前插入零指令。
- 保持、再接触和穿门保留既有反向确认/锁定配置。
- 任务停止条件与通用到位条件分开：例如接触点进入再接触范围、尾部越过门框，属于任务条件。
- 限速、到位迟滞、反向处理和稳定窗口由标准执行/验收工具维护，不能在新阶段复制控制公式。

### 接管时的站位认可和安全撤离

站位认可与单次轨迹生命周期分开保存；模型执行、专家重入和旧轨迹失效不能自行清除认可。把手站位首次查表认可需在当前 x/y 各 ±3cm、yaw ±3° 的27个邻域采样点均满足原95%门槛。认可后记录实际底盘位姿作为固定基准，距离不超过10cm、yaw变化不超过0.15rad时维持认可，不因重新查表略低于95%而撤销。基准不会随逐次小漂移移动；超过外边界后必须重新满足首次认可条件。普通专家 approach 完成既有到位与稳定验收时，同样保存实际认可基准。自然语言选择和专家重入使用同一份认可状态。

推门接管的门框投影检查仍使用默认腿姿态、排除机械臂。首次认可要求两侧各7cm、朝向误差不超过7°；若窄门居中也不足7cm，则首次认可要求该门可达到的居中裕量，不额外排除能满足5cm底线的门。已有认可维持到两侧5cm或朝向10°的外边界，撤销后必须重新进入内边界。5cm是物理底线，不能因迟滞而放宽；正向站立也无法容纳两侧5cm时仍报原宽度错误。这些检查只用于接管分流，不在移向门板站位过程中重复增加门禁。

重新 approach 前，若夹爪仍有效抓握、在把手上承力或夹爪槽仍被占据，必须先复用现有把手回正（需要时）、张爪、安全撤离和收臂轨迹。无效抓握不等于安全脱离。已脱离把手时直接使用现有 approach 规划，不额外要求机械臂先收好。释放收臂完成后保持底盘，重新判断当前阶段，再选择对应专家规划，不能自动先启动移向门板站位。

其他底盘到位判据审查：普通靠近、拉门门缝站位、沿墙移动和联合穿门使用共享内/外位置与yaw阈值及稳定窗口；首次/后续推板站位另有再接触可达迟滞（进入半径0.40m，退出半径0.45m），并组合通用到位或可达停止后的稳定验收。沿墙目标发布保留10cm规划裕量、实际验收5cm裕量，已发布目标不回撤；碰撞净空和身体穿过门框是物理条件，不为实现迟滞而放宽。

### 机械臂

只有三种执行模式：

1. `arm_pose_target`：发布EE位姿目标；默认位置为世界系，可显式指定 `frame="goal_reference_local"`，姿态仍为世界系。统一转换为低层需要的height-invariant命令。
2. `arm_trajectory`：从GPU缓存轨迹逐帧取点并通过同一EE发布接口执行；`sample_at`支持由任务反馈选择小数索引。
3. `arm_joint_target`：发布关节目标，用于保持初始/收回姿态等。

夹爪开合通过独立的 `gripper_target`，不作为第四种机械臂运动模式。失败终态停止底盘并保持最后已发布的机械臂目标，不切换到另一种隐含控制器。

目标限速及圆弧参考生成使用共享设备数学工具；没有新增按实际跟踪误差暂停轨迹、路段交界等待或逐帧重新逆映射。

## 目标与候选规划

直接目标和候选目标最终使用同一GPU逆映射。任务几何生成器可以不同，但求解与选择接口相同：

- 单点视为长度1的位姿序列。
- 多候选或整段轨迹以批量张量提交；有效长度在GPU展开，不逐环境或逐路径点调用CPU求解。
- `solve_pose_targets` 是GPU无重力稳态逆映射的唯一标准包装。
- `first_feasible`按已排序候选选首个可行项，`best_feasible`按代价选可行项；门板推弧的完整性、最小进展及碰撞净空仍是任务条件。
- 候选可行不自动等于阶段完成。最终仍以真实状态完成任务与稳定验收，不以规划解替代实际到位。

## 完成验收

任务条件与通用稳定分开计算，再组合为阶段完成条件。

- 任务条件：位置/姿态误差、门角、夹持几何、再接触可达、尾部净空等。
- 机身稳定：共享 `update_robot_stability`，可配置线/角速度、窗口时长、站高、直立性、位置/yaw误差及门速。禁止各阶段再实现一个稳定窗口。
- 机械臂稳定：共享 `TensorStabilityWindow`，使用实际位姿历史跨度；窗口长度和位置/姿态跨度阈值可以配置。
- 组合条件的连续帧计数使用 `consecutive_steps`，不能用瞬时满足替代规定时长。
- `record_acceptance`统一记录每项实际值、阈值、满足帧数、连续窗口和独立阻塞情况。诊断是被动观察，不改变控制决策。

当前阶段参数沿用已验证值，没有为接口重构放宽阈值、碰撞规则或预算。

## 全阶段约束

`stage_interfaces.py` 将底盘模式限定为目标/轨迹，机械臂模式限定为EE目标/EE轨迹/关节目标，目标来源限定为直接/候选。初始化检查全部Stage均有接口声明；新增Stage必须同时定义接口契约。

结构测试检查FSM没有直接命令写入，也不直接调用底盘速度控制公式；执行和规划接口不得读取GPU张量到CPU。单环境和多环境使用同一实现，没有标量兼容控制路径。

旧CPU稳态求解器、路径worker及标量控制/规划实现已删除，不保留备用执行链路。初始化只解析URDF静态关节限位；日志与视频的CPU处理不属于控制求解路径。

## 当前验证入口

接口契约、控制执行和验收规则由对应源码及结构测试维护。完整任务结果分别见[开门概览](auto_open_gpu_batch_status_zh.md)和[抓取概览](pick_gpu_batch_status_zh.md)；不把接口重构时的旧批次成功率作为当前控制能力。


<a id="planning-tolerance"></a>

## 规划位置标准

开门、外部抓取和背筐抓取共用 `PLANNING_POSITION_TOLERANCE_M = 0.004`，按三维位置误差的长度判断。

|链路|覆盖位置检查|
|---|---|
|抓取|预抓取候选、路线连接、前伸角度与深度候选、对准与前伸路径、轨迹发布、抬起与恢复路径|
|开门|预抓取候选与选中路径、接近门板路线、门板接触目标、推板预测路径、收臂目标及规划诊断|

4mm是规划位置标准；朝向、关节限位、碰撞间隙以及实际执行验收仍使用各自定义。外部低于30cm的前伸保留在线反馈，已有低处指令补偿通过连续抬起释放。候选和路径检查包含边界用例：3.9mm可通过，4.1mm被拒绝。

抓取的近障碍起点、有限已有残差衔接及候选选择见[轨迹规划](vlnverse_pick_workflow_zh.md#planning)。完整实测范围分别见[开门概览](auto_open_gpu_batch_status_zh.md)和[抓取概览](pick_gpu_batch_status_zh.md)；不以单项规划检查替代完整物理成功率。


<a id="ee-recording"></a>

## EE记录与夹爪限速

### 记录模式

推门、拉门、外部抓取、背筐抓取共用同一选择，适用于debug、canonical、official。

| 模式 | EE姿态 | 默认 |
|---|---|---|
| `physical` | 使用URDF末端坐标系，不额外旋转 | 是 |
| `legacy` | 在URDF末端姿态上右乘局部X轴+90度旋转 | 否 |

二者位置、height-invariant参考原点、关节角（包括q6）及关节速度完全相同。模式只影响训练数据的EE姿态表达，不改变FSM、逆映射输入或发给wholebody controller的控制指令。

```bash
# 默认physical；其他任务、seed、采集模式照常配置。
EE_RECORDING_MODE=physical AUTO_OPEN_MODE=debug DOOR_MOTION=pull \
SEED_START=1700 SEED_END=1703 bash gr00t/rl/scripts/run_auto_open.sh

# 兼容旧坐标约定。
EE_RECORDING_MODE=legacy AUTO_OPEN_MODE=canonical DOOR_MOTION=pull \
SEED_START=1700 SEED_END=2699 bash gr00t/rl/scripts/run_auto_open.sh
```

底层Python入口对应参数为`--ee_recording_mode physical|legacy`。非法取值立即报错，不静默回退。

### 数据标记

每个shard的`meta/info.json`、`meta/simulation_provenance.json`、`meta/acceptance_report.json`，以及整批`manifest.json`、`acceptance_report.json`和中文摘要，均记录模式及旋转定义：

```json
{
  "ee_recording_mode": "physical",
  "ee_frame": {
    "reference": "urdf_gripper_link",
    "local_x_rotation_from_urdf_deg": 0,
    "composition": "R_recorded = R_urdf @ Rx(local_x_rotation_from_urdf_deg)",
    "position_unchanged": true,
    "joint_angles_unchanged": true
  }
}
```

`legacy`对应的旋转角为90。训练字段`observation.state[49:58]`、`action[5:14]`、`action[16:25]`共同采用所选模式，rot6d仍按旋转矩阵前两列保存。

原始审计字段保留各自语义：推拉门的`ee_pose_world_xyzw`采用所选记录模式，`gripper_ee_pose_world_xyzw`始终是仿真物理坐标；抓取的`ee_pose_world_xyzw`和`post_ee_pose_world_xyzw`始终是仿真物理坐标，不随训练数据模式转换。关节和物理子步数据不变。

同一数据集不允许混合两种模式，写入和shard聚合均检查。旧数据没有该字段时按`legacy`解读；不改写历史数据。official补图继承canonical源数据模式，不随当前默认值改标签，也不变换已保存的数值。

### 原始机械臂指令 A 与关节目标 FK 指令 B

开门、外部抓取、背筐抓取的新采集统一标记 `action_semantics_version=raw_command_and_fk_v2`。action 仍为25维，以下采用Python的0起始半开切片：

| 字段 | 含义 |
| --- | --- |
| `action[5:14]` | 原始末端指令A：直接读取本帧目标更新后的世界系XYZ和四元数，经记录坐标变换得到；不经过关节目标FK。 |
| `action[16:25]` | 指令B：对本帧下发关节目标做FK，结合帧初机身状态，经同一记录坐标变换得到。 |
| `raw_audit.ee_goal_cart_world` | A的原始世界系XYZ，单位米。 |
| `raw_audit.ee_goal_orn_quat_world` | A的原始世界系四元数，顺序`wxyz`，不附加legacy记录坐标旋转。 |
| `raw_audit.arm_joint_target_dispatched` | 本帧下发的6个关节目标，单位rad。 |
| `raw_audit.ee_command_height_invariant` / `ee_control_height_invariant` | 分别对应action的A、B区块。 |
| `raw_audit.arm_cartesian_command_active` | 本帧是否采用Cartesian控制；关节保持/收臂期间为false，此时A只是保留的Cartesian目标，不表示执行了IK。 |

A/B均按旋转矩阵前两列加XYZ编码，并采用帧初机身XY/yaw及既有`(0.22,0,0.7)`参考偏移；`ee_recording_mode`仍独立控制物理/legacy工具坐标约定。世界系原始审计字段保留仿真世界偏移，不按episode重新置零。第k行目标对应`frame_index=k`的动作区间；抓取`control_record.pt`的`post.ee_goal_cart_world[k]`、`post.ee_goal_orn_quat_world[k]`、`post.arm_position_target[k]`也属于该区间，不能因`post`命名把目标错移一帧。

这里A明确指躯干控制滤波之前的原始环境命令；不能将其标为滤波变换之后的最终IK内部目标。修复只改变被动录制，不改变目标、IK或执行行为。开门的旧`ee_inverse_input_world`字段同步改为取本帧更新后的A位置；朝向以新增四元数字段为准。

新验收分别校验两块与审计证据一致，并根据原始世界系位置、四元数及帧初机身状态独立核对A；不再要求A/B相等，也不要求它们必须不同。旧数据缺少语义版本时按`fk_alias_v1`解释，表示两个区块都来自B，不能用于声称已恢复原始A。录制端、writer及shard聚合保留此版本，禁止混合新旧语义；正式补图沿用canonical版本和原有数值，不把历史数据重新标成新数据。

### 夹爪双层限速

推门、拉门、外部抓取和背筐抓取均使用同一套双层限速，开与合都覆盖：

1. 流程层：阶段给出最终开合目标，共用`TensorCommandBuffers.flush()`按照0.8rad/s渐进发布高层指令。内部最终目标可以跳变并持续保留，不因发布一个中间值而丢失终点；即使初始化暖机直接填充缓冲，也不绕过这一发布出口。
2. 低层：收到的高层指令即使跳变，低层执行器目标仍独立限速到1rad/s。该层不回写或篡改收到的高层指令。

50Hz时，流程层每步最多变化0.016rad，低层每步最多0.02rad；两层同时存在，不是把速度相加。训练动作中的`gripper_target`记录流程限速后实际发布的高层指令；低层的`gripper_actuator_target`是独立审计量，不能替代高层动作。

高层开合统一限速0.8rad/s；低层按指令相对执行器目标的方向限速：闭合无接触1rad/s、单侧接触0.5rad/s、双侧接触0rad/s，打开始终1rad/s。接触消失后立即恢复对应速度，不改写高层指令。PhysX夹爪关节速度上限为1rad/s，机械臂六关节仍保持原20rad/s配置。

初始化/状态回放的关节位置写回不是正常控制执行，不做轨迹限速。该改动影响实际开合耗时，不能用改动前的成功率冒充改动后的闭环验收。


<a id="dynamics"></a>

## 机械臂与门锁物理配置

### 门锁

门使用嵌入式斜面锁舌：中心位于门板法向x=0，截面16×16mm，向板内延伸30mm、向锁孔伸出20mm。门框分为5个碰撞盒，形成24mm锁孔与22mm深锁槽。锁舌行程30mm，按把手45°旋转建立mimic关系；25mm回缩时有5mm清空余量。

在线场景和离线USD生成器共用 `env_rand/latch_geometry.py`，provenance记录 `latchModel=embedded_bevel_strike_v1`。

### Z1位置驱动

Python默认值统一引用 `gr00t/rl/utils/z1_gains.py`，机器人YAML、运行时drive和checkpoint加载后的实际机械臂/夹爪增益保持一致。

|关节|刚度Kp|阻尼Kd|
|---|---:|---:|
|joint1、joint3–joint6|225.28|1.5|
|joint2|279.893333|3.0|
|jointGripper|85.333333|1.0|

每个物理子步使用PhysX `get_gravity_compensation_forces()`为六个机械臂关节提供重力前馈，按既有力矩上限裁剪。浮动底座跳过根部6个广义力索引；固定底座不跳过。重复设置不累加，腿部与夹爪不受该补偿器修改，关闭时清除残余前馈。

### 关节摩擦

|关节|静摩擦Nm|动摩擦Nm|黏性摩擦Nm·s/rad|
|---|---:|---:|---:|
|joint1、joint3–joint6|0.5|0.5|0|
|joint2|1.0|1.0|0|
|jointGripper|0.25|0.25|0|

URDF、构建模板和实际USD使用相同定义。初始化时将载荷比例摩擦迁移为显式静/动摩擦力矩，重复迁移不再次缩放；仅处理机械臂和夹爪。

实际动力学配置写入采集provenance的 `arm_dynamics`。固定底座的隔离误差测试不代替带接触的完整任务验收；当前物理结果见[开门概览](auto_open_gpu_batch_status_zh.md)和[抓取概览](pick_gpu_batch_status_zh.md)。


<a id="rendering"></a>

## 相机取图与补图

共享入口 `doorman_auto_open.py` 默认使用16次直射光采样、每帧渲染2遍后取图。开门、外部和背筐的debug及正式补图共用该配置；命令行显式设置可以覆盖默认值。无相机canonical不增加逐帧取图工作。

### 逐像素物体身份

有图像的数采默认同时输出原生 `instance_id_segmentation_fast`，开门、抓取、DAgger 在线数采及 canonical 相机回放共用该链路。`--collection_instance_ids off` 可关闭；无图像 canonical 不创建标签输出。标签与 RGB 附着于同一个相机 render product，不为标签额外调用场景渲染或推进物理。

每个 episode 的 `manifest.json` 新增 `instance_segmentation`，按 RGB 的 camera key 指向标签 `index.json`。同目录 `ids.zlib` 逐帧无损压缩 uint32 ID 和独立有效像素掩码；索引记录 frame index、仿真时间、数据偏移及映射版本。`idToLabels` 给出原生 ID 对应的 USD 叶级几何路径，背景为0；ID不保证跨进程或重建场景稳定，必须使用各帧引用的映射。标签执行与 RGB 相同的像素旋转，鱼眼遮罩外的合成镜头边缘标为无效，不冒充物体身份。

通过 `EpisodeReader(root).instance_frame(camera_key, frame_index)` 读取 `(ids, valid_mask, mapping_info)`。标签不写入有损视频，也不改变原有训练 parquet 和 RGB 特征。该输出会增加缓冲、传输、压缩和磁盘开销，不承诺零额外耗时。

### 光照稳定性

场景灯光在episode内保持固定，曝光不随帧自动变化。闪烁诊断应比较编码前像素，并固定相机与物理位姿重复取图，区分渲染噪声、运动导致的画面变化和视频编码影响。

编码前像素对照确认，直射光单次采样会产生明显亮度噪声。16次采样改善波动，额外增加渲染遍数会显著增大取图开销。这里的设置不改变灯光强度、任务控制或物理轨迹。

### 多场景补图

抓取补图对每个场景使用显式可渲染几何的灯光/阴影成员链接，覆盖机器人、目标和干扰物；相机池由episode持有至记录结束，避免逐帧来回切换历史缓冲。

正式补图逐帧恢复canonical状态，不重新执行控制或推进轨迹物理。刚体位置允许一个相邻Float32值的回写舍入误差，原始误差保留；关节、姿态和速度仍使用绝对1e-5校验。大世界坐标精度校验与物理任务验收分开。

默认每卡每波最多8个抓取场景，共享最多8组相机；全部通过canonical验收的样本均分波处理。视频帧数、50Hz帧率、相机分辨率及canonical表格哈希在交付时检查。

六视角相机位置见[相机说明与预览](vlnverse_pick_workflow_zh.md#cameras)，当前真实批量补图耗时、显存和交付结果见[wholebody5采集报告](pick_wholebody5_collection_status_zh.md)。不同场景和相机规模的吞吐不能用单环境取图耗时替代。


<a id="fisheye-border"></a>

## 鱼眼边缘增强

`AutoOpenStandardEpisodeCollector` applies `FisheyeBorderAugmenter` after sensor
readback and before dataset rotation and H.264 encoding. Official dual replay
(`base_0_rgb`, `left_wrist_0_rgb`) and six-camera debug replay (`wrist`,
`trunk_front`) use this same path. The four diagnostic cameras are excluded,
even if accidentally given a fisheye spec. Non-fisheye and disabled masks are
also excluded. Direct diagnostic/preview rendering is unchanged.

The manager supplies the effective parsed spec for the episode environment,
not whichever environment last occupied a pooled rendering slot. The existing
renderer defines alpha as `clip((radius-distance)/feather, 0, 1)` when feather
is positive, otherwise `distance <= radius`. Only zero-alpha pixels are
replaced. All scene pixels, including the complete feather band, are bitwise
unchanged before video encoding. The nominal source mask is centered at
`(320,240)`, radius `262`, feather `2`, at `640x480`; this is distinct from
the OpenCV principal point `(326.60297,249.30456)`. Neither is changed by this
augmentation. Effective episode mask values always take precedence.

The reference `00000000.jpg` has textured dark housing rings. This motivates
diversity, not reproduction of that housing. Styles are sampled independently
per episode seed and source camera name:

| Style | Probability | Components |
| --- | --- | --- |
| black | 20% | Exactly zero |
| dark_neutral | 15% | Dark level and fine noise |
| mottled | 25% | Dark level, smooth spatial mottling, noise |
| annular | 25% | Mottling, radial-distance rings, noise |
| radial_fine | 15% | Mottling, rings, angular fine striations, noise |

Uniform parameter ranges, in 8-bit RGB levels/pixels unless noted:
base luminance 5-42; ring amplitude 2-14 and period 5-28 px; mottle amplitude
2-10 and scale 18-65 px; fine radial amplitude 1-5 and integer angular
frequency 70-240; Gaussian noise standard deviation 0.5-2.5; independent RGB
gains 0.90-1.10; phases 0-2*pi. Inactive components have amplitude zero.
The outside-only transition ramp is 2-6 px. Output is rounded and clipped
to 0-80. The ramp does not shrink, expand, or blend into the scene mask.

Randomness uses local NumPy PCG64 keyed by SHA256 of version, decimal episode
seed and camera name, separated by NUL bytes. Global RNG state, batch size,
environment index, frame index, labels and scene content are not inputs.
Camera keys remain their actual source names; debug aliases are separately
keyed but follow identical distributions. Each texture is generated once and
is static throughout the episode: no temporal flicker. CPU generation and
cached masked assignment occur only at the existing CPU dataset/video boundary,
not in online simulation or the GPU control path. No per-frame random sampling
or extra GPU synchronization is added.

Actual per-camera parameters, version, RNG key, style, source shape and mask
are stored under `fisheye_border_augmentation` in episode provenance and hence
`meta/simulation_provenance.json` and per-episode reports. This is an appearance
transform, not a calibration edit. Lossy H.264 can change pixels after encoding;
the exact valid-pixel guarantee applies to RGB arrays before encoding.

### Simulator-Free Verification

```bash
export PYTHONPATH="$PWD:$PWD/gr00t/rl/third_party/visual_wholebody_lowlevel${PYTHONPATH:+:$PYTHONPATH}"
python -m pytest -q gr00t/rl/tests/test_fisheye_border.py
python -m gr00t.rl.scripts.preview_fisheye_border \
  --output /tmp/fisheye_border_preview --reference 00000000.jpg
```

The preview writes a synthetic masked inspection pattern, five full-resolution
PNG samples, a contact sheet, and actual sampled parameters. The real image is
kept separately as a visual reference, not used as an assumed calibrated mask.


## 机械臂与夹爪颜色

推门、拉门、外部抓取及筐内抓取共用机械臂颜色随机化，默认开启。每个episode独立抽样：20%保留资产原始外观，80%为机械臂和固定/活动爪使用统一随机涂装。机械臂与背筐采用不同的seed随机数流，不改变场景或控制采样。只修改可视材质，不修改碰撞体、摩擦、质量、关节或控制器。

开门canonical把`arm_appearance`保存在episode的`provenance`和仿真来源元数据；抓取保存在场景episode中。正式补图使用所存参数；缺少该字段的旧数据保留原始机械臂。参数在整条轨迹内固定，不按帧重新随机化。并行环境对材质绑定进行隔离，原始外观分支不会继承其他环境的随机颜色。

`ARM_COLOR_RANDOMIZATION=off`可关闭新episode的改色，Python入口对应`--arm_color_randomization off`；此开关不会覆盖回放记录。筐内背筐的独立配置见[抓取外观说明](vlnverse_pick_workflow_zh.md#basket-appearance)。

验证包括实际机器人USD的固定/活动爪覆盖、原始外观分支、独立seed流、并行克隆材质隔离，以及已有几何/关节/物理属性和绑定不变。机械臂参数采样约0.036ms/episode；USD材质设置首次约39ms、热缓存约0.54ms/机械臂。以上为离线设置微基准，不代表整批采集耗时。无相机canonical跳过可视材质操作。

四类任务均完成两环境、正式双相机的静态取图核验，覆盖原始外观与随机外观。下表为同一场景切换两轮外观后，排除每次切换的首帧预热，取4次取图耗时的中位数；一批指两环境的双相机图像。

|任务|原始外观（秒/批）|随机外观（秒/批）|相对差值|
|---|---:|---:|---:|
|推门|0.145|0.135|-7.1%|
|拉门|0.129|0.131|+1.6%|
|外部抓取|0.128|0.138|+7.0%|
|筐内抓取（含背筐）|0.127|0.145|+14.0%|

这是静态小样本渲染评估，不能替代长批次补图吞吐测试。筐内样本有约14%的取图增量，不能视为零开销；无相机canonical不执行这些着色器。VLNVerse场景在切换材质后的首帧包含约60秒资源预热，两种外观均出现；表格不将该预热计入稳态取图。
