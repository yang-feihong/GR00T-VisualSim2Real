# 开门与抓取各阶段避障规划接入核查

核查日期：2026-11-13。基于当前工作区代码，基线主线提交为 `98e8cd6`；抬升行已按统一候选搜索修改更新，掉落恢复行已按2026-11-16的闭爪原地等待逻辑更新。其余阶段为静态调用链审查结果。

**结论：三类控制接口都有避障规划实现，但尚未覆盖全部运动阶段。**底座 Approach 已接入共享整机姿态／路线预测；抓取机械臂有夹爪路线搜索及整臂关节路线检查；开门也有面向墙、门洞或门板的专用逐点检查，但许多其他运动阶段仍只有路点、IK 或终点条件。

## 分类和统计口径

| 标记 | 分类 | 本报告的判定方式 |
|---|---|---|
| A 无运动 | 该阶段不存在相应机器狗行走或机械臂位姿运动 | 保持位置、保持关节、停止和判稳不算新的运动轨迹；空夹爪单纯开合在说明中列出 |
| B 接触操作 | 该阶段机械臂本就应该接触物体，不应避开任务接触 | 包括抓握、压把手、推／拉门板和解除接触；仅免除任务目标接触，不表示可以碰撞其他物体 |
| C 应避未接 | 该阶段应该避障，但尚未接入轨迹避障规划 | 只有 IK、关节限位、几何终点、经验路点、限速或执行中碰撞判停，均不能独立算作已接入 |
| D 已接入 | 该阶段应该避障，且已经接入避障轨迹计算／检查 | 允许候选路线而非通用搜索，允许仅检查夹爪或限定障碍的弱化版；范围写在说明中 |

- 两列分别判断：机器狗列主要指底座 `x、y、yaw` 行走；机械臂列主要指 EE／六关节运动。保持底座时的步态、稳定调节、随动俯仰或下蹲，不作为单独的行走阶段，且不据此声称这些身体变化已避障。
- 纯空夹爪开合且 EE 保持的阶段标 A；抓握／释放目标的夹爪操作标 B。机械臂相对机身不动、随底座整体移动时，机械臂列标 A，由底座列说明其包络是否纳入检查。
- **持有物体不等于整个阶段属于 B。**抬升、搬运和放置前的转移仍应避开环境；所持物体也应纳入预测。
- D 表示存在实际的轨迹几何检查，不表示检查了整个机器人、整个场景，也不表示连续时间或实际执行绝对无碰撞。仅检查终点不计 D。
- 同一阶段存在不同代码分支时分开标注，不能用某一条已检查路线代替全部分支已检查。

## 开门全部阶段

覆盖 [Stage 枚举与阶段图](../gr00t/rl/scripts/doorman_auto_open.py) 的全部 24 项。表内按执行流程排列，保留实际阶段编号。推／拉的条件分支共用一张表。

| ID | 阶段 | 机器狗行走 | 机械臂／EE | 运动与避障证据、范围 |
|---:|---|---|---|---|
| 1 | `APPROACH_HANDLE` 靠近把手 | **D 已接入** | **D 已接入** | 按把手高度与推拉方向从完整 x/y/yaw 联合分布采样；机器狗仅检查本体并规划路线，机械臂检查整臂/夹爪几何、必要后撤及局部节奏联合。每个 seed 最多 50 次目标采样，双规划通过后同步执行。[D1] |
| 2 | `MOVE_TO_PREGRASP` 移到预抓位 | A 无运动 | **D 已接入，夹爪级** | 保留原终点位姿／俯仰候选选择，调用共享 `plan_ee_path` 搜索直达或绕障路线。固定底座与夹爪开度，双夹爪采用随EE移动的OBB，检查门板、把手、门框及房间障碍；按共享规则处理起始接触退出。获选路线仍按原2mm／0.025rad采样，重采样后的参考轨迹再次通过夹爪碰撞预检，并经原IK精度验收；无解以原失败码40结束，不执行固定抬升／后撤回退。未扩展为整臂检查。[D2] |
| 3 | `OPEN_GRIPPER` 张开夹爪 | A 无运动 | A 无运动 | EE 保持预抓位，仅夹爪张开；当前状态的预抓有效性／接触检查不是新规划的机械臂轨迹。[D3] |
| 4 | `INSERT_AROUND_HANDLE` 伸入把手周围 | A 无运动 | **C 应避未接** | 使用居中／插入路径及 IK；此时目标是把手进入夹爪捕获区，尚未要求夹持接触，不能整体归入接触豁免；无完整场景路线避障。[D2][D3] |
| 5 | `GRASP_HANDLE` 抓住把手 | A 无运动 | **B 接触操作** | 闭爪建立双侧把手接触，并可能按接触状态调整 EE；任务接触不应被避开。[D3] |
| 6 | `PRESS_HANDLE` 压下把手 | A 无运动 | **B 接触操作** | 保持抓握，沿把手轴旋转；已有路径 IK，不要求夹爪避开所抓把手。[D2][D3] |
| 7 | `OPEN_DOOR_WITH_HANDLE` 持把手开门 | A 无运动 | **B 接触操作** | 保持抓握沿门轴弧线推／拉；任务目标接触为必要条件。[D3] |
| 8 | `RESET_HANDLE` 复位把手 | A 无运动 | **B 接触操作** | 保持抓握并回转把手。[D3] |
| 9 | `RELEASE_HANDLE` 释放把手 | A 无运动 | **B 接触操作** | 开爪并执行释放位姿路径，从既有接触中分离；不能要求起点已经与把手无接触。其他环境障碍未因此获得豁免。[D2][D3] |
| 10 | `WITHDRAW_FROM_HANDLE` 撤离把手 | A 无运动 | **C 应避未接** | 释放后沿法向退离，`plan_retreat → _stage_path` 生成路径并做 IK；没有场景逐点避障。与目标的初始接触分离不等于可省略后续撤离避障。[D2] |
| 11 | `STOW_ARM_AND_CLOSE_GRIPPER` 收臂并闭爪 | A 无运动 | **C 应避未接** | `plan_restore` 随机采样可达收臂目标、插值并做 IK；未检查收臂途中连杆或夹爪对场景的碰撞。[D2] |
| 20 | `MOVE_TO_GAP_STATION` 移到拉门插缝站位 | **C 应避未接** | A 无运动 | 终点有墙／门框净距检查，还会预判后续插缝；但底座的后退和移动路线未调用整条路线的碰撞检查。机械臂保持恢复后的关节。[D4][D3] |
| 21 | `INSERT_INTO_DOOR_GAP` 伸入门缝 | A 无运动 | **D 已接入，局部** | 首次插缝：IK 各采样点经 `FirstPullArmWallGPU.clearance` 检查各连杆／夹爪对墙和门洞模型的净距；后续插缝：`PullEntryGPU.plan → _route/_validate` 检查工具路径相对门、门框等局部几何。并非全场景整臂规划。该阶段终点不要求真实接触。[D4][D5] |
| 22 | `PRY_DOOR_OPEN` 从内侧拉／撬门板 | A 无运动 | **B 接触操作** | 闭爪在门板内侧沿门轴弧线施力，门板接触为任务所需。[D3] |
| 23 | `STOW_ARM_AFTER_PULL` 拉门后收臂 | A 无运动 | **C 应避未接** | 调用共享 `plan_restore` 的采样／IK／插值；没有沿途场景碰撞检查。[D2][D3] |
| 24 | `FOLLOW_WALL_TO_PANEL` 沿墙移向门板 | **C 应避未接** | A 无运动 | 有预计算肩部／门角几何曲线，并以当前肩部到门板净距决定是否推进；没有对整条底座轨迹做预先碰撞验证。运行时推进门控不计 D。[D3] |
| 12 | `MOVE_TO_PANEL_STATION` 移到推门站位 | **C 应避未接** | A 无运动 | `panel_station_waypoints` 生成底座路点并检查再接触可达性，未作整条路线场景碰撞检查；手臂保持进入前实测关节。[D3] |
| 13 | `MOVE_TO_PANEL_STANDOFF` 移到门板接触前位姿 | A 无运动 | **D 已接入（推门）；C 应避未接（拉门）** | 推门分支：`validate_panel_arrivals` 比较候选到达路线，逐点检查各连杆／夹爪对门板平面的净距。拉门分支：对目标位姿限速逼近，尚无同等到达路线碰撞验证。推门的 D 也不覆盖房间其他物体。[D6][D3] |
| 14 | `PUSH_PANEL_OPEN` 推开门板 | A 无运动 | **B 接触操作** | EE 沿门板运动施力，保持必要门板接触；开门弧线可达性预测不等于环境避障。[D2][D3] |
| 15 | `STOW_ARM_AFTER_PUSH` 推门后收臂 | A 无运动 | **C 应避未接** | 推门分支使用选定收臂目标并逐步逼近；没有沿途场景碰撞检查。拉门流程中的同类恢复转到 `STOW_ARM_AFTER_PULL`，同为 C。[D2][D3] |
| 16 | `ADVANCE_TO_NEXT_PUSH_STATION` 移到下一推门站位 | **C 应避未接** | A 无运动 | 根据肩部安全关系和再接触可达性选取底座前进目标并生成轨迹；未作整条路线场景碰撞检查。手臂保持上阶段的实测收臂关节。[D3] |
| 17 | `PASS_THROUGH_DOORWAY` 穿门 | **C 应避未接** | **C 应避未接** | 底座使用门框相对路点、肩部锚点和尾部通过判据；未接共享整机路线碰撞检查。机械臂直接恢复中间关节姿态，拉门分支延迟到穿行一段后恢复；该恢复没有单独避障路径。[D3] |
| 18 | `SUCCESS` 成功终态 | A 无运动 | A 无运动 | 保持终点／最终指令，不创建新的任务运动轨迹；不把此前路径的检查重复算到终态。[D3] |
| 19 | `FAILURE` 失败终态 | A 无运动 | A 无运动 | 停止／保持失败指令；无新的任务运动轨迹。[D3] |

### 开门核查证据

- **[D1]** [approach_planning.py](../gr00t/rl/auto_open/approach_planning.py)：`plan_approach`、`approach_scene_collision`；[pose_collision.py](../gr00t/rl/robot_control/pose_collision.py)：`sample_pose_routes`、`plan_pose_routes`、`search_pose_routes`、`route_is_clear`。
- **[D2]** [tensor_stage_planning.py](../gr00t/rl/auto_open/tensor_stage_planning.py)：`_stage_path`、`plan_pregrasp`、`plan_center`、`plan_release_open`、`plan_retreat`、`plan_restore`、`plan_push_retract`。`_stage_path` 本身处理路径 IK／有限值检查；`plan_pregrasp` 在此前调用 [pregrasp_routes.py](../gr00t/rl/auto_open/pregrasp_routes.py) 的 `plan_pregrasp_route → plan_ee_path` 完成夹爪级路线避障，其余列出的阶段未因本次修改自动接入。
- **[D3]** [tensor_fsm.py](../gr00t/rl/auto_open/tensor_fsm.py)：各 `command_*` 和 `advance_*`，尤其 `command_gap_or_wall_station`、`update_pull_panel_station`、`_command_push_station`、`command_pass_through_doorway`；[阶段定义](../gr00t/rl/scripts/doorman_auto_open.py)：`STAGE_SPECS`、`BASE_HOLD_STAGES`。
- **[D4]** [tensor_planning.py](../gr00t/rl/auto_open/tensor_planning.py)：`plan_initial_pull_station` 检查站位终点；`plan_pull_insert` 对首次插缝 IK 采样点调用整臂墙面检查。[first_pull_station.py](../gr00t/rl/auto_open/first_pull_station.py)：`station_clearances`。
- **[D5]** [first_pull_wall.py](../gr00t/rl/auto_open/first_pull_wall.py)：`FirstPullArmWallGPU.clearance` 使用连杆包络与墙／洞口模型；[pull_entry_gpu.py](../gr00t/rl/auto_open/pull_entry_gpu.py)：后续插缝的 `plan`、`_route`、`_validate`。[first_pull_entry.py](../gr00t/rl/auto_open/first_pull_entry.py) 内部分 `route_safe/collision_safe` 标记由局部几何条件直接赋值，不能单看字段名推断全场景碰撞检查；首次插缝的实际逐点整臂检查位于调用者 `plan_pull_insert`。
- **[D6]** [panel_arrival.py](../gr00t/rl/auto_open/panel_arrival.py)：`validate_panel_arrivals`，逐点 IK 后调用连杆包络的门板平面净距；[tensor_stage_planning.py](../gr00t/rl/auto_open/tensor_stage_planning.py)：`_forecast_panel_push` 中仅推门分支进入该到达路线验证，拉门分支没有进入。

## 抓取全部阶段

覆盖合并抓稳验收后的16个阶段，见 [PickStage 枚举与阶段图](../gr00t/rl/pick/stages.py) 的全部阶段，包含抓取、掉落恢复及可选放置。放置关闭时，放置专属阶段不进入；不是另一套任务入口。

| ID | 阶段 | 适用流程 | 机器狗行走 | 机械臂／EE | 运动与避障证据、范围 |
|---:|---|---|---|---|---|
| 1 | `APPROACH_OBJECT` 靠近物体 | 外部抓取；放置流程；纯筐内抓取可能保持原地 | **D 已接入（有行走分支）；A 无运动（原地分支）** | **D 已接入** | 底座 `plan_pick_approach → sample_pose_routes` 固定当前关节检查整机路线。机械臂另有相机朝向候选轨迹和逐点整臂净距检查，结合预测底座路径；在线相机朝向微调不等于重新规划。[P1][P2] |
| 16 | `PREPARE_BASKET` 转到筐侧预设姿态 | 放置开启且从筐取物 | A 无运动 | **D 已接入** | 关节模式，候选中转路线检查各连杆及夹爪，底座固定。[P3] |
| 2 | `MOVE_TO_GRASP` 移到预抓位 | 抓取、重抓 | A 无运动 | **D 已接入，夹爪级** | 直接路径失败后搜索 EE 位姿路点图，逐段检查夹爪几何及 IK；没有逐点整臂环境碰撞检查。[P4] |
| 14 | `AXIAL_INSERT` 沿固定轴伸入 | 抓取、重抓 | A 无运动 | **C 应避未接** | 沿规定轴计算插入深度，检查目标相对掌根距离和支撑面限位，再做路径可达性；没有对房间／其他物体检查整条路线。此时设计上保持张爪间隙，尚未闭爪抓握，不能将整个伸入过程归为 B。[P5] |
| 3 | `GRASP_OBJECT` 闭爪抓取 | 抓取、重抓 | A 无运动 | **B 接触操作** | 闭爪建立双侧接触，EE 可能按接触状态做横向修正；目标接触为必要条件。[P0] |
| 4 | `LIFT_OBJECT` 抬升 | 抓取、重抓 | A 无运动 | **D 已接入，夹爪＋持物级** | 直上、内收、侧移和转腕组合进入统一候选搜索，按位移／转角代价排序；所有获选路线统一通过可达性、限位、长度、持物高度与从起点开始的全路径夹爪／持物净距检查。抬升终点同时验收双侧抓握、物体稳定／速度、EE高度和原有位姿条件，连续通过50帧后直接成功或进入搬运，不再单设抓稳保持阶段。已删除独立默认分支；所有候选统一允许起始接触在前4cm行程内逐步退出，期间不允许接触加深或退出后再次碰入，终点仍须满足正常间隙；搜索无解明确失败。尚未扩展为全臂碰撞检查。[P6] |
| 15 | `RECOVER_DROPPED_OBJECT` 掉落等待 | 条件恢复分支 | A 无运动 | A 无运动 | 闭合夹爪，保持进入时的实际关节位置，底盘持续零指令，等待掉落物体稳定；没有撤离轨迹和30cm／6mm撤离验收。外部按当前物体计算靠近站位并使用普通靠近的到位阈值和底盘稳定条件分流：已到位直接对准，未到位进入普通靠近；筐内直接对准。[P7] |
| 17 | `TRANSFER_PRESET` 持物转到搬运预设位 | 放置开启 | A 无运动 | **D 已接入** | 关节模式，比较候选转移路线；检查各连杆、夹爪及所持物体对环境的净距。[P3] |
| 18 | `MOVE_TO_PLACE` 持物移到释放位 | 放置开启 | A 无运动 | **D 已接入，夹爪＋持物级** | 搜索释放位姿及到达路线，使用预抓路点规划器，并检查夹爪、所持物体；未普遍检查全臂。[P8] |
| 19 | `RELEASE_OBJECT` 释放物体 | 放置开启 | A 无运动 | **B 接触操作** | EE 保持释放位姿，开爪让物体由目标表面支撑并判稳；已有任务接触为预期。[P0] |
| 22 | `RETRACT_AFTER_PLACE` 放置后撤离 | 放置开启；需要撤离时 | A 无运动 | **D 已接入，夹爪级** | 比较直线／转向撤离候选，逐点检查张开夹爪对环境和刚释放物体的间隙，并检查后续闭爪所需空间。[P9] |
| 20 | `CLOSE_AFTER_PLACE` 放置后空夹爪闭合 | 放置开启 | A 无运动 | A 无运动 | EE 保持，仅空夹爪闭合；此前撤离分支有闭爪净距检查，不把该先决条件写成新的 EE 轨迹规划。[P0][P9] |
| 23 | `CLEAR_FOR_RESET` 为复位腾出空间 | 放置开启；必要时后退 | **D 已接入（后退分支）；A 无运动（原地即可复位）** | A 无运动 | 先检查当前站位能否复位，否则比较后退10／20／30／40cm候选，沿后退路线检查机身、机械臂和夹爪；不是共享整机模型的全部腿部检查。机械臂保持当前关节。[P9] |
| 21 | `RETURN_MIDDLE` 回到中间预设位 | 放置开启 | A 无运动 | **D 已接入** | 关节模式，候选关节路线检查各连杆及夹爪。[P3] |
| 7 | `SUCCESS` 成功终态 | 全部 | A 无运动 | A 无运动 | 停止底座，保持最终位姿／夹持；无新的任务运动轨迹。[P0] |
| 8 | `FAILURE` 失败终态 | 全部 | A 无运动 | A 无运动 | 停止底座，无新的任务运动轨迹。[P0] |

### 抓取核查证据

- **[P0]** [stages.py](../gr00t/rl/pick/stages.py)：`stage_definitions`；[tensor_fsm.py](../gr00t/rl/pick/tensor_fsm.py)：`command`、`advance`；[tensor_planning.py](../gr00t/rl/pick/tensor_planning.py)：`planning_events`。
- **[P1]** [approach_collision.py](../gr00t/rl/pick/approach_collision.py)：`plan_pick_approach`；[tensor_planning.py](../gr00t/rl/pick/tensor_planning.py)：`install_initial_external_stations`、`plan_retry_approach`。
- **[P2]** [gaze.py](../gr00t/rl/pick/gaze.py)：`plan_approach_gaze_batch`、`_gaze_inverse_samples`，路径 IK 后调用整臂 `collision.clearance`；[tensor_planning.py](../gr00t/rl/pick/tensor_planning.py)：`install_initial_external_gaze`。`collision.clearance` 与仅检查夹爪的 `gripper_clearance` 不同。
- **[P3]** [joint_planning.py](../gr00t/rl/robot_control/joint_planning.py)：`plan_joint_path`、`_plan_preset_candidates`；[transfer.py](../gr00t/rl/pick/transfer.py)：`plan_preset_batch` 只适配任务预设与持物几何；[tensor_planning.py](../gr00t/rl/pick/tensor_planning.py)：`plan_transfer_preset`。最终缓存 `joint_paths`，执行端使用 `arm_joint_target`。
- **[P4]** [ee_planning.py](../gr00t/rl/robot_control/ee_planning.py)：`plan_ee_path`、`check_edges`；[pregrasp_search.py](../gr00t/rl/pick/pregrasp_search.py)：`search_pregrasp`；[collision.py](../gr00t/rl/pick/collision.py)：`gripper_clearance`。检查夹爪表面及活动指体积边线，不是仅 EE 中心点。
- **[P5]** [straight_insertion.py](../gr00t/rl/pick/straight_insertion.py)：`plan_straight_insertion` 的目标相对距离追踪只决定固定轴深度；[tensor_planning.py](../gr00t/rl/pick/tensor_planning.py)：`plan_axial_insert` 传入的是 `target_geometry`，没有将完整场景传给这条插入路线进行避障验证。[insertion.py](../gr00t/rl/pick/insertion.py)：`balanced_placement` 的目标是张爪等间隙，而非先制造夹持接触。
- **[P6]** [lift_routes.py](../gr00t/rl/pick/lift_routes.py)：`plan_reachable_lift` 统一搜索357个平移／转腕组合，零偏移且不转腕的直上仅为其中一项；按代价排序分批检查，找到当前最低代价合法候选后不再检查更高代价批次。接受条件包含整条有效采样上的夹爪／持物净距；统一复用 `path_clearance_with_escape`，分别对夹爪和持物应用4cm起始接触退出规则。前缀仍逐点查询，不是跳过最初4cm；终点必须达到6mm正常间隙。未保留默认路线直通分支。[tensor_planning.py](../gr00t/rl/pick/tensor_planning.py)：`plan_lift` 对无合法候选的环境标记 `no_reachable_collision_free_lift_route`，禁止发布失败路线。
- **[P7]** [tensor_planning.py](../gr00t/rl/pick/tensor_planning.py)：`begin_drop_recovery`、`finish_drop_recovery`；[tensor_fsm.py](../gr00t/rl/pick/tensor_fsm.py)：闭爪、固定关节和零底盘指令，以及物体稳定验收。
- **[P8]** [place_routes.py](../gr00t/rl/pick/place_routes.py)：`plan_release_search`；[transfer.py](../gr00t/rl/pick/transfer.py)：`CarriedCollision`、`plan_place_batch`，将所持物体几何加入末端路径检查。
- **[P9]** [placement_exit.py](../gr00t/rl/pick/placement_exit.py)：`check_withdrawal_paths`、`plan_withdrawal`、`install_reset_clearance`、`base_retreat_clear`。后退检查覆盖机身与臂／爪，不应写成完整腿部扫掠检查。

## 容易误判的接入边界

1. **阶段名字含“规划”不等于避障。**`_stage_path`、`validate_pose_path` 主要处理路径 IK／关节限位；只有进一步调用碰撞几何查询，才能据其检查范围标 D。
2. **开门专用检查确实存在。**首次拉门插缝的整臂墙／洞口检查、推门靠板的整臂平面检查，均属于 D；它们没有统一成全场景共享 EE 规划器。这补充了此前概括性说明遗漏的两个已接入点。
3. **B 不豁免无关障碍。**压把手不应避开把手，但肘部仍应避开墙；推门不应避开接触面，但仍应避开门框和家具。表中 B 仅表达当前阶段的任务接触性质，并非已经具备其余障碍的全臂规划。
4. **当前起点可有退出前缀。**部分抓取路径允许从既有接触／小间隙状态逐步退出，不能解释成所有采样点从起点起都满足同一正间隙。
5. **检查不等于完备搜索。**D 可是有限候选路径的计算／验证；找不到路径不证明几何上无解。底座与机械臂路径也尚不是联合规划的全身动态避障保证。
6. **固定身体近似和可达性预测须分开。**按要求可以固定另一部分做避障预计算；抓取低位姿的 `validate_pick_pose_path` 还包含可选机身高度／俯仰可达性假设。这些假设本身没有额外完成机身变化的场景碰撞验证，不能据此增加 D 项。

本轮修改限于抬升路线统一搜索、起始接触退出规则，以及将抓稳保持验收合并到抬升阶段；同步清理对应阶段图、导出及工具引用。


## 通用预规划接口重构验证

三类接口统一由 [motion_planning.py](../gr00t/rl/robot_control/motion_planning.py) 导出。机器狗算法仍在 `pose_collision.py`；EE路网算法移入 `ee_planning.py`，关节轨迹算法移入 `joint_planning.py`。原任务调用点已替换，任务层只提供目标、预设、碰撞适配器和持物数据；公共实现不导入抓取或开门任务。该轮共享接口重构未改变开门预抓阶段的路线策略，也未扩展碰撞模型或理想假设；随后授权的 `MOVE_TO_PREGRASP` 接入已更新到上表。

离线回归65项通过，覆盖共享接口、底座路线、EE绕障、关节路线、持物适配和现有抓取／放置调用。另将迁移前实现与新实现对同一输入对比：4组关节规划（含持物、绕障和允许目标调整）及2组EE规划（直达、绕障）的全部输出逐元素完全一致。此前包含起始接触测试的扩大检查中，`test_pick_stage_publication_preserves_continuous_start_rule[pregrasp]` 的旧断言仍失败，涉及未在本次重构中修改的发布验收逻辑，未扩展修复。未启动仿真实验。


`MOVE_TO_PREGRASP` 接入验证：相关105项离线回归通过，包含原终点选择与阶段IK验收、共享EE绕障、无路不下发、重采样后碰撞不下发、起始接触退出、稀疏行几何对应，以及CPU／CUDA房间三角网格查询。固定竖直分离／法向后撤函数及其测试引用已删除。未运行新的仿真实验，未修改其他阶段的策略。

预抓接入后的四卡400 seed闭环结果见[独立实验报告](vlnverse_pregrasp_preferred540_closedloop_zh.md)：推门107/200，拉门158/200，累计265/400；运行止于预抓验收，不代表完整开门成功。

## 六类任务的当前状态转移图

追加日期：2026-11-17。以下按当前工作区的完整任务流程绘制，区别于前文较早的阶段核查快照；不绘制 `FAILURE` 及通往失败的边，也不绘制 debug 提前结束分支。阶段内的持续执行、等待和判稳不重复画自环。中文为动作说明，英文保留代码中的状态名。

### 统一配色与读图方式

| 状态框颜色 | 行为类别 | 含义 |
|---|---|---|
| 🔵 蓝色 | 机器狗行为 | 阶段主动安排底盘行走、转向或必要的后退；机械臂保持已有姿态／关节 |
| 🟠 橙色 | 机械臂行为 | 阶段主动安排 EE／关节运动或夹爪开合；不安排底盘行走 |
| 🟣 紫色 | 混合行为 | 阶段同时安排底盘运动与机械臂对准／复位 |
| ⚪ 灰色 | 无行为 | 无新的任务动作，仅保持终态 |

颜色表示**阶段安排的任务动作**，不表示物理上另一部分绝对不动：无底盘运动意图的阶段统一发布零速度静止指令；低层平衡调节及接触载荷引起的身体变化不单独改色。`RECOVER_DROPPED_OBJECT` 包含闭爪后固定关节等待，因此归机械臂类，**没有撤离轨迹**；`CLEAR_FOR_RESET` 只有需要腾出空间时才后退，否则原地判稳。

实线表示正常推进或条件分流，虚线表示恢复／重试。各图主流程自上而下排列，连线采用 ELK 正交布局与 `rounded` 圆角折线，恢复／重试通过虚线区分。六张图直接以内嵌 Mermaid 定义维护，不依赖独立图片附件。字体设置为宋体，兼容思源宋体；实际字体由 Markdown 阅读器及本机已安装字体决定。

### 1. 推门

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "SimSun, Songti SC, Noto Serif CJK SC, serif", "fontSize": "16px"}, "layout": "elk", "flowchart": {"curve": "rounded", "nodeSpacing": 40, "rankSpacing": 35, "htmlLabels": true}}}%%
flowchart TB
    APPROACH_HANDLE["靠近把手、狗臂协同到位<br/>APPROACH_HANDLE"]:::mixed
    MOVE_TO_PREGRASP["移到预抓位<br/>MOVE_TO_PREGRASP"]:::arm
    OPEN_GRIPPER["张开夹爪<br/>OPEN_GRIPPER"]:::arm
    GRASP_HANDLE["前伸并握住把手<br/>GRASP_HANDLE"]:::arm
    PRESS_HANDLE["压下把手、解锁<br/>PRESS_HANDLE"]:::arm
    OPEN_DOOR_WITH_HANDLE["持把手推开门<br/>OPEN_DOOR_WITH_HANDLE"]:::arm
    RESET_HANDLE["复位把手<br/>RESET_HANDLE"]:::arm
    RELEASE_HANDLE["松开把手<br/>RELEASE_HANDLE"]:::arm
    WITHDRAW_FROM_HANDLE["撤离把手<br/>WITHDRAW_FROM_HANDLE"]:::arm
    STOW_ARM_AND_CLOSE_GRIPPER["收臂并闭爪<br/>STOW_ARM_AND_CLOSE_GRIPPER"]:::arm
    MOVE_TO_PANEL_STATION["移到推门站位<br/>MOVE_TO_PANEL_STATION"]:::base
    MOVE_TO_PANEL_STANDOFF["机械臂移到门板前<br/>MOVE_TO_PANEL_STANDOFF"]:::arm
    STOW_ARM_AFTER_PUSH["推门后收臂<br/>STOW_ARM_AFTER_PUSH"]:::arm
    PUSH_PANEL_OPEN["推开门板<br/>PUSH_PANEL_OPEN"]:::arm
    ADVANCE_TO_NEXT_PUSH_STATION["移到下一推门站位<br/>ADVANCE_TO_NEXT_PUSH_STATION"]:::base
    PASS_THROUGH_DOORWAY["机器狗穿门、机械臂复位<br/>PASS_THROUGH_DOORWAY"]:::mixed
    SUCCESS["成功；保持终态<br/>SUCCESS"]:::none

    APPROACH_HANDLE --> MOVE_TO_PREGRASP
    MOVE_TO_PREGRASP --> OPEN_GRIPPER
    OPEN_GRIPPER --> GRASP_HANDLE
    GRASP_HANDLE --> PRESS_HANDLE
    PRESS_HANDLE --> OPEN_DOOR_WITH_HANDLE
    OPEN_DOOR_WITH_HANDLE --> RESET_HANDLE
    RESET_HANDLE --> RELEASE_HANDLE
    RELEASE_HANDLE --> WITHDRAW_FROM_HANDLE
    WITHDRAW_FROM_HANDLE --> STOW_ARM_AND_CLOSE_GRIPPER
    STOW_ARM_AND_CLOSE_GRIPPER --> MOVE_TO_PANEL_STATION
    MOVE_TO_PANEL_STATION --> MOVE_TO_PANEL_STANDOFF
    MOVE_TO_PANEL_STANDOFF --> PUSH_PANEL_OPEN
    PUSH_PANEL_OPEN -->|"需换站位"| STOW_ARM_AFTER_PUSH
    STOW_ARM_AFTER_PUSH --> ADVANCE_TO_NEXT_PUSH_STATION
    ADVANCE_TO_NEXT_PUSH_STATION -.->|"重新接触"| MOVE_TO_PANEL_STANDOFF
    PUSH_PANEL_OPEN -->|"门洞已可通过"| PASS_THROUGH_DOORWAY
    STOW_ARM_AFTER_PUSH -->|"门洞已可通过"| PASS_THROUGH_DOORWAY
    ADVANCE_TO_NEXT_PUSH_STATION -->|"门洞已可通过"| PASS_THROUGH_DOORWAY
    PASS_THROUGH_DOORWAY --> SUCCESS

    classDef base fill:#DBEAFE,stroke:#2563EB,stroke-width:1.5px,color:#0F172A;
    classDef arm fill:#FFEDD5,stroke:#C2410C,stroke-width:1.5px,color:#0F172A;
    classDef mixed fill:#EDE9FE,stroke:#7C3AED,stroke-width:1.5px,color:#0F172A;
    classDef none fill:#F1F5F9,stroke:#64748B,stroke-width:1.5px,color:#0F172A;
```

持把手开门并释放后，进入门板推开流程。门洞已经满足通过条件时，可以从推门、推门后收臂、下一推门站位三个状态转入穿门；否则收臂、换站位，再次接近门板。门板操作有次数限制，耗尽后的失败边按要求省略。

### 2. 拉门

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "SimSun, Songti SC, Noto Serif CJK SC, serif", "fontSize": "16px"}, "layout": "elk", "flowchart": {"curve": "rounded", "nodeSpacing": 40, "rankSpacing": 35, "htmlLabels": true}}}%%
flowchart TB
    APPROACH_HANDLE["靠近把手、狗臂协同到位<br/>APPROACH_HANDLE"]:::mixed
    MOVE_TO_PREGRASP["移到预抓位<br/>MOVE_TO_PREGRASP"]:::arm
    OPEN_GRIPPER["张开夹爪<br/>OPEN_GRIPPER"]:::arm
    GRASP_HANDLE["前伸并握住把手<br/>GRASP_HANDLE"]:::arm
    PRESS_HANDLE["压下把手、解锁<br/>PRESS_HANDLE"]:::arm
    OPEN_DOOR_WITH_HANDLE["持把手拉开门<br/>OPEN_DOOR_WITH_HANDLE"]:::arm
    RESET_HANDLE["复位把手<br/>RESET_HANDLE"]:::arm
    RELEASE_HANDLE["松开把手<br/>RELEASE_HANDLE"]:::arm
    WITHDRAW_FROM_HANDLE["撤离把手<br/>WITHDRAW_FROM_HANDLE"]:::arm
    STOW_ARM_AND_CLOSE_GRIPPER["收臂并闭爪<br/>STOW_ARM_AND_CLOSE_GRIPPER"]:::arm
    MOVE_TO_GAP_STATION["后退并移到插缝站位<br/>MOVE_TO_GAP_STATION"]:::base
    INSERT_INTO_DOOR_GAP["闭爪伸入门缝<br/>INSERT_INTO_DOOR_GAP"]:::arm
    STOW_ARM_AFTER_PULL["拉／推门后收臂<br/>STOW_ARM_AFTER_PULL"]:::arm
    PRY_DOOR_OPEN["从内侧拉／撬门板<br/>PRY_DOOR_OPEN"]:::arm
    FOLLOW_WALL_TO_PANEL["沿墙移向门板<br/>FOLLOW_WALL_TO_PANEL"]:::base
    MOVE_TO_PANEL_STANDOFF["机械臂移到门板前<br/>MOVE_TO_PANEL_STANDOFF"]:::arm
    PASS_THROUGH_DOORWAY["机器狗穿门、机械臂复位<br/>PASS_THROUGH_DOORWAY"]:::mixed
    PUSH_PANEL_OPEN["推开门板<br/>PUSH_PANEL_OPEN"]:::arm
    SUCCESS["成功；保持终态<br/>SUCCESS"]:::none

    APPROACH_HANDLE --> MOVE_TO_PREGRASP
    MOVE_TO_PREGRASP --> OPEN_GRIPPER
    OPEN_GRIPPER --> GRASP_HANDLE
    GRASP_HANDLE --> PRESS_HANDLE
    PRESS_HANDLE --> OPEN_DOOR_WITH_HANDLE
    OPEN_DOOR_WITH_HANDLE --> RESET_HANDLE
    RESET_HANDLE --> RELEASE_HANDLE
    RELEASE_HANDLE --> WITHDRAW_FROM_HANDLE
    WITHDRAW_FROM_HANDLE --> STOW_ARM_AND_CLOSE_GRIPPER
    STOW_ARM_AND_CLOSE_GRIPPER --> MOVE_TO_GAP_STATION
    MOVE_TO_GAP_STATION --> INSERT_INTO_DOOR_GAP
    INSERT_INTO_DOOR_GAP -->|"门尚未开足"| PRY_DOOR_OPEN
    INSERT_INTO_DOOR_GAP -->|"插缝时门已开足"| STOW_ARM_AFTER_PULL
    INSERT_INTO_DOOR_GAP -.->|"首轮插缝无解；次数未耗尽"| MOVE_TO_GAP_STATION
    PRY_DOOR_OPEN -->|"开足或需换姿态"| STOW_ARM_AFTER_PULL
    STOW_ARM_AFTER_PULL -->|"门未开足"| FOLLOW_WALL_TO_PANEL
    STOW_ARM_AFTER_PULL -->|"门洞已可通过"| PASS_THROUGH_DOORWAY
    FOLLOW_WALL_TO_PANEL -->|"门洞已可通过"| PASS_THROUGH_DOORWAY
    FOLLOW_WALL_TO_PANEL -->|"沿墙到位、判稳"| MOVE_TO_PANEL_STANDOFF
    MOVE_TO_PANEL_STANDOFF --> PUSH_PANEL_OPEN
    PUSH_PANEL_OPEN -.->|"推门结束／需换姿态"| STOW_ARM_AFTER_PULL
    PASS_THROUGH_DOORWAY --> SUCCESS

    classDef base fill:#DBEAFE,stroke:#2563EB,stroke-width:1.5px,color:#0F172A;
    classDef arm fill:#FFEDD5,stroke:#C2410C,stroke-width:1.5px,color:#0F172A;
    classDef mixed fill:#EDE9FE,stroke:#7C3AED,stroke-width:1.5px,color:#0F172A;
    classDef none fill:#F1F5F9,stroke:#64748B,stroke-width:1.5px,color:#0F172A;
```

首次插缝规划无可用路径且仍有重选次数时，返回插缝站位重选；插缝过程中门若已经开足，先收臂。拉门后未开足时，收臂、沿墙移动、再从门板接触前位姿进入推门，之后仍复用拉门后收臂状态。**这条后半程循环不重新进入首次插缝**。拉门后收臂或沿墙过程中，门洞满足通过条件时转入穿门。

### 3. 筐内抓取

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "SimSun, Songti SC, Noto Serif CJK SC, serif", "fontSize": "16px"}, "layout": "elk", "flowchart": {"curve": "rounded", "nodeSpacing": 40, "rankSpacing": 35, "htmlLabels": true}}}%%
flowchart TB
    MOVE_TO_GRASP["移到预抓位<br/>MOVE_TO_GRASP"]:::arm
    AXIAL_INSERT["张爪、沿固定轴伸入<br/>AXIAL_INSERT"]:::arm
    GRASP_OBJECT["闭爪抓取<br/>GRASP_OBJECT"]:::arm
    LIFT_OBJECT["抬升、抓稳验收<br/>LIFT_OBJECT"]:::arm
    SUCCESS["成功；保持终态<br/>SUCCESS"]:::none
    RECOVER_DROPPED_OBJECT["闭爪、固定关节后原地等稳<br/>RECOVER_DROPPED_OBJECT"]:::arm

    MOVE_TO_GRASP --> AXIAL_INSERT
    AXIAL_INSERT --> GRASP_OBJECT
    GRASP_OBJECT --> LIFT_OBJECT
    LIFT_OBJECT --> SUCCESS
    LIFT_OBJECT -.->|"掉落；仅允许重试一次"| RECOVER_DROPPED_OBJECT
    RECOVER_DROPPED_OBJECT -.->|"物体稳定；直接重抓"| MOVE_TO_GRASP

    classDef base fill:#DBEAFE,stroke:#2563EB,stroke-width:1.5px,color:#0F172A;
    classDef arm fill:#FFEDD5,stroke:#C2410C,stroke-width:1.5px,color:#0F172A;
    classDef mixed fill:#EDE9FE,stroke:#7C3AED,stroke-width:1.5px,color:#0F172A;
    classDef none fill:#F1F5F9,stroke:#64748B,stroke-width:1.5px,color:#0F172A;
```

纯筐内抓取初始化后**直接进入 `MOVE_TO_GRASP`**，不经过靠近与筐侧预设阶段。抬升包含抓稳验收，通过后成功；允许的一次掉落恢复在物体稳定后直接返回预抓。

### 4. 外部抓取

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "SimSun, Songti SC, Noto Serif CJK SC, serif", "fontSize": "16px"}, "layout": "elk", "flowchart": {"curve": "rounded", "nodeSpacing": 40, "rankSpacing": 35, "htmlLabels": true}}}%%
flowchart TB
    APPROACH_OBJECT["靠近物体、相机／机械臂对准<br/>APPROACH_OBJECT"]:::mixed
    MOVE_TO_GRASP["移到预抓位<br/>MOVE_TO_GRASP"]:::arm
    AXIAL_INSERT["张爪、沿固定轴伸入<br/>AXIAL_INSERT"]:::arm
    GRASP_OBJECT["闭爪抓取<br/>GRASP_OBJECT"]:::arm
    LIFT_OBJECT["抬升、抓稳验收<br/>LIFT_OBJECT"]:::arm
    SUCCESS["成功；保持终态<br/>SUCCESS"]:::none
    RECOVER_DROPPED_OBJECT["闭爪、固定关节后原地等稳<br/>RECOVER_DROPPED_OBJECT"]:::arm

    APPROACH_OBJECT --> MOVE_TO_GRASP
    MOVE_TO_GRASP --> AXIAL_INSERT
    AXIAL_INSERT --> GRASP_OBJECT
    GRASP_OBJECT --> LIFT_OBJECT
    LIFT_OBJECT --> SUCCESS
    LIFT_OBJECT -.->|"掉落；仅允许重试一次"| RECOVER_DROPPED_OBJECT
    RECOVER_DROPPED_OBJECT -.->|"物体稳定；已到位且底盘稳定"| MOVE_TO_GRASP
    RECOVER_DROPPED_OBJECT -.->|"站位未到或未稳定"| APPROACH_OBJECT

    classDef base fill:#DBEAFE,stroke:#2563EB,stroke-width:1.5px,color:#0F172A;
    classDef arm fill:#FFEDD5,stroke:#C2410C,stroke-width:1.5px,color:#0F172A;
    classDef mixed fill:#EDE9FE,stroke:#7C3AED,stroke-width:1.5px,color:#0F172A;
    classDef none fill:#F1F5F9,stroke:#64748B,stroke-width:1.5px,color:#0F172A;
```

先靠近并对准，再预抓、沿轴伸入、闭爪和抬升。掉落恢复后，若按当前物体位置计算的站位已经到达且底盘稳定，直接预抓；否则重新靠近。掉落恢复最多一次。

### 5. 筐内抓取，放置于外部

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "SimSun, Songti SC, Noto Serif CJK SC, serif", "fontSize": "16px"}, "layout": "elk", "flowchart": {"curve": "rounded", "nodeSpacing": 40, "rankSpacing": 35, "htmlLabels": true}}}%%
flowchart TB
    APPROACH_OBJECT["靠近物体、相机／机械臂对准<br/>APPROACH_OBJECT"]:::mixed
    PREPARE_BASKET["转到筐侧预设姿态<br/>PREPARE_BASKET"]:::arm
    AXIAL_INSERT["张爪、沿固定轴伸入<br/>AXIAL_INSERT"]:::arm
    MOVE_TO_GRASP["移到预抓位<br/>MOVE_TO_GRASP"]:::arm
    GRASP_OBJECT["闭爪抓取<br/>GRASP_OBJECT"]:::arm
    LIFT_OBJECT["抬升、抓稳验收<br/>LIFT_OBJECT"]:::arm
    TRANSFER_PRESET["持物转到搬运预设位<br/>TRANSFER_PRESET"]:::arm
    RELEASE_OBJECT["张爪、等待物体受支撑<br/>RELEASE_OBJECT"]:::arm
    MOVE_TO_PLACE["持物移到释放位<br/>MOVE_TO_PLACE"]:::arm
    RETRACT_AFTER_PLACE["张爪撤离放置物<br/>RETRACT_AFTER_PLACE"]:::arm
    CLOSE_AFTER_PLACE["空夹爪闭合<br/>CLOSE_AFTER_PLACE"]:::arm
    CLEAR_FOR_RESET["必要时底盘后退腾出空间<br/>CLEAR_FOR_RESET"]:::base
    SUCCESS["成功；保持终态<br/>SUCCESS"]:::none
    RETURN_MIDDLE["机械臂回到中间预设位<br/>RETURN_MIDDLE"]:::arm
    RECOVER_DROPPED_OBJECT["闭爪、固定关节后原地等稳<br/>RECOVER_DROPPED_OBJECT"]:::arm

    APPROACH_OBJECT --> PREPARE_BASKET
    PREPARE_BASKET --> MOVE_TO_GRASP
    MOVE_TO_GRASP --> AXIAL_INSERT
    AXIAL_INSERT --> GRASP_OBJECT
    GRASP_OBJECT --> LIFT_OBJECT
    LIFT_OBJECT --> TRANSFER_PRESET
    TRANSFER_PRESET --> MOVE_TO_PLACE
    MOVE_TO_PLACE --> RELEASE_OBJECT
    RELEASE_OBJECT -->|"侧向放置"| RETRACT_AFTER_PLACE
    RETRACT_AFTER_PLACE --> CLOSE_AFTER_PLACE
    CLOSE_AFTER_PLACE --> CLEAR_FOR_RESET
    CLEAR_FOR_RESET --> RETURN_MIDDLE
    RETURN_MIDDLE --> SUCCESS
    RELEASE_OBJECT -->|"从上方放置：跳过撤离"| CLOSE_AFTER_PLACE
    LIFT_OBJECT -.->|"掉落；仅重试一次"| RECOVER_DROPPED_OBJECT
    TRANSFER_PRESET -.->|"掉落；仅重试一次"| RECOVER_DROPPED_OBJECT
    MOVE_TO_PLACE -.->|"掉落；仅重试一次"| RECOVER_DROPPED_OBJECT
    RECOVER_DROPPED_OBJECT -.->|"物体稳定；直接重抓"| MOVE_TO_GRASP

    classDef base fill:#DBEAFE,stroke:#2563EB,stroke-width:1.5px,color:#0F172A;
    classDef arm fill:#FFEDD5,stroke:#C2410C,stroke-width:1.5px,color:#0F172A;
    classDef mixed fill:#EDE9FE,stroke:#7C3AED,stroke-width:1.5px,color:#0F172A;
    classDef none fill:#F1F5F9,stroke:#64748B,stroke-width:1.5px,color:#0F172A;
```

这条放置流程保留 `APPROACH_OBJECT`，随后通过 `PREPARE_BASKET` 转到筐侧预设位。抓稳后持物转移、到达外部释放位并释放：**从上方放置直接闭爪，侧向放置先张爪撤离再闭爪**。然后检查复位空间，必要时底盘后退，最后回到中间预设位。抬升、持物转移或到达释放位途中掉落，均可使用同一份一次重试额度；恢复后直接预抓，不重复靠近或筐侧准备。

### 6. 外部抓取，放置于筐内

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "SimSun, Songti SC, Noto Serif CJK SC, serif", "fontSize": "16px"}, "layout": "elk", "flowchart": {"curve": "rounded", "nodeSpacing": 40, "rankSpacing": 35, "htmlLabels": true}}}%%
flowchart TB
    APPROACH_OBJECT["靠近物体、相机／机械臂对准<br/>APPROACH_OBJECT"]:::mixed
    MOVE_TO_GRASP["移到预抓位<br/>MOVE_TO_GRASP"]:::arm
    GRASP_OBJECT["闭爪抓取<br/>GRASP_OBJECT"]:::arm
    AXIAL_INSERT["张爪、沿固定轴伸入<br/>AXIAL_INSERT"]:::arm
    LIFT_OBJECT["抬升、抓稳验收<br/>LIFT_OBJECT"]:::arm
    TRANSFER_PRESET["持物转到搬运预设位<br/>TRANSFER_PRESET"]:::arm
    RELEASE_OBJECT["张爪、等待物体受支撑<br/>RELEASE_OBJECT"]:::arm
    MOVE_TO_PLACE["持物移到释放位<br/>MOVE_TO_PLACE"]:::arm
    CLOSE_AFTER_PLACE["空夹爪闭合<br/>CLOSE_AFTER_PLACE"]:::arm
    CLEAR_FOR_RESET["必要时底盘后退腾出空间<br/>CLEAR_FOR_RESET"]:::base
    SUCCESS["成功；保持终态<br/>SUCCESS"]:::none
    RETURN_MIDDLE["机械臂回到中间预设位<br/>RETURN_MIDDLE"]:::arm
    RECOVER_DROPPED_OBJECT["闭爪、固定关节后原地等稳<br/>RECOVER_DROPPED_OBJECT"]:::arm

    APPROACH_OBJECT --> MOVE_TO_GRASP
    MOVE_TO_GRASP --> AXIAL_INSERT
    AXIAL_INSERT --> GRASP_OBJECT
    GRASP_OBJECT --> LIFT_OBJECT
    LIFT_OBJECT --> TRANSFER_PRESET
    TRANSFER_PRESET --> MOVE_TO_PLACE
    MOVE_TO_PLACE --> RELEASE_OBJECT
    RELEASE_OBJECT --> CLOSE_AFTER_PLACE
    CLOSE_AFTER_PLACE --> CLEAR_FOR_RESET
    CLEAR_FOR_RESET --> RETURN_MIDDLE
    RETURN_MIDDLE --> SUCCESS
    LIFT_OBJECT -.->|"掉落；仅重试一次"| RECOVER_DROPPED_OBJECT
    TRANSFER_PRESET -.->|"掉落；仅重试一次"| RECOVER_DROPPED_OBJECT
    MOVE_TO_PLACE -.->|"掉落；仅重试一次"| RECOVER_DROPPED_OBJECT
    RECOVER_DROPPED_OBJECT -.->|"物体稳定；站位已到且稳定"| MOVE_TO_GRASP
    RECOVER_DROPPED_OBJECT -.->|"站位未到或未稳定"| APPROACH_OBJECT

    classDef base fill:#DBEAFE,stroke:#2563EB,stroke-width:1.5px,color:#0F172A;
    classDef arm fill:#FFEDD5,stroke:#C2410C,stroke-width:1.5px,color:#0F172A;
    classDef mixed fill:#EDE9FE,stroke:#7C3AED,stroke-width:1.5px,color:#0F172A;
    classDef none fill:#F1F5F9,stroke:#64748B,stroke-width:1.5px,color:#0F172A;
```

外部抓稳后转到筐侧搬运预设位，再到达筐内释放位。**放入筐内后直接进入 `CLOSE_AFTER_PLACE`，不经过 `RETRACT_AFTER_PLACE`**。闭爪后仍检查复位空间，必要时底盘后退，再回中间预设位。掉落重试额度跨抬升、持物转移和到达释放位三个状态共用；恢复后的靠近／直接预抓分流与外部抓取一致。

### 状态图的代码依据

- 开门状态定义：[doorman_auto_open.py](../gr00t/rl/scripts/doorman_auto_open.py) 的 `Stage`、`STAGE_SPECS`；实际推／拉分流与条件转移：[tensor_fsm.py](../gr00t/rl/auto_open/tensor_fsm.py) 的 `advance`、`push_retract_requests`、`begin_follow_wall_to_panel`，以及 [tensor_stage_planning.py](../gr00t/rl/auto_open/tensor_stage_planning.py) 的 `plan_push_retract`。
- 首轮插缝重选：[tensor_planning.py](../gr00t/rl/auto_open/tensor_planning.py) 的 `plan_pull_insert`、`retry_first_pull_station`。
- 抓取与放置状态定义：[stages.py](../gr00t/rl/pick/stages.py) 的 `stage_definitions(basket, place)`；纯筐内抓取入口：[scene.py](../gr00t/rl/pick/scene.py) 的 `MOVE_TO_GRASP` 初始化分支。
- 掉落与释放后分流：[tensor_fsm.py](../gr00t/rl/pick/tensor_fsm.py) 的 `advance`；掉落后站位判定：[tensor_planning.py](../gr00t/rl/pick/tensor_planning.py) 的 `finish_drop_recovery`；搬运预设和放置方向：[transfer.py](../gr00t/rl/pick/transfer.py)。
