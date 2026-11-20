# 开门与抓取各阶段避障规划接入核查

初次核查日期：2026-11-13；2026-11-19补充运行时站位与EE路径核查（见文末）。基于当前工作区代码，基线主线提交为 `98e8cd6`；抬升行已按统一候选搜索修改更新，掉落恢复行已按2026-11-16的闭爪原地等待逻辑更新。其余阶段为静态调用链审查结果。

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

覆盖 [Stage 枚举与阶段图](../gr00t/rl/scripts/doorman_auto_open.py) 的全部 21 项（旧阶段 ID 2、3 退休，其他 ID 不重排）。表内按执行流程排列，保留实际阶段编号。推／拉的条件分支共用一张表。

| ID | 阶段 | 机器狗行走 | 机械臂／EE | 运动与避障证据、范围 |
|---:|---|---|---|---|
| 1 | `APPROACH_HANDLE` 靠近把手 | **D 已接入** | **D 已接入** | 按把手高度与推拉方向从完整 x/y/yaw 联合分布采样；机器狗仅检查本体并规划路线，机械臂检查整臂/夹爪几何、必要后撤及局部节奏联合。每个 seed 最多 50 次目标采样，双规划通过后同步执行。[D1] |
| 5 | `GRASP_HANDLE` 连续靠近并抓握把手 | A 无运动（零速度） | **D 夹爪级避障＋B 目标接触** | 从当前 EE／夹爪指令一次规划至实际夹持点，不要求先到预抓位。先尝试直达及少量侧向／斜向捕获曲线，无解再复用共享 `plan_ee_path`（16 个定向路点）；沿路径最后 12cm 才开始开爪，最后约 3cm 闭合。EE 与开度统一限速，完整控制采样逐点检查场景净空、目标把手非预期穿透及共享 IK。成功轨迹直接安装执行，不二次规划；终点仍要求稳定对向双侧接触。未扩展为整臂环境检查。[D2][D3] |
| 6 | `PRESS_HANDLE` 压下把手 | A 无运动 | **B 接触操作** | 保持抓握，沿把手轴旋转；已有路径 IK，不要求夹爪避开所抓把手。[D2][D3] |
| 7 | `OPEN_DOOR_WITH_HANDLE` 持把手开门 | A 无运动 | **B 接触操作** | 保持抓握沿门轴弧线推／拉；任务目标接触为必要条件。[D3] |
| 8 | `RESET_HANDLE` 复位把手 | A 无运动 | **B 接触操作** | 保持抓握并回转把手。[D3] |
| 9 | `RELEASE_HANDLE` 释放把手 | A 无运动 | **D 夹爪级避障＋B 退出接触** | 先选释放EE目标，再调用共享EE路网；保留既有接触退出豁免。开爪调度仍为原有35步；当前路线几何采用实测夹爪形态，不据此声称完成了开合全过程的动态扫掠检查。 |
| 10 | `WITHDRAW_FROM_HANDLE` 撤离把手 | A 无运动 | **D 夹爪级避障** | 先选法向退离终点，再复用共享EE路线搜索、重采样与最终指令检查，不再仅线性插值与IK。 |
| 11 | `STOW_ARM_AND_CLOSE_GRIPPER` 收臂并闭爪 | A 无运动 | **D 夹爪级避障** | `plan_restore` 先采样收臂目标、检查可达性与目标几何，再使用共享EE路线与最终采样检查。不能据此声称是全臂全场景避障。 |
| 20 | `MOVE_TO_GAP_STATION` 移到拉门插缝站位 | **D 已接入** | A 无运动 | 与approach共用联合采样器及0/3/6cm、yaw±2°优选；检查候选站位、完整前插和后续拨门，再规划底座路线。场景检查有效裕量XY5cm、Z2.5cm。 |
| 21 | `INSERT_INTO_DOOR_GAP` 伸入门缝 | A 无运动 | **D 夹爪场景路线＋局部整臂墙检查** | 首次和后续插缝共用 `plan_insertion`：生成水平EE目标、预检终点及拨门延续，再调用共享EE规划器。后续保留原贴板支撑点定义，但不再调用旧专用路径；yaw不锁定机器人朝向。 |
| 22 | `PRY_DOOR_OPEN` 从内侧拉／撬门板 | A 无运动 | **B 接触操作** | `plan_yaw_arc` 维持门板接触点轨迹，允许连续调整yaw，并按旋转后的材料指尖偏移联动EE位置；不能改成任意绕开门板的自由转移路线。 |
| 23 | `STOW_ARM_AFTER_PULL` 拉门后收臂 | A 无运动 | **D 夹爪级避障** | 复用 `plan_restore` 的目标搜索与共享EE路线，不再把插值＋IK当作避障规划。 |
| 24 | `FOLLOW_WALL_TO_PANEL` 沿墙移向门板 | **C 应避未接** | A 无运动 | 有预计算肩部／门角几何曲线，并以当前肩部到门板净距决定是否推进；没有对整条底座轨迹做预先碰撞验证。运行时推进门控不计 D。[D3] |
| 12 | `MOVE_TO_PANEL_STATION` 移到推门站位 | **C 应避未接** | A 无运动 | `panel_station_waypoints` 生成底座路点并检查再接触可达性，未作整条路线场景碰撞检查；手臂保持进入前实测关节。[D3] |
| 13 | `MOVE_TO_PANEL_STANDOFF` 移到门板接触前位姿 | A 无运动 | **D 推拉共用到达规划** | 推拉门均先选可承接后续门板运动的EE目标，再调用共享EE路径。保留全臂对门板平面的3mm净距检查；执行预规划路径，完成路径后才允许到位验收。 |
| 14 | `PUSH_PANEL_OPEN` 推开门板 | A 无运动 | **B 接触操作** | EE 沿门板运动施力，保持必要门板接触；开门弧线可达性预测不等于环境避障。[D2][D3] |
| 15 | `STOW_ARM_AFTER_PUSH` 推门后收臂 | A 无运动 | **D 夹爪级避障** | 推拉门收臂共用目标采样、共享EE路径及最终指令检查。 |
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

1. **阶段名字含“规划”不等于避障。**旧 `_stage_path` 只有插值及IK；本轮无显式采样的调用已转入共享EE路线。仍须逐个核对显式采样入口是否具有任务几何检查，不能仅凭函数名判断。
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
    GRASP_HANDLE["连续靠近、临近开爪并抓握<br/>GRASP_HANDLE"]:::arm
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

    APPROACH_HANDLE --> GRASP_HANDLE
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
    GRASP_HANDLE["连续靠近、临近开爪并抓握<br/>GRASP_HANDLE"]:::arm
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

    APPROACH_HANDLE --> GRASP_HANDLE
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

### 连续抓握规划更新（2026-11-18）

推、拉门共用 `APPROACH_HANDLE → GRASP_HANDLE → PRESS_HANDLE`。旧的移到预抓位、静止张爪阶段已从运行状态机删除；俯仰候选仅表示最终夹持朝向，不再以旧预抓位是否可达作为拒绝条件。选中的完整轨迹直接执行，后续压把手／绕轴开门／回把手的 IK 预检保留。

采样采用分层搜索：先检查真实夹持终点及 IK；对未解决环境逐批尝试直达、沿夹持面捕获、侧向和斜向曲线；每条路线先筛查 7 个原始控制采样点，再完整检查，已成功环境不继续搜索。小曲线无解后才调用现有 EE 路点图规划，定向中间候选限制为 16 个，不复制路点图、碰撞或逆解算法。最终路径不在验收后再平滑或重采样。

夹爪开度以剩余路程调度：最后最多 12cm 开始张开，约 5.5cm 以内张够，最后约 3cm 收紧；短路线按比例缩短。EE 平移每控制步不超过 1.5mm、转动不超过 0.025rad，夹爪速率不超过 0.5rad/s，并受原执行器上限约束。三者统一重定时，避免停在路点等待张爪。轨迹推进同时检查实测 EE 位置／朝向及夹爪跟踪。2026-11-19按用户要求，已删除终点额外EE／夹爪力反馈，执行端不再修改已规划的目标。起点的同一解析碰撞对仍使用共享的最多 1 秒退出规则，分离后不得重接触；终点严格，聚合场景网格不做整片豁免。

两种场景共用状态机、采样、几何检查、IK、开合调度和稳定接触验收。资产适配层负责解析 CAD／解析碰撞体及地面支撑。排查还移除了 VLNVerse 独有的目录开门角度覆盖（曾设为 80°等）；现在两种场景均以同一目标角度、受 USD 门轴上限约束。穿门的支撑检查也通过同一接口执行，Doorman 的无限地面和 VLNVerse 的楼板网格仅是资产表示不同。

## 2026-11-19：运行时站位裕量与EE流程清理

本轮不停止或更改正在运行的离线预计算。后台使用冻结的源码快照；新联合表未计算完成前，不发布部分结果替换运行时表。

### 站位采样核查

| 项目 | approach | 首次拉门门缝站位 |
|---|---|---|
| 联合采样 | `JointStanceDistribution`，保持x/y/yaw相关性 | 同一类，保持x/y/yaw相关性 |
| 到位误差优选 | 当前起点到候选方向0、3、6cm；yaw −2°、0°、+2°共9个探针 | 相同方法；真实调用已传入当前起点，转为门局部坐标 |
| 优选门槛 | 9个探针插值成功率均≥95%；存在优选点时仅在其中采样 | 相同 |
| 优选集为空 | 回退原有合格联合点 | 相同；旧稀疏表缺失邻域数据时可能触发 |
| 场景姿态及路线裕量 | 有效XY5cm、Z2.5cm | 相同共享函数 |

这些裕量是运行时选取区域的优选，不改变离线联合表的可行性定义。本轮另修正门缝投影筛选将2cm物理净距与5cm规划裕量叠加成7cm的问题：二者均为最低净距要求，应取较大值，默认5cm。到位时的物理判稳条件仍保留，不增加新阶段。

**数据状态（已更新）：**新门缝联合表已完成并接入正式入口，旧34组已被替换；条件、原点和裕量调用同步更新，见文末接入记录。

### 本轮清除的路径残留

- 释放、撤离：移除“直接插值后做IK”的路径入口；固定已选EE终点，调用共享EE路网，再采样执行轨迹。原有最短时长只拉伸轨迹时钟，不再强行限定到达路线。
- 后续插缝：原 `PullEntryGPU.plan` 仅保留终点几何生成入口，运行时不再使用其专用绕行路线。保留原贴板支撑点和插入深度定义；新终点bank搜索水平yaw，随后与首次插缝共用 `plan_insertion`、目标IK、后续拨门资格、共享路径和最终检查。失败的后续阶段保留原49/50分类。
- 再次靠板：推拉门都先筛选可承接后续门板运动的目标，再用共享EE路网抵达。删除拉门执行时直接逼近目标，以及推门旧专用四路点／关节路线与递归yaw优先重试入口。保留全臂门板平面检查、关节裕量及实际时间重定时。
- 起点规则：最终float32指令IK认证也使用相同前缀豁免；不能用第二次严格检查重新拒绝已允许退出的起点。最终几何检查使用原始实测起点及整段时钟，不对每条边重新启动豁免。
- 拨门、压把手、带把手转门等接触动作保留物理接触轨迹约束。它们不是可以任意绕开的自由转移；现有拨门yaw与指尖位置联动继续保留。

收臂、靠板与释放／撤离共用的是EE路线规划方法；碰撞检查范围以各适配器提供的几何为准。夹爪路线通过不等于整臂对所有场景物体均已验证；开爪过程中形态变化也不在本轮固定实测夹爪几何的保证范围内。

### 验证

CPU回归覆盖站位采样裕量、完整插入及拨门资格、首次／后续插缝共用入口、多yaw与左右侧终点、共享路线拒绝、起点前缀、推拉靠板、最终指令精度、FSM和GPU在线代码边界。本轮结果：161项通过、11项按CUDA等环境条件跳过；未启动新的400例闭环测试。

2026-11-19超时更新：按用户要求，`STOW_ARM_AND_CLOSE_GRIPPER`、`STOW_ARM_AFTER_PULL`、`STOW_ARM_AFTER_PUSH`统一为500控制步（50Hz下10秒），推拉门共用。该预算包含运动及稳定验收；稳定阈值不变。

## 2026-11-19：联合抓握闭环与禁止回开

执行端以已验收的EE／朝向／开度序列为基准；删除原15N回开卸力、弱接触盲目加力及任意方向的EE力偏移。按随后确认的方案加入下节所述闭合方向反馈。闭爪开始后禁止再次张开；规划结果及安装入口对最终float32指令检查同一单调闭合约束，保持数据验收原规则。接近过程中原先规划的先张开再闭合仍允许；显式释放把手阶段不属于抓握闭合阶段。

终点规划、完整路径终点复核、实测抓握验收共用以下二选一：双侧真实对向夹持；或夹爪完全闭合且把手确实被包在有限爪内。后者不要求任何单侧接触。物理闭合容差0.01rad，规划闭合容差1e−6rad；沿用原有场景、稳定、速度与最大接触力验收，不用回开处理超力。

包容判断使用实际把手CAD三角面与两指内侧接触面：在两指共同横向跨度的中间截取把手完整截面，要求存在截面且整个截面落在有限指长和内侧高度区间中；沿用0.5mm几何穿透容差。不是用把手中心距离或仅闭合指令替代包容。三角边与截面求交，避免薄把手恰好没有顶点落在截面处而被遗漏。该判据为保守的内侧矩形口袋，不声称覆盖任意非凸口袋的全部可包容解。

`OPEN_DOOR_WITH_HANDLE` 的保持判定同步允许已合格抓握后的零接触闭合包容，避免在下一阶段重新强制单侧接触。双侧接触历史仍按实际接触记录，另用抓握通过标志表示两种合法终点，不伪造接触历史。

先前将reopening归为“验收过严”的建议撤回：禁止再次张开的规则保持，控制器旧主动回开才是本次清理对象。旧400例审计不重标成功。抓取物体链路的双侧接触反馈不在本次修改范围。

本轮抓握清理验证：相关回归126项通过、12项因CUDA等环境条件跳过；另补充后续转门无接触包容的专项测试。扩展数据标准测试有3项因容器缺少PyAV／pxr依赖未完成，不计为通过。未运行新物理闭环，未重标旧400例。

## 联合抓握执行反馈：按闭合方向接管（2026-11-19）

实现位置：[grasp_feedback.py](../gr00t/rl/auto_open/grasp_feedback.py)、[joint_grasp_execution.py](../gr00t/rl/auto_open/joint_grasp_execution.py)。联合预规划与两个合法终点判据保留，推拉门共用，不增加抓握阶段。

- 闭合开始前跟踪原计划。闭合开始后，高层夹爪目标只能保持或继续闭合；安全复核失败也只保持上一次已验收的EE、朝向和开度，不回退到较张开的名义开度。
- 轴方向与Pick一致：固定指指向张开活动指，移除前插轴分量。对EE位置只修改该轴投影，其他方向继续采用原规划。
- 固定侧单接触：该轴目标对齐实测EE，取消未完成的横移；活动指继续闭合。若仍有规划转腕，用实际材料接触点补偿转腕产生的该轴位移；不冻结整个接触点或其他平移方向。
- 活动侧单接触：把实测接触点变换到活动指关节局部，联动闭爪和EE补偿，保持其该轴位置。补偿计入规划转腕；需要超过12mm/s横向预算时，协调减慢闭爪和转腕，并在转腕未完成时保留当前规划索引。
- 双侧接触停止继续收紧及该轴挤压，仍须通过实测对向夹持或闭合包容验收。末段仍未接触时允许在安全复核下继续闭合，直至建立夹持或完全闭合；不通过开爪重新尝试。
- 采用Pick的0.18rad/s单接触闭合速率、8N负载减速、横向12mm/s及累计6cm偏移边界。超过原抓握验收上限50N时不再推进，不用回开卸力。常规非接触部分仍按原规划的节奏执行。
- 修正后实际float32候选，从实测位姿到目标密采样，复核环境3mm、原把手穿透／法线条件和IK。场景起点碰撞对、分离记录和一秒实际控制时钟跨修正保留，不给每次修正重新豁免。无碰撞对身份的场景仍严格检查。
- 安全候选通过后才提交反馈状态。只有实测跟踪通过且本次候选安全，联合轨迹才推进；受限的规划转腕也须达到当前名义朝向，不能通过跳过原轨迹帧追赶进度。

验证覆盖：固定侧保持且前伸继续、活动侧材料点联动、转腕补偿及限速、双侧停止收紧、过力不回开、受阻保持上一条安全指令、恢复不回开、碰撞分离后禁重接触及一秒截止。未运行新的物理闭环，旧400例数据不重标。

反馈实现最终回归：142项通过、15项按CUDA等环境条件跳过，包含0.012rad实测开度领先量边界测试。底层执行器已验证单调闭合输入在单侧／双侧交替受力时不产生主动回开。背景预计算未停止，未修改其冻结源码或替换未完成的门缝表。


## 2026-11-19：最终门缝站位表正式接入

`gap_stance_distribution.json` 现为左右分别至少24/25后取交集的最终表，5/8/10/12°起始条件分别277/348/404/448个元组。发布SHA256为 `e55b9b418e5653c68f99a2a6cdd4e11c37baa8327b79187336ca03be7eee7365`，源码指纹 `7436615dc0cf24a29726f63d3f690d603b4ea962f1c9bf75dd3d6f741f6f51c1`。

`plan_initial_pull_station` 传实测带铰链符号归一化的门角、门宽及机身起点；条件向下取档，超出5～30°或0.72～1.25m范围不回退旧表。采样坐标使用关闭门板自由端与关闭平面，墙面偏移为零；真实frame/wall边界仍用于独立在线碰撞筛选。记录每次采样的门角、原点及发布元数据。

复用approach的0/3/6cm前进方向、yaw±2°裕量优选及合格元组回退；完整离散网格保留成功率下界，未知观察不计成功。在线真实几何的前插／拨门完整动作与导航预检继续生效。

相关回归54 passed、1 skipped（CUDA不可用）：`test_gap_stance_sampling.py`、`test_auto_open_first_pull_station.py`、`test_gap_action_qualification.py`、`test_stance_sampling.py`、`test_gap_stance_reachability.py`。包括全部条件支持集和批次独立性、保守分档、域外拒绝、裕量结果与approach一致，以及正式协调器使用新原点而非旧墙／框偏移。本次没有新增物理闭环结果。


## 2026-11-19 闭环修复迭代补充

首轮400例暴露释放预规划大面积阻断，已按实际EE／开爪同步轨迹及选定把手CAD表面检查修正，保持其他场景3mm与初始接触退出规则。定点推拉各10例中，推门6例、拉门3例完整通过；左右门开角查询再修正后，独立拉门10例恢复为5例完整通过。离线门缝表条件是开角幅值，不是乘hinge_axis_sign得到的世界旋转角；空间旋转仍须保留后者。

门缝站位清理旧的无限切向半平面筛选，使用真实有限门框碰撞与共享XY5cm／Z2.5cm裕量，保留门框平面墙限制；到位验收也核对全身碰撞体的墙平面5cm间隙和真实场景，而非只检查trunk。抓握单侧接触的执行滞后不得导致零新增闭合的反馈永久拒绝：保持已发夹爪角，先在0.012m/s闭合轴速度范围内补齐EE补偿，仍以CAD／IK复检约束，不允许回开。

当前完整复验与证据索引：[/mnt/data2/.../doorman_closedloop400_sixfix_20261119T234601/report_zh.md](/mnt/data2/yangfeihong/auto_open_sandboxes/doorman_closedloop400_sixfix_20261119T234601/report_zh.md)。迭代状态尚未完成；pull175撤离失败等不得仅因改过相关几何就标记已解决。详细逐轮证据：[迭代审阅](/mnt/data2/yangfeihong/auto_open_sandboxes/doorman_closedloop400_sixfix_20261119T220944/iteration_review_zh.md)。
