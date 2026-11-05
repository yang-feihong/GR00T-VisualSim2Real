# AutoOpen 当前版本说明

本文维护当前推门/拉门的统一入口、控制规则、最近实测结果和已知缺口。历史实验见[验收台账](door_baseline_validation_progress_zh.md)。

当前场景使用门板纹理、按episode随机光照，以及同侧3m内全身无碰撞初始化；本次实测已覆盖该初始化分布，场景规则见[说明](door_scene_randomization_zh.md)。规划目标随机量使用当前代码的非零默认值，详见[分阶段随机化参数](auto_open_target_randomization_zh.md)。

## 当前验收

最新实测为推板转收臂目标衔接修复后的400 seed，推、拉各200，均为1700–1899；GPU 0、1推门，GPU 2、3拉门，每卡100环境。所有随机化保持开启，正式canonical采集阶段无相机。

| 模式 | 严格通过 | 严格拒收 | FSM完成 | canonical耗时 | 上轮严格通过 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 推门 | **156/200，78.0%** | 44 | 175/200 | 1238秒 | 156/200，78.0% |
| 拉门 | **149/200，74.5%** | 51 | 161/200 | 1622秒 | 135/200，67.5% |

成功率按全部200个请求seed计算，未替换或排除失败。具体逐卡结果、失败分布、复现命令及来源见[本轮400 seed验证报告](auto_open_canonical_400_arm_transition_validation_zh.md)。

### 本轮修复与验证

拉门推板转收臂时，从上一帧发布的夹爪目标接续轨迹，并保留首帧的位置和姿态，避免重新用实际姿态起算后再经底盘滤波引入突跳。底盘滤波保持开启，其他收臂入口未改动。550项完整回归通过。

| 指标 | 修复前 | 修复后 |
| --- | ---: | ---: |
| 拉门以机械臂短时往返首要拒收 | 15 | 0 |
| 拉门所有出现短时往返的轨迹 | 18 | 0 |
| 拉门短时往返事件总数 | 19 | 0 |

统计包含所有记录中检出的事件，未放宽验收。详细原始帧位置见验证报告；APPROACH阶段碰把手仍计入统计。

### 本轮主要流程失败

| FSM终止原因 | 推门 | 拉门 |
| --- | ---: | ---: |
| 第3次推板结束仍未达到开门要求 | 0 | 18 |
| 推板路径规划失败 | 12 | 6 |
| 初始开缝验收超时 | 9 | 3 |
| 推板门速超过限制 | 0 | 7 |
| 首次拨开没有进展 | 0 | 4 |
| 手指接触力超过600N | 2 | 0 |
| 首次推板站位验收超时 | 2 | 0 |
| 插入把手验收超时 | 0 | 1 |

[既有六视角失败视频](auto_open_canonical_400_retest_failure_videos_zh.md)对应修复前的上一轮400 seed，本轮仅重新采集canonical和更新报告，未把旧视频标为新结果。

## 统一入口

新采集默认`EE_RECORDING_MODE=physical`（URDF末端坐标，不额外旋转）；`legacy`保留原局部X轴+90度记录。输出元数据显式标记，两种模式不混用；official补图继承源数据模式。夹爪流程指令发布与低层执行各自独立限速1rad/s，开合都覆盖；PhysX夹爪关节速度上限同为1rad/s。本次canonical已使用当前代码与该记录模式，详见[记录模式与双层限速](ee_recording_modes_zh.md)。

分支`auto-open`，唯一入口`gr00t/rl/scripts/run_auto_open.sh`；`DOOR_MOTION=push|pull`选择任务方向，与采集模式独立。

| AUTO_OPEN_MODE | 行为 |
| --- | --- |
| official，默认 | 无相机完整采集、严格筛选，通过轨迹补双鱼眼，再严格复验并正式发布 |
| canonical | 无相机完整采集及严格验收，不进入图像链路 |
| debug | 六相机完整采集及严格验收，默认输出六视角拼接视频，不正式发布 |

```bash
RELEASE_HANDLE_HEIGHT_OFFSET_M=0.01 AUTO_OPEN_MODE=canonical DOOR_MOTION=push GPU_IDS=0,1 \
SEED_START=1700 SEED_END=1899 bash gr00t/rl/scripts/run_auto_open.sh &
RELEASE_HANDLE_HEIGHT_OFFSET_M=0.01 AUTO_OPEN_MODE=canonical DOOR_MOTION=pull GPU_IDS=2,3 \
SEED_START=1700 SEED_END=1899 bash gr00t/rl/scripts/run_auto_open.sh &
wait
```

以上使用本轮1cm固定高度补偿，省略该环境变量也使用相同默认值。四seed debug改`AUTO_OPEN_MODE=debug SEED_END=1703`。每卡一个Isaac Sim进程、进程内多个独立环境；推门预算4000步，拉门16000步，另有各阶段预算。控制50Hz、物理200Hz。

结果位于`datasets/auto_open/{debug,canonical,releases,work}`。正式批次名包含seed区间、实际发布数、相机类型和时间，不维护latest指针。official补图逐帧恢复已记录的机器人/关节/门状态，不重新运行策略或FSM。

## 标准编排

详见[标准接口](auto_open_standard_interfaces_zh.md)。目标来源为直接目标或GPU候选/路径规划；机身执行目标位姿或预计算位姿轨迹，统一进入`base_target`；机械臂使用`arm_pose_target`、`arm_trajectory`、`arm_joint_target`，夹爪使用`gripper_target`。

`stage_interfaces.py`声明阶段模式，`execution.py`是命令写入层，`TensorCommandBuffers.flush`是环境写入出口。通用机身/机械臂稳定窗口共用，阶段组合任务条件，不另建逐环境控制协议。

推、拉门共享把手段：

```text
APPROACH_HANDLE → MOVE_TO_PREGRASP → OPEN_GRIPPER → INSERT_AROUND_HANDLE
→ GRASP_HANDLE → PRESS_HANDLE → OPEN_DOOR_WITH_HANDLE → RESET_HANDLE
→ RELEASE_HANDLE → WITHDRAW_FROM_HANDLE → STOW_ARM_AND_CLOSE_GRIPPER
```

推门后半段：

```text
MOVE_TO_PANEL_STATION → MOVE_TO_PANEL_STANDOFF → PUSH_PANEL_OPEN
角度/投影不足且超出舒适区：STOW_ARM_AFTER_PUSH → ADVANCE_TO_NEXT_PUSH_STATION → MOVE_TO_PANEL_STANDOFF
投影满足：收臂 → PASS_THROUGH_DOORWAY → SUCCESS
```

拉门后半段：

```text
MOVE_TO_GAP_STATION → INSERT_INTO_DOOR_GAP → PRY_DOOR_OPEN
→ STOW_ARM_AFTER_PULL → FOLLOW_WALL_TO_PANEL → MOVE_TO_PANEL_STANDOFF → PUSH_PANEL_OPEN
投影不足：STOW_ARM_AFTER_PULL → FOLLOW_WALL_TO_PANEL → MOVE_TO_PANEL_STANDOFF
投影满足：收臂 → PASS_THROUGH_DOORWAY → SUCCESS
```

首次拨门至少30度；后续复用推板，不重复首次拨门。推门最多推板3次；拉门首次拨开加后续推板总计最多3次，第3次结束仍未满足开门验收即失败。PASS_THROUGH_DOORWAY内部连续对准门框并前进，不另设拉门对准门框阶段。

## 主要控制参数

- APPROACH名义站位：到把手抓取中心的门法向距离0.85m；若初始夹爪与把手高度区间间隔小于2cm，按实际夹爪前伸加2cm只增不减。
- 底盘位置内/外阈值2/10cm，yaw内/外阈值0.05/0.15rad，稳定窗口25帧；各阶段保留任务附加条件。
- 底盘速度命令上限0.4m/s、0.6rad/s；非零平移至少0.15m/s，非零转动至少0.2rad/s。预计算轨迹上限0.25m/s、0.40rad/s，逐帧取点，末尾保持终点；不按跟踪误差暂停，也不在路段交界额外等待验收。
- 首次横移：先后退20cm，再前往站位，属于一条预计算轨迹。当前局部采样x=0.535–0.555m、y=0.630–0.650m、yaw=-132至-126度，随门方向镜像；32候选，最多四轮选站。插入目标需在0.6m内。
- 推门首次站位是一条先侧移对准板面中心、再前进的轨迹，只在末端验收；以首次推点搜索范围中心为参考。后续前移沿固定射线，以旧推点进入参考中心40cm水平半径为停止条件；无交集取射线最近点。前移目标的trunk原点不越过门框，停稳后重新选推点，不把40cm当作所有新推点的硬范围。
- FOLLOW_WALL_TO_PANEL：靠墙前肩先沿墙走，随后保持到门轴半径；左/右门轴半径0.40/0.60m。yaw按arcsin规则、机身宽度加20cm计算。预计算路径不依赖门角，发布点只在其夹角小于实际门角时前进，索引不后退；到位验收仍要求门板停止旋转。
- 进入THROUGH：门板含厚度的门框平面投影，与假想沿选定通行线且垂直门框的狗身碰撞包络间隔至少10cm。通行线以门框中线为基准，`passage_tangent_m`默认采样±5cm并整体横移（推门从首次推板站位开始沿用同一横向偏移，拉门只在穿门使用），并按机身包络与门框剩余空间限制偏移幅度。狗身含机身/背筐/腿，不含机械臂；在线与数采共用GPU几何，不再固定89度。
- 拉门THROUGH：以实际站位及靠墙前肩计算一条连续预计算轨迹。对准过程先保持入口yaw沿墙侧移，肩A的参考位置进入真实门框开口后才开始转至垂直门框；起点已在开口内则直接转向。逐帧反算trunk位置，使同一前肩到墙的法向距离不变，并保持统一收臂完成时的实际关节姿态。随后沿选定通行线前进（以门框中心线为基准，默认横向随机化±5cm使整条线平移），从直行段第一个参考点开始通过已有JOINT接口限速转向middle；内部路点不新增验收、暂停或实际跟踪门槛。没有额外折臂目标、折臂到位阈值或机尾清空后才展开的门槛。
- THROUGH终态：机尾越框1m，恢复middle并满足机械臂、夹爪、机身和门的稳定条件及原50帧数据保持要求。
- RELEASE_HANDLE以闭爪前记录的实际世界系EE高度H为基准，从机器人来向看左门轴目标为H+d、右门轴为H−d；固定补偿d默认1cm，参数为`--release_handle_height_offset_m`，统一入口通过`RELEASE_HANDLE_HEIGHT_OFFSET_M`配置，设为0恢复原高度。进入松爪规划时GPU批量计算，验收也使用该目标，允许误差6mm；该补偿不是随机量。WITHDRAW_FROM_HANDLE沿原门板法向退10cm，并应用已有回撤距离随机量。

## 机械臂规划

低层wholebody接收height-invariant EE指令，不是所有阶段都直接下发关节角；预设关节模式使用独立标准JOINT接口。轨迹入口批量逆映射，执行发布缓存参考，低层跟踪。

MOVE_TO_PREGRASP使用预计算避把手路径并批量验证pitch与路径。MOVE_TO_PANEL_STANDOFF推拉共用连续区域生成：门板接触线与0.60m平面工作空间相交，保留板边、距门轴至少20cm、把手避让及关节/精度/整臂净空检查。每yaw将可用径向区间等分为9段并取中点，不设额外水平基准候选；7个yaw覆盖±30度。拉门9个高度0.80–1.20m，共567候选；推门11个高度0.80–1.30m，共693候选；开启高度随机化时整组高度相应平移。

拉门保留至少5度可用推弧要求。推门优先可用推弧，不以至少5度拒绝全部短弧；验证连续到位路径和站高裕量，必要时使用先旋转第一关节再展开的过渡备选。首次拉门半径外对准使用单点控制，固定方向前伸使用连续轨迹。

PUSH_PANEL_OPEN超前量定义在指定夹爪尖端，动态上限4度，门速反馈减小超前；EE每周期最多变化3mm。不再把当前门角加超前量截到规划弧段终点。首次拨门时夹爪世界系方向固定，不随门板旋转。

## GPU与数据边界

门板外观独立于控制：num_subpanels仍均匀抽取0–4，0保留整块实心外观；1–4时逐矩形空区独立以50%概率显示不透明填板，其余隐藏。所有空区均透明的理论概率18.75%，不再是80%。填板继承门板材质，无碰撞、质量或刚体API；原整块门板碰撞体及框架尺寸不变，因此不代表物理上开洞。可见性仅在初始化时使用独立visual_rng采样，逐区结果保存在门的visual.subpanels元数据，并由原USD快照回放链路保留。35项独立USD/随机流测试通过；运行中的旧场景不热更新，本轮已启动的debug图像仍使用旧外观。

策略、物理、候选、逆映射、轨迹及FSM核心数学使用GPU批量计算，不新增逐环境CPU数值求解。USD装配、静态元数据、接触审计、数据打包、Parquet/JSON落盘和视频编码包含必要CPU工作，因此不称整个数采耗时为纯GPU。

本轮肩部锚点轨迹和分段携臂不增加在线碰撞搜索或逐环境求解，使用原GPU轨迹缓存和逐帧发布接口；同时限制肩部运动及旋转补偿后的trunk参考速度。相同观测的控制数学保持一致，但GPU PhysX跨批量物理轨迹不保证逐bit一致。official恢复已记录状态，不依赖重跑物理一致。

当前开门与预抓取完整回归550项通过，包含CPU/CUDA及推板转收臂目标连续性检查。本页成功率对应此次修复后的重新采集。

## 证据

| 模式 | 当前canonical目录 |
| --- | --- |
| 推门 | `datasets/auto_open/canonical/auto_open_v1_seeds1700-1899_canonical_no_camera_20261105T081354` |
| 拉门 | `datasets/auto_open/canonical/auto_open_v1_seeds1700-1899_canonical_no_camera_20261105T081417` |

各目录保留`acceptance_report.json`、`manifest.json`、`workflow_source.json`、逐卡日志和全部200份metadata/shard验收。汇总和专项核对见[本轮验证报告](auto_open_canonical_400_arm_transition_validation_zh.md)。修复前实验记录保留于`artifacts/auto_open_canonical_400_retest_20261104`。

## 抓取与远程采集

外部/背筐抓取复用同一入口、StageSpec编排、控制接口和数据链路，分别选择`AUTO_OPEN_TASK=pick_external|pick_basket`。阶段、场景随机化、成功率/耗时总表和失败分布见[抓取主线说明](pick_gpu_batch_status_zh.md)。最近有效抓取基线为212/400（53.0%）、1085秒，以及313/400（78.25%）、1197秒；共享动力学与资产变更后尚未复测，不冒充本轮新结果。

配套远程采集已切换：wholebody3推门从110000起、wholebody4拉门从210000起；每批两卡各100seed，official模式连续执行新seed。冻结源码提交`b62b0f7`，目录为`.official_service/b62b0f7/source`，附声明且校验哈希的True滤波覆盖，不跟随本地未提交改动。旧服务已停止，旧数据保留。

上述为此前部署状态，不是本轮换版。本次仅运行本地canonical并更新报告，未amend/push、重启远程服务或删除旧采集。独立渲染的实心门回放default用途补写仅在临时区通过40项测试，未迁回运行代码。

首批远程canonical：推门175/200（87.5%，1048秒）、拉门161/200（80.5%，1505秒），均进入双鱼眼回放且无监控告警。此时整批official发布数仍为0，图像补录完成和发布由持续服务继续执行；这些历史首批结果不替代上面的本轮200seed实测。

服务状态位于`.official_service/b62b0f7/{push,pull}_continuous/status.json`，逐批记录canonical请求数、严格通过数、实际发布数和首因分类，二者不混算；监控每60秒刷新。STOP文件阻止继续分配新批次；立即停止当前批次还需对对应`service.pid`中的容器PID发送TERM。具体部署与首批验收进度维护在[台账](door_baseline_validation_progress_zh.md)。
