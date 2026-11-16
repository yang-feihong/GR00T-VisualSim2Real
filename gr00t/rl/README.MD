# 场景、公共机器人接口、采集与任务的组合边界（2026-11-13）

场景来源与任务类型独立。VLNVerse、Doorman是场景来源；抓取（含取放）和开门是两类任务。使用Doorman场景做抓取在结构上允许，不因任务名称改变场景的灯光、地面或资产修正规则。

```mermaid
flowchart TB
    A[应用层：参数、任务注册、进程生命周期] --> T[任务层：阶段、具体指令、判据]
    A --> C[公共批处理、采集与回放]
    T --> R[公共机器人接口：运动学、规划、动作发布]
    T --> S[公共场景装配：来源与资产策略]
    C --> R
    C --> S
    S --> V[VLNVerse 或 Doorman]
```

|职责|归属与代码|
|---|---|
|场景引用装配、生命周期和来源策略|[scene_assembly.py](simulator/isaacsim/scene_assembly.py)|
|VLNVerse源资产修正及失效引用的精确修复|[scene_assets.py](simulator/isaacsim/scene_assets.py)、[vlnverse_corrections.py](simulator/isaacsim/vlnverse_corrections.py)|
|地面显示、停用任务相机补光|[scene_rendering.py](simulator/isaacsim/scene_rendering.py)|
|原场景灯光和阴影隔离|[scene_lighting.py](simulator/isaacsim/scene_lighting.py)|
|嵌入PhysicsScene处理、克隆时保留资产规格|[scene_physics.py](simulator/isaacsim/scene_physics.py)|
|相同静态房间的SDK解析复用|[scene_replication.py](simulator/isaacsim/scene_replication.py)|
|VLNVerse专用20-seed场景分组；公共场景路径语义|[vlnverse_selection.py](simulator/isaacsim/vlnverse_selection.py)、[scene_semantics.py](simulator/isaacsim/scene_semantics.py)|
|选择任务候选、生成目标物体、抓取接触与验收|`pick/`|
|选门、替换原门、绑定关节／把手、推拉语义和验收|`vlnverse_doors/`、`auto_open/`|
|机器人出生点到门的位置连线检查|开门任务初始化；不扩大为身体走廊或路线搜索|

公共场景模块不得导入`pick`、`auto_open`或`vlnverse_doors`。各任务适配器向下调用公共场景层，不能为了复用场景功能反向导入另一任务的模块。场景三角网格上的不同用途查询和任务验收仍归各任务，不因文件名含`scene`就全部搬入公共层。

抓取与开门固定调用 `SceneAssembly.initialize(...)`，任务不再分别编排场景步骤：

1. 机器人与已有任务机构完成环境克隆后，创建 `SceneAssembly(scene_roots, provider=...)`。
2. 统一入口解析场景引用，每种实际资产只创建一次源引用，其余环境批量复制引用规格；禁用内嵌 PhysicsScene。
3. 按 `replaced_prims` 撤去被任务机构替换的原始资产，再调用可选的 `install_task_assets` 安装抓取物体等任务资产。
4. 统一执行环境碰撞隔离，并按实际资产路径和替换列表自动分组、注册 VLNVerse 静态房间物理复用。不同门的替换结果不能混用；Doorman 不启用此策略。
5. 统一配置该场景来源的地面显示和灯光，并在任务资产出现后解析灯光／阴影归属。物理复用回调由 SceneAssembly 统一释放，初始化异常也立即释放；统一记录阶段顺序、耗时、RSS和房间加载／复用计数。

`_spawn`、`_enable_static_replication`、`_finalize_rendering` 是统一入口的私有步骤，抓取和开门环境不再分别调用。任务只提供输入描述和资产安装回调，控制器仍独立处理动作与验收。

VLNVerse策略使用源灯光，隐藏默认辅助地面显示并保留其碰撞体，关闭任务相机补光和备用穹顶灯；Doorman资产策略保留其地面显示和源灯光，不套用VLNVerse地面规则。两种来源的照明均按环境隔离。一个批次采用一种场景来源策略，因为辅助地面是全局对象；这不限制同一任务分别在不同来源场景运行。

抓取环境的描述可用`scene_provider`声明来源，历史描述缺省为`vlnverse`；场景USD仍使用既有`scene_usd_path`。当前自动场景采样器仍主要准备VLNVerse，Doorman抓取的完整自动采样、任务运行和成功率尚未验证。现在完成的是组合接口及两种来源与两类任务资产的装配测试，不宣称新增任务已经实测成功。已有`VlnverseScene`USD路径和缓存目录为保留记录兼容而延续，不作为任务适用范围判断。

当前仅保留抓取和开门两类操作任务的场景装配入口。通用训练模拟器原先的独立VLNVerse分支已删除，包括Hydra配置、独立场景分配、占据图出生点库和reset钩子；低层任意导入USD的CLI、配置字段和实现也已删除。仅测试代码仍引用的旧pitch探针启动器及专属提前终止分支也已移除。通用训练模拟器本身仍用于低层训练，不承担操作任务的场景装配。

`vlnverse_scene.py`只保留被抓取准备链路实际调用的资产发现和占据图净空函数。资产测量、验收、历史轨迹回放及抓取场景探针是工具，不是额外采集任务：需要任务环境的工具仍调用现有任务环境，不得另建房间装配实现。

VLNVerse原始场景及门派生资产统一放在外部场景资产盘：宿主机`/mnt/data2/yangfeihong/vlnverse_scenes`，容器只读挂载为`/datasets/vlnverse_scenes`。正式门资产根目录为其`door_assets/`子目录，通过`VLNVERSE_SCENES_ROOT`定位；代码目录只维护配置和引用，`datasets/auto_open`只放可清理的实验输出。恢复过程保留1187扇已选名单和35扇排除名单，不重新选门；已完成1187扇候选、原SDF256配置、393扇历史框体变换、88扇历史地板／天花板修订，以及全量初始禁入和台账几何对照。1187份运行栅格已生成并发布，发布凭据为资产根目录的`grid_build_audit.json`中`runtime_published=true`和`runtime_doorways.json`共同为准；恢复进度见`recovery_state.json`。这些离线核验不作为新一轮物理实验通过证据。

远处异常几何已直接修复在`/mnt/data2/yangfeihong/vlnverse_scenes`的源场景资产：全量262场景检查，0226移除27处、0198移除1处约10km远的异常节点；引用子网格在源USD中永久停用，避免删除局部覆盖后底层引用恢复。抓取与开门读取同一份源修复，不再通过0198运行时覆盖条目处理。相关11扇门派生场景及源哈希已同步核验，环境光未变。地图边界仍由共享`vlnverse_scene.read_occupancy_metadata`和`scene_assets.vlnverse_map_bounds`读取；这是地图定义，不承担隐藏异常物体的修复职责。

当前恢复资产的独立100环境检查已完成：抓取reset完成121.3秒，RSS峰值6.30GiB、显存4.22GiB；开门reset完成141.3秒，RSS峰值7.98GiB、显存6.40GiB。两次均正常退出并清理各自批次缓存，证据见`datasets/auto_open/analysis/initialization_architecture_review_20261112/recovered_assets_comparison.json`。这仍是共同场景0005的对照；多场景400 seed运行另行计数。 四卡多场景尝试在物理启动／reset期间出现主机内存压力，可用内存降至约2.6GiB后主动终止四个实验进程，0个有效任务结果，不计任务失败。静态核对49个房间版本合计约5.47亿个面、保守去重后约1.02亿个面；完整房间版本之间仍重复解析未改动的静态几何，物理复用及在线BVH的共享范围尚需修正。详见`artifacts/static_variant_sharing_audit.json`和approach分析目录中的`infrastructure_abort_20261112T2054.json`。 查询层现按共同源属性和有效变换识别未改动的网格，每场景建立公共BVH、每个门版本保留差异BVH；保留索引顶点，不展开为逐三角形重复坐标。抓取与开门共用`simulator/isaacsim/collision_mesh.py`读取网格。实际中断批次rank0的100 seed、26版本查询构建53秒、RSS峰值2.45GiB、Torch显存分配约1.05GiB；3328次新旧SAT对比无差异。这不代表物理解析开销已经消除。随后两任务各100环境初始化正常退出并清理缓存，当前证据为`shared_indexed_comparison.json`；四卡实测结果与资源见下方最终验收及独立实验报告。托管批次的抓取几何缓存也统一位于本批目录，旧episode的缓存路径不再决定实际写入位置。

后续多场景四卡重试仍在物理初始化阶段触发内存保护，说明仅共享查询BVH不足。物理层现通过`scene_partition.py`读取场景修订层和实际替换路径，以不重叠的静态子树为复用单元：共同子树只解析一次，各版本的禁用、新增和裁切碰撞体保持独立；复合／合并碰撞体不拆开，非局部物理材质或关系修改保留整房版本。100个合成房间的600次SDK射线查询和100个动态物体落体接触均通过，启用了与正式流程相同的环境碰撞隔离。真实rank0的100 seed、5个场景、26个门版本完成初始化和reset，正常退出并清理缓存：物理启动313.6秒、reset完成456.8秒、RSS峰值21.35GiB、显存19.32GiB；这次是单卡诊断，不能直接作为四卡提速比。抓取100环境同期检查正常退出，RSS约6.32GiB、显存约4.22GiB。当前对照见`partitioned_physics_comparison.json`；后续四卡验收已完成，详见下节。

恢复工具沿用`generate_vlnverse_selected_mechanisms.py`的离线资产入口，各恢复阶段均校验固定名单；不可将`mechanisms/`、`configured/`等阶段目录当作运行目录。只有全量依赖、台账尺寸／门轴／开向及禁入核验通过，并生成全部1187份栅格后，才原子发布正式目录。原场景仅使用用户更新后的环境光，不写回源文件；原始文件哈希变化不作为本轮几何变化的证据。

## 四卡Approach验收（2026-11-13）

05:38轮400条真实任务及分片全部正常结束，两批启动器退出0：推门184/200（92%），拉门180/200（90%），合计364/400（91%）。每卡100环境，启动至第40步分别837.2、777.0、862.9、882.1秒，四卡均低于900秒。独立抓取100环境约598秒观察到第51步，正常退出并清理本批缓存。

[实验报告及365页完成帧PDF](../../docs/vlnverse_approach_400_validation_zh.md)保存冻结代码、逐seed失败、计时、资源与图件。成功率来自原始400条终态；后续只修正实际收臂等待的超时记账和每seed终结帧的诊断记录，GPU相关回归130项通过，另用100环境受控验证，不改写原实验成绩。完成范围止于Approach，不代表后续开门和穿门完成。

## 初始化入口离线审查（2026-11-12）

本轮状态：**离线源代码审查、两任务各100环境的独立初始化与reset对比已通过**。审查覆盖685个Python文件、启动与资产构造调用点、保留工具、废弃配置和调用者；没有在审查期间运行测试或仿真。此前测试及100环境启动日志不证明本轮代码的运行行为。

|层次|抓取|开门|共享边界|
|---|---|---|---|
|批次启动|`run_auto_open.sh` → `batch_workflow`|相同|每卡一个持久进程，环境在该进程内并行|
|应用启动|`apps/manipulation.main`|相同|参数、缓存配置、SimulationApp、退出及异常处理|
|任务准备|`pick.scene.prepare_shared_rank`|`vlnverse_doors.runtime.configure_scene`|场景选择调用同一VLNVerse策略；目标随机化保留episode seed|
|任务环境|`PickEnvironment`|`VlnverseDoorEnvironment`|均继承`ManipLocoIsaacLab`，使用同一机器人、地面、克隆和物理初始化底层|
|房间装配|`SceneAssembly.initialize`|相同|引用加载→原资产替换→任务资产回调→碰撞隔离→静态物理复用→地面和源灯光|
|目标资产|物体USD引用|选中门的CAD及机构|任务绑定不同；100环境资产数、复用数、耗时和内存已实测|
|预测查询|抓取几何适配器|VLNVerse门网格／基本形状及房间几何适配器|共享机器人包络、三角形查询、位姿与路线筛选；不跨任务导入|

物理复用按实际房间资产和原资产替换列表分组；房间BVH按实际`collision_scene_usd`（缺省原场景）及被替换门分组。只用逻辑scene ID或原始场景路径会混用不同修正几何，本轮已修正相应内存键。

静态调用点盘点见[入口清单](../../datasets/auto_open/analysis/initialization_architecture_review_20261112/entry_inventory.json)。清单区分操作任务、回放、资产工具、测试和低层训练，不能将所有启动SDK的工具都当作独立任务，也不能以脚本名代替调用链审查。

离线审查完成后，分别以独立进程在GPU0运行抓取和开门初始化：均为100环境、相同的100个有效准备seed、共同场景`kujiale_0005`，目标仍独立采样。显式使用共同场景是初始化资源对照，不替代正式400轮实验的场景分组；完整seed见[比较清单](../../datasets/auto_open/analysis/initialization_architecture_review_20261112/comparison_seeds.json)。两次均只运行到初始化、reset及15秒内存观察，退出码均为0。

|实测项|抓取|开门|
|---|---:|---:|
|初始化及reset完成（启动诊断后）|116.0秒|121.4秒|
|机器人／选中目标数|100／100|100／100|
|物理源／副本数|1／99|9／91|
|进程树RSS峰值|6.22GiB|8.07GiB|
|GPU占用峰值|4.22GiB|6.39GiB|
|15秒RSS增加|20KB|36KB|

两任务的公共场景阶段序列一致。开门保留9种按门授权修正的实际房间USD，抓取使用1种；不能用同一逻辑场景ID覆盖不同几何，也不将两者内存称为完全相等。完整分阶段数据、加载数量和资源曲线索引见[实测对照](../../datasets/auto_open/analysis/initialization_architecture_review_20261112/comparison.json)。

明确修正的性能问题：开门此前为100个episode分别初始化100个SDK关节视图，约635秒仍未完成；现在复用Doorman的左右门批量分组，仅建立2个视图。每个seed仍独立生成选中门，13维默认根状态逐项一致，reset最大位置误差约0.061mm。分组必须使用显式环境ID表达式，宽泛通配符会误选克隆继承的非选中门并导致SDK回调初始化失败；失败尝试保留在诊断目录，不算通过。距离栅格同样按实际文件去重，各独立栅格并行计算EDT，GPU只保存唯一距离场，环境查询通过索引映射，不再按100个seed重复计算和上传。

相关回归检查覆盖场景装配、随机选择、门查询、共享位姿规划、资产快照、批次启动和数据导出。容器重建后缺失的PyAV已补齐，原先由缺依赖导致的2项视频检查已复测通过。正式400轮approach结果仍另行统计，不混入本节初始化通过数。

## 靠近目标与路线的几何碰撞预测

后续VLNVerse开门实验按用户2026-11-13的要求，优先选取推、拉两侧都找到合法Approach终点的540扇门。持久名单位于外部正式资产目录`door_assets/approach_both_sides_preferred_540.json`，保存门ID、两侧可行终点及扫描口径；1187扇正式资产和35扇排除名单继续保留。该优先资格来自标准初始姿态、每侧最多50次的离线终点检查，不代表路线或实际执行成功。

当前Approach规则：保持初始手臂目标，不收臂；最多50次底座目标采样全部使用当前关节包络。目标和完整路线的预检排除所选门的`door_panel`碰撞体，仍检查独立把手、门框及场景障碍。此排除仅作用于Approach预测，不修改真实碰撞体、初始化碰撞检查或其他阶段。此前91%的400-seed结果包含收臂策略，属于历史版本，不能作为当前规则的成功率。

`robot_control/robot_collision_model.py`统一读取机器人全部135个碰撞体并计算FK；`pose_collision.py`提供给定位姿查询、完整SE(2)路线筛选及最多50次目标重采样。`scene_collision.py`适配场景三角网格和门的独立OBB，三角网格SAT在`triangle_collision.py`维护。公共模块不依赖抓取或开门任务，也不写机器人状态、不推进仿真；初始化候选可调用同一位姿查询。原有出生点到门的位置连线检查保留原语义。

三类避障预规划统一从 `robot_control.motion_planning` 导入，算法只维护在共享层，任务侧负责终点、场景／碰撞几何适配和预设候选：

|控制接口|共享方法|输入与返回|保留的预测近似|
|---|---|---|---|
|机器狗 x/y/yaw|`plan_pose_routes`；`search_pose_routes`；`sample_pose_routes`|固定目标的局部路线／路网搜索；或目标重采样与路线搜索，返回路线、有效性及诊断|固定当前关节和机身高度／倾斜，不模拟迈步与颠簸|
|机械臂 EE 位姿|`plan_ee_path`|当前状态、目标位置／姿态、限位和几何适配器；返回路点、姿态、长度、有效性，调用方沿用原时间参数化|固定底座；现有抓取适配器检查夹爪，持物时合并物体，不扩展为整臂|
|机械臂关节|`plan_joint_path`|当前关节、目标关节、候选中转姿态、几何适配器和时间步长；返回关节轨迹、FK末端轨迹、有效性及诊断|固定底座；现有适配器检查连杆、夹爪及可选持物|

以上均为离线几何／可达性预测，不移动仿真机器人，也不替代真实接触检测。原有净距、起始接触退出、采样密度、限速和可选目标调整规则保持原样。抓取的 `transfer.plan_preset_batch` 仅提供任务预设和EE坐标系中的持物点；旧 `pick/pregrasp_path.py` 已删除，EE搜索不再跨任务调用抓取模块。开门 `MOVE_TO_PREGRASP` 已在后续授权中接入 `plan_ee_path`：保留终点选择，双夹爪OBB检查门板／把手／门框／房间，删除固定抬升与后撤路点；沿用原轨迹采样及验收，无路以原失败码40终止，未扩展为整臂检查。


开门靠近沿门横向朝门轴侧采样最多20cm，反侧默认3cm，保留原有法向与yaw扰动及末端位置补偿。目标与路线都通过预测后，直接将检查过的waypoints装入公共轨迹缓冲；有限路线族包括直接行进、平移和转向的不同顺序、两种直角路线及双侧绕行。路线按平移距离加机器人半径乘转角的上界采样，最大包络点运动间隔1cm，并增加半采样间距覆盖间隙；基本几何裕量5mm。50次无解明确终止，不执行未经检查的直达回退。靠近超时至少覆盖已检查轨迹的参考时长加5秒稳定时间，且不低于原1000步预算。抓取首次靠近及重试靠近使用同一个预测器与路线筛选器，抓取机械臂凝视轨迹仍经过既有独立检查。

预测使用当前关节、机身高度及roll/pitch的静态碰撞包络，变更x/y/yaw；不宣称覆盖低层步态的全部瞬态，也不替代真实接触监测。地面适配只豁免处于当前地面高度的水平支撑面，不豁免桌面。有限局部搜索无解不等于证明整个场景不存在路线。

`STOP_AFTER_STAGE=MOVE_TO_PREGRASP`用于在预抓原有验收完成后结束，不进入张爪；400 seed结果见[独立报告](../../docs/vlnverse_pregrasp_preferred540_closedloop_zh.md)。

`STOP_AFTER_STAGE=APPROACH_HANDLE`用于只到靠近验收结束的canonical/debug测试，达到原有到站及稳定条件后直接结束，不运行预抓规划。完成帧的root与全部关节立即冻结，输出`approach_completion_geometry.npz`供俯视碰撞体图使用；成功率表示靠近阶段成功率。运动前规划失败允许记录零帧隔离样本，不伪造动作。

## 公共机器人接口与任务适配器

`robot_control/`是抓取和开门共同调用的底层接口，不得导入任何任务包：

|能力|唯一实现|
|---|---|
|B2Z1运动学、逆解、机械臂限位、碰撞采样|`kinematics.py`、`arm_model.py`、`geometry.py`、`collider_shapes.py`、`asset_envelopes.py`|
|位姿数学、候选求解与路径检查|`motion_math.py`、`planning_geometry.py`、`pose_planning.py`、`path_acceptance.py`|
|轨迹缓冲与动作发布|`base_trajectory.py`、`motion_targets.py`、`execution.py`|
|参数化到站、稳定／接触窗口和诊断累积|`arrival.py`、`acceptance.py`|
|阶段接口词汇、合法图检查、行生命周期和规划事件分发|`stage_interfaces.py`、`stages.py`|
|确定性采样、GPU元数据打包、机器人及随身篮子外观|`tensor_random.py`、`tensor_metadata.py`、`appearance.py`、`basket_appearance.py`|

阶段图与阶段名称、门边路线／目标、抓取目标、具体动作序列和接受条件留在各任务包。公共到站控制器接收`BaseArrivalProfile`；抓取的到站数值现在由`pick/task_config.py`提供，不再引用开门的配置。门铰链速度条件在开门任务中计算，再通过公共稳定窗口的`additional_condition`传入；公共稳定窗口没有门专用判据。原有稳定与接触窗口默认数值保持不变。

已删除原`auto_open`下12个纯公共模块、任务名下的公共CLI／缓存模块，以及`pick/basket_appearance.py`；所有源码调用点迁至实际归属。混合模块仅保留任务实现及其真正使用的公共导入。`envs/door/b2z1_reset_geometry.py`保留闭门障碍／重置检查，通用B2Z1运动学已迁出。当前抓取与开门控制包不互相导入。

## 采集、回放和外层执行

资产导入与快照同样按公共能力维护：`simulator/isaacsim/asset_provenance.py`批量转换USD数值数组，保留原快照JSON和SHA256格式；`scene_physics.clone_preserving_asset_specs`直接保存和恢复类型化USD规格，克隆隔离可屏蔽从env0继承的额外子物体。VLNVerse开门与抓取均在机器人环境克隆之后导入房间，房间不参与克隆或恢复。开门初始化不再把完整网格转为JSON再逐属性恢复，正式采集仍导出实际资产快照用于既有回放校验。每个seed仅生成选中的一扇门，克隆后检查只有该门机构处于活动状态；抓取按各seed的物体描述创建对应物体，公共层不枚举未选中的候选资产。


每批通过唯一临时目录隔离派生缓存，同批按GPU区分目录，抓取和开门使用相同规则。批次正常完成或异常结束后，先停止并等待本批全部进程，再删除本批缓存；不得清理活跃批次，也不改成跨批持久复用。

场景路径修复层、强制场景修正层和房间三角面查询缓存也使用同一批次根目录；直接调用的离线工具使用进程持有的临时目录。运行时不向只读正式资产目录或任务日志目录写入这些缓存。强制场景修正规则沿碰撞派生层的子层引用定位原场景，避免派生文件名绕过提供方规则。

每卡一个持久仿真进程，进程内同时运行分配到该卡的全部环境，这是所有场景和任务共用的执行模型。400个seed分到四卡即每卡100个环境并行；正式运行不按场景类型自动降低并发或拆成小批次。显式的相机回放分批属于回放资源策略，不改变正式运行的并行模型。

VLNVerse的资源策略独立于上述执行模型：`simulator/isaacsim/vlnverse_selection.py`唯一维护相邻20个seed共用场景的规则及场景选择函数，抓取和开门调用同一实现；选中场景后，门或物体继续用各自episode seed独立选择，共享场景不固定任务目标；场景亲和元数据可交给公共rank调度器，让同场景集中到同一卡；场景几何与BVH按实际场景资产复用。抓取和开门向下调用这些场景能力。Doorman不采用20-seed分组，也不套用VLNVerse的场景亲和和缓存策略。公共调度器只消费分配元数据，不自行决定场景采样、缓存或显存准入。


|能力|归属|
|---|---|
|GPU／rank分配、持久进程、进程租约与统一步进|既有`batch_workflow.py`、`task_runtime.py`，继续复用|
|命令行、应用生命周期、明确的任务注册与分发|`apps/manipulation_cli.py`、`apps/manipulation.py`、`apps/runtime_cache.py`|
|58维状态／25维动作、50Hz控制／200Hz物理、坐标与相机格式|`data_collection/schema.py`|
|机器人实际指令与目标坐标打包|`data_collection/robot_frames.py`、`robot_targets.py`；GPU和离线NumPy入口均在公共层|
|Parquet、接触／审计写入、视频编码与拼图、校验和|`data_collection/recording.py`|
|原子进度记录|`data_collection/progress.py`|
|状态回写及刷新、相机帧分批|`data_collection/replay.py`|
|门阶段标注、门专属接触验收和数据适配|`auto_open_standard.py`、`auto_open_collector.py`、`door_acceptance.py`；共享保存接口见 `data_collection/dataset.py` 与 `episode.py`|
|物体／干扰物状态、抓取阶段和物体接触验收|`pick/collection.py`、`pick/dataset.py`、`pick/replay.py`|

公共层不决定哪一轮被接受。记录器不发布动作；回放只写录制状态、刷新缓冲并渲染，不调用策略、不推进物理。机器人状态由公共接口恢复，门关节、目标物体和干扰物由各任务适配器恢复。两种既有根状态格式都保留，避免改写历史数据。序列化版本字符串`b2_z1_sim_door_v1`虽然含旧任务名，本轮仍保持，字段、列类型、压缩方式、视频编码参数和历史数据解释均不变。

`run_auto_open.sh`和`doorman_auto_open.py`保留兼容启动名称；脚本中的`main`只转交公共应用层，脚本内的门阶段与门控制器仍属于门任务。应用层可以显式注册不同任务，公共场景／机器人／数据传输层则不能反向依赖任务。抓取的benchmark也直接调用公共应用入口。

## 迁移后的无效代码清理

2026-11-12补查本轮相关目录：移除23处未使用／被覆盖的导入、6个未使用局部变量、1个私有函数参数、1个未使用循环绑定，以及未接入任何调用链的`DoorIntrinsic`类与`task_spawn_side`函数。PhysX订阅句柄必须保留以维持回调生命周期，已用注释说明；`derive_candidate`和`derive_ceiling_scene`仍被现有资产重建脚本使用，保留其实现。未改变控制指令、验收阈值或历史实验结果。

清理后F401／F811／F841／F821检查为0；控制与采集回归249项通过、35项跳过、5项已确认旧测试失配排除；场景与资产回归160项通过、1项跳过。`test_vlnverse_frame_sweep.py`因Isaac Python缺少Shapely未运行，其对应源文件仅移除未使用的`math`导入。清单与日志见[清理审计](../../datasets/auto_open/analysis/manipulation_dead_code_cleanup_20261112/cleanup_audit.json)。

## 抓取与开门完整链路的补充清理

范围进一步覆盖启动脚本、批处理、初始化、场景／任务适配、资产生成、底层部署接口，以及嵌套的采集／回放实现。按源码、配置和脚本引用继续清理25个无调用函数、2个类、3个常量，删除未接入当前链路的`env_rand/table_grid.py`。包括废弃的步态JIT包装、URDF派生、训练元数据写入、部署观测拼接、旧确定性门配置和遗留VLA辅助函数；保留当前读入checkpoint元数据和执行控制所需的实现。

同时修正旧门资产生成器的真实作用域错误：`main()`中导入的`sample_hinge_resistance`原本被`_build_door()`当成全局变量引用，现在与其他构建依赖一起显式传入，采样规则不变。清除无用变量时保留必要的USD API调用和资源持有句柄。`ResetFromDataset`是另一个任务框架中有文档的扩展混入类，保留，不按“没有直接调用”盲目删除。

扩大范围后的F401／F811／F841／F821为0；主回归446项通过、53项因环境条件跳过、5项此前确认的旧测试失配仍排除。最后移除一个孤立辅助函数后，采集回归另复核10项通过，不叠加到446项计数。两项底层测试补齐了现有观测刷新接口的测试桩，并检查刷新后的观测确实用于推理和调试记录；未为测试通过而修改生产控制逻辑。两个维护中的shell入口通过语法检查，未重跑400-seed仿真，历史记录保持不变。见[完整链路清理审计](../../datasets/auto_open/analysis/manipulation_fullchain_cleanup_20261112/cleanup_audit.json)。

## 2026-11-12迁移核验边界

核验记录位于[架构审计](../../datasets/auto_open/analysis/vlnverse_scene_architecture_20261112/architecture_audit.json)。公共控制／采集回归249项通过、35项因CUDA不可用跳过；最终场景回归125项通过、1项因可选环境依赖跳过。另5项已有测试失配已在迁移前源码副本中复现，记录在`baseline_regressions.log`及`baseline_base_target.log`，没有为消除旧失败而改任务行为：2项引用已更改的抓取阶段图、2项依赖不存在的房间终态接口、1项检查过期的门通过条件源码字符串。

663个原有顶层函数／类中，659个去除导入后AST一致；4处差异分别是公共稳定窗口移出门判据、门任务传入同一布尔条件，以及两种任务回放改用公共状态回写。铰链条件迁移另外按256行×80帧比较，逐帧三个返回张量完全一致。实际SDK装配探针已验证两环境灯光／物理场景隔离与两次物理步进，使用合成房间、没有运行任务控制器；Doorman场景中的完整抓取实验仍未执行。

# Installation

```
conda create -n hv10 python=3.10
pip install isaacgym-1.0rc4-py3-none-any.whl
```



Install Isaac Gym

```
wget http://104.237.154.204/newest/isaacgym-1.0rc4-py3-none-any.whl
pip install isaacgym-1.0rc4-py3-none-any.whl
```

Install the dependencies

```
pip install -r groot/rl/requirements.txt 
```

## Unit-Test-0 : Train basic G1 locomotion

```
HYDRA_FULL_ERROR=1 python groot/rl/train_agent.py \
+simulator=isaacgym \
+exp=locomotion \
+domain_rand=NO_domain_rand \
+rewards=loco/reward_g1_locomotion_2realable \
+robot=g1/g1_29dof_anneal_23dof \
+terrain=terrain_locomotion_plane \
+obs=loco/leggedloco_obs_singlestep_withlinvel \
num_envs=4096 \
project_name=TestIsaacGymInstallation \
experiment_name=G123dof_loco \
headless=True \
rewards.reward_penalty_curriculum=True \
rewards.reward_initial_penalty_scale=0.2 \
rewards.reward_penalty_degree=0.00003 +opt=wandb
```

```
HYDRA_FULL_ERROR=1 python rl/train_agent.py \
+simulator=isaacsim \
+exp=locomotion \
+domain_rand=NO_domain_rand \
+rewards=loco/reward_g1_locomotion_2realable \
rewards.reward_scales.penalty_action_rate=-0.04 \
rewards.reward_scales.penalty_feet_height=-10.0 \
+robot=g1/g1_29dof_anneal_23dof \
+terrain=terrain_locomotion_plane \
+obs=loco/leggedloco_obs_singlestep_wolinvel_a2c \
num_envs=4096 \
project_name=TestIsaacGymInstallation \
experiment_name=G123dof_loco_wolinvel_a2c_isaacsim_-0.04actionrate_-10feetheight \
headless=True \
rewards.reward_penalty_curriculum=True \
rewards.reward_initial_penalty_scale=0.2 \
rewards.reward_penalty_degree=0.00002 +opt=wandb
```

开门和抓取的正常运行始终采集标准实验数据。`--output_dir` 指定数据集根目录，逐帧状态、动作与审计数据保存到 `shards/episode-seedN/`，各 GPU rank 的控制日志保存到 `logs/rankN-control/`。无渲染运行使用 `--collection_camera_mode none --disable_rgb_cameras`，仍保存轨迹、实际及目标 EE 位姿、关节状态和接触数据。
