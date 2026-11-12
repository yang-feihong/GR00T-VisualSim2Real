# 场景、公共机器人接口、采集与任务的组合边界（2026-11-12）

场景来源与任务类型独立。VLNVerse、Doorman是场景来源；抓取、取放、开门是任务。使用Doorman场景做抓取在结构上允许，不因任务名称改变场景的灯光、地面或资产修正规则。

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
|20-seed场景分组元数据、场景路径语义|[scene_selection.py](simulator/isaacsim/scene_selection.py)、[scene_semantics.py](simulator/isaacsim/scene_semantics.py)|
|选择任务候选、生成目标物体、抓取接触与验收|`pick/`|
|选门、替换原门、绑定关节／把手、推拉语义和验收|`vlnverse_doors/`、`auto_open/`|
|机器人出生点到门的位置连线检查|开门任务初始化；不扩大为身体走廊或路线搜索|

公共场景模块不得导入`pick`、`auto_open`或`vlnverse_doors`。各任务适配器向下调用公共场景层，不能为了复用场景功能反向导入另一任务的模块。场景三角网格上的不同用途查询和任务验收仍归各任务，不因文件名含`scene`就全部搬入公共层。

装配顺序固定为：

1. `SceneAssembly(scene_roots, provider=...)`声明场景来源及每环境的USD资产。
2. `spawn(sim_utils)`解析引用，调用SDK的MultiUsdFileCfg批量装配，禁用资产内嵌PhysicsScene，保留模拟器唯一物理场景。
3. 任务适配器创建机器人／目标物体／门机构，并完成任务专属的源资产替换或外观绑定。
4. `finalize_rendering(...)`在任务物体出现后绑定照明和阴影；正式运行与状态回放使用相同装配链路。
5. 控制器处理任务动作与验收。场景层不读取状态机，也不改变控制目标。

VLNVerse策略使用源灯光，隐藏默认辅助地面显示并保留其碰撞体，关闭任务相机补光和备用穹顶灯；Doorman资产策略保留其地面显示和源灯光，不套用VLNVerse地面规则。两种来源的照明均按环境隔离。一个批次采用一种场景来源策略，因为辅助地面是全局对象；这不限制同一任务分别在不同来源场景运行。

抓取环境的描述可用`scene_provider`声明来源，历史描述缺省为`vlnverse`；场景USD仍使用既有`scene_usd_path`。当前自动场景采样器仍主要准备VLNVerse，Doorman抓取的完整自动采样、任务运行和成功率尚未验证。现在完成的是组合接口及两种来源与两类任务资产的装配测试，不宣称新增任务已经实测成功。已有`VlnverseScene`USD路径和缓存目录为保留记录兼容而延续，不作为任务适用范围判断。

抓取、原生门环境和通用IsaacSim静态场景入口均调用同一SceneAssembly。通用入口选中原场景后，不再追加默认穹顶灯或注册其随机化事件；调试标记初始化与打光分离。静态房间复用只迁移实现，不强制门环境启用相同优化：任务改写后的房间必须按其实际资产规格判断是否可复用。

已删除旧`pick/scene_replication.py`和`vlnverse_doors/scene_assets.py`，并迁移全部源码调用点；分组元数据、地面路径分类、嵌入物理场景处理和克隆保留不再重复定义或藏在任务／记录器中。本轮迁移共享实现和调用点，保留推拉／抓取控制行为、数值阈值及既有400轮记录，不启动新一轮任务评估。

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

|能力|归属|
|---|---|
|GPU／rank分配、分波次、进程租约与统一步进|既有`batch_workflow.py`、`task_runtime.py`，继续复用|
|命令行、应用生命周期、明确的任务注册与分发|`apps/manipulation_cli.py`、`apps/manipulation.py`、`apps/runtime_cache.py`|
|58维状态／25维动作、50Hz控制／200Hz物理、坐标与相机格式|`data_collection/schema.py`|
|机器人实际指令与目标坐标打包|`data_collection/robot_frames.py`、`robot_targets.py`；GPU和离线NumPy入口均在公共层|
|Parquet、接触／审计写入、视频编码与拼图、校验和|`data_collection/recording.py`|
|原子进度记录|`data_collection/progress.py`|
|状态回写及刷新、相机帧分批|`data_collection/replay.py`|
|门阶段标注、门专属接触验收和数据适配|`auto_open_standard.py`、`auto_open_collector.py`、`auto_open_writer.py`|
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

## 本轮核验边界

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