# 运行环境与场景接入

> 当前资产规则：所有分析、测量和部署只使用正式目录解析的修复后资产。已修错误不作为并列版本参与比较或否决；历史段落只供追溯。详见[当前资产使用规则](vlnverse_current_asset_policy_zh.md)。

本页相关章节：

- [镜像与运行依赖](#runtime-dependencies)

## 当前能力

`/mnt/data2/yangfeihong/vlnverse_scenes` 可以直接接入当前 Isaac Sim 运行时，无需转换资产：

- 场景主文件为米制、Z-up USD，内部 Mesh 和材质使用相对引用；
- 主 USD 已包含静态 triangle-mesh collision；
- 共发现 262 个主场景，其中 176 个同时包含 `occupancy.png`、`occupancy.json` 和 `rooms.json`；
- 当前默认发现全部262个场景；共享场景层从实际碰撞几何生成占据图和地面支撑掩码，不再要求导航侧文件；
- 历史176/176个场景通过的0.55m净空检查不代表扩池后262个均已验收，新场景仍须独立通过全身碰撞和物理准入。

VLNVerse 作为静态背景场景加载。机器人、相机、目标及干扰物由任务框架创建，不把整套房间注册成一个刚体，也不与 AutoOpen 逻辑耦合。

每个源 USD 自带一个 `physicsScene` prim。加载器会停用这些内嵌 PhysicsScene，只保留碰撞 API，由框架创建的唯一 PhysicsScene 统一步进；否则多 env 时会触发 Isaac Sim 不支持的 per-scene stepping。

## 容器挂载

仓库外层的 `run.sh` 默认将：

```text
/mnt/data2/yangfeihong/vlnverse_scenes
```

只读挂载到：

```text
/datasets/vlnverse_scenes
```

可通过 `VLNVERSE_SCENES_DIR` 和 `VLNVERSE_MOUNT_POINT` 覆盖两端路径。挂载源被写入容器 label；路径变化或旧容器缺少该挂载时，`run.sh` 会要求重建对应容器配置，不复制 292 GB 资产。

## 运行入口

抓取和开门统一从 `gr00t/rl/scripts/run_auto_open.sh` 启动，由任务参数选择流程，场景装配统一交给 `SceneAssembly.initialize`。抓取的运行参数见[采集工作流](vlnverse_pick_workflow_zh.md)，开门参数见[开门实验](vlnverse_push_pull_400_experiment_zh.md)。

旧通用训练模拟器的 VLNVerse 配置分支及其专属场景选择、出生点采样已删除；它不属于当前抓取或开门的运行链路。`vlnverse_scene.py` 只保留仍被抓取使用的资产发现和占据图净空工具，不再加载仿真场景。

VLNVerse 每相邻20个episode seed共享场景选择，目标物体或门仍按独立episode seed选择。开门入口默认每卡并行50个环境（`MAX_ENVS_PER_RANK=50`），与20seed共享场景是两个独立参数；一批50seed同时运行，可包含多个场景组，不按20seed拆成串行实验。场景亲和分配及场景几何复用由共享层维护。Doorman不套用VLNVerse的场景分组策略。

开门启动保留原200步站稳检查。未通过的seed不进入靠近目标或狗臂规划，按`INITIALIZATION:initial_robot_not_settled_before_planning`记录零帧失败并计入分母，其余seed继续；不因个别初始化拒绝中止整批，不为此重采初态或放宽验收。

## 抓取任务集成

外部与背筐抓取已在此静态场景上创建独立动态物体并运行完整FSM，不把房间内静态装饰物直接切成动态物体。目标、干扰物、支撑面及机器人初态按episode记录，采样与物理验收见[初始化要求](vlnverse_pick_workflow_zh.md#initialization)。

一个进程创建一批静态场景，整套户型切换时重建环境；物理采集和补图分别选择并行规模。能力与完整结果见[抓取概览](pick_gpu_batch_status_zh.md)，运行及数据交付见[采集工作流](vlnverse_pick_workflow_zh.md)。


<a id="runtime-dependencies"></a>

## 镜像与运行依赖

Isaac Sim 5.1运行环境需要完整的app、Kit SDK、资产/机器人设置与PhysX扩展缓存，以及系统库 `libxt6`、`libglu1-mesa`。依赖版本以[镜像构建配置](../../Dockerfile)和[锁定依赖](../../docker/requirements.lock)为准。

容器运行需要可写的Kit缓存目录及可用的NVIDIA设备。GPU采集前检查容器内 `nvidia-smi` 与PyTorch CUDA可用性，并通过实际环境创建和控制步确认运行。包导入或CPU初始化不能代替GPU物理采集验证。

完整任务使用 `gr00t/rl/scripts/run_auto_open.sh`；源场景只读挂载，派生缓存和采集数据写入数据盘。无相机canonical和带相机补图分别评估依赖、显存及耗时。
