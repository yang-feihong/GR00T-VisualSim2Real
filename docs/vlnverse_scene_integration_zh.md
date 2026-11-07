# 运行环境与场景接入

本页相关章节：

- [镜像与运行依赖](#runtime-dependencies)

## 当前能力

`/mnt/data2/yangfeihong/vlnverse_scenes` 可以直接接入当前 Isaac Sim 运行时，无需转换资产：

- 场景主文件为米制、Z-up USD，内部 Mesh 和材质使用相对引用；
- 主 USD 已包含静态 triangle-mesh collision；
- 共发现 262 个主场景，其中 176 个同时包含 `occupancy.png`、`occupancy.json` 和 `rooms.json`；
- 默认只从这 176 个场景中采样，以保证机器人初态可以落在已知自由空间；
- 176/176 个场景均通过 B2Z1 半径 0.55 m 净空出生点检查。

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

## 配置入口

任意继承 `config/base.yaml` 和 `env/base_task.yaml` 的 Isaac Sim 任务，只需增加：

```text
static_scene=vlnverse
```

例如：

```bash
python -u gr00t/rl/scripts/debug_b2z1_fixed_command.py \
  +exp=b2z1_flat_lowlevel \
  static_scene=vlnverse \
  seed=1700 \
  num_envs=2 \
  headless=True \
  +num_debug_steps=100 \
  '+velocity_command=[0.0,0.0,0.0]'
```

默认是按 seed 随机分配场景。完整配置位于：

```text
gr00t/rl/config/static_scene/vlnverse.yaml
```

固定单个场景：

```text
static_scene.selection.mode=fixed
static_scene.selection.fixed_scene_id=kujiale_0005
```

限制白名单：

```text
'static_scene.selection.scene_ids=[kujiale_0005,kujiale_0006]'
```

按排序循环分配：

```text
static_scene.selection.mode=cycle
```

## 随机化语义

场景分配在 SimulationApp 创建时完成：

- 同一个 `seed + env_id` 始终选择同一场景；
- random 模式按无放回乱序循环，先覆盖更多不同场景；
- 不同场景需要 `replicate_physics=false`，运行时会自动设置；
- 最大户型约为 22.6 x 20.2 m，运行时会把 env 间距至少提升到 30 m。

机器人初态在每次 reset 时从该 env 对应 occupancy 的安全候选中选择：

- 白色像素表示自由空间；
- 默认保守要求采样点四周 0.55 m 的方形足迹范围均为自由空间；
- 像素坐标根据 `occupancy.json` 的 `scale/lower/upper` 转为场景局部米制坐标；
- x、y 和 yaw 均随机化，z 继续使用机器人任务自身的标准初始高度；
- 候选在启动时一次性计算，reset 热路径只做 GPU 张量索引。

运行时通过 `simulator.static_scene_metadata` 暴露每个 env 的 scene ID、USD 路径、seed 和出生净空参数，通过 `simulator.static_scene_last_spawn_poses` 暴露最近一次 `(x,y,yaw)` 初态，用于数据来源追溯。

## 抓取任务集成

外部与背筐抓取已在此静态场景上创建独立动态物体并运行完整FSM，不把房间内静态装饰物直接切成动态物体。目标、干扰物、支撑面及机器人初态按episode记录，采样与物理验收见[初始化要求](vlnverse_pick_workflow_zh.md#initialization)。

一个进程创建一批静态场景，整套户型切换时重建环境；物理采集和补图分别选择并行规模。能力与完整结果见[抓取概览](pick_gpu_batch_status_zh.md)，运行及数据交付见[采集工作流](vlnverse_pick_workflow_zh.md)。


<a id="runtime-dependencies"></a>

## 镜像与运行依赖

Isaac Sim 5.1运行环境需要完整的app、Kit SDK、资产/机器人设置与PhysX扩展缓存，以及系统库 `libxt6`、`libglu1-mesa`。依赖版本以[镜像构建配置](../../Dockerfile)和[锁定依赖](../../docker/requirements.lock)为准。

容器运行需要可写的Kit缓存目录及可用的NVIDIA设备。GPU采集前检查容器内 `nvidia-smi` 与PyTorch CUDA可用性，并通过实际环境创建和控制步确认运行。包导入或CPU初始化不能代替GPU物理采集验证。

完整任务使用 `gr00t/rl/scripts/run_auto_open.sh`；源场景只读挂载，派生缓存和采集数据写入数据盘。无相机canonical和带相机补图分别评估依赖、显存及耗时。
