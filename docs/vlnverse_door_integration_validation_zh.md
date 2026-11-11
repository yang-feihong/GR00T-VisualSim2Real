# VLNVerse 开门接入验证

当前正在按“单扇门完整原几何不变”的要求更新适配器，最新覆盖范围见 [原资产适配](vlnverse_single_leaf_asset_adaptation_zh.md)。本文下方 39 处筛选和流程成功率均为历史先导验证，不能代表全量覆盖或新适配器的成功率。

默认场景仍为 Doorman；指定 `DOOR_SCENE=vlnverse` 的先导入口每次接入一扇门，保留原房间与世界朝向。当前先导适配器复制了门框和筛选出的门板主体，但尚未完整保留旧铰链、装饰等所有网格，因此还不满足新的完整几何验收要求。把手继续沿用 Doorman 在门轴对侧自由边的安装规则。

## 原尺寸继承更新

当前采用 `source_frame_and_leaf_v1`：门框与门板分别测量，原门框的止口、台阶与厚度保留；门板主体与旧把手／铰链附件分开，按原几何继承宽、高、厚度。原框作为静态碰撞体，原门板主体按 Mesh 分别建立动态凸包，连接 Doorman 的门轴、随机把手和锁舌。原 Doorman 默认场景保持原生成方式。

默认 6 处门洞已完成实际生成 USD 的逐顶点核验，框、板坐标最大误差均小于 `3e-7m`。详见仓库 Git 忽略目录中的 [实际生成尺寸核验](../datasets/auto_open/vlnverse/door_size_explanation/spawned_dimensions_validation.json)。下文原有全流程成功率属于此前固定门框版本，不能作为本次原框／原板继承版本的成功率。

该核验覆盖的是所选框、板网格，并未证明所有原资产网格均被保留。原框／原板先导版本在 `kujiale_0005:door_001`、推门 seed1700 的流程验证未通过：把手插入阶段触发门板间隙限制，同时存在新锁舌与原门框的穿透。此结果属于适配器尚需修复，不能作为原门不可适配的理由。数据目录为 `datasets/auto_open/canonical/auto_open_v1_seeds1700-1700_canonical_no_camera_20261109T095711`。

## 室外与地面核验

当前开门运行环境在导入 VLNVerse 原场景后，仍由基类创建 `/World/ground/terrain` 全局地面：具有无限平面碰撞体及可见网格地面，渲染网格尺寸为 `2,000,000m × 2,000,000m`。房屋外侧因此有物理支撑，也有可见地面；这层地面由运行环境提供。

已按实际导入配置、原场景灯光链接和默认地面材质完成渲染／射线核验。`kujiale_0005` 室外世界坐标 `(9,7)` 和 `(10,7)` 的向下射线均命中 `/World/ground/terrain/GroundPlane/CollisionPlane`，高度约 `0m`；RGB 图像显示深色网格地面。**这种全局网格补地不符合任务要求：当前任务候选排除入户门，只使用已核验的室内连接门。** 不能因为全局平面有碰撞和渲染就把室外视为合格任务环境。

- [室外地面实际渲染](../datasets/auto_open/vlnverse/exterior_ground_inspection/outside_floor.png)
- [实际场景地面结构与射线结果](../datasets/auto_open/vlnverse/exterior_ground_inspection/runtime_ground_inspection.json)
- [当前候选门两侧原生地面检查](../datasets/auto_open/vlnverse/exterior_ground_inspection/current_catalog_native_floor.json)

当前 6 处先导门中，`0005`、`0006`、`0019`、`0021` 的两侧锚点均有原生碰撞与可见地面，且分别落入两个房间，保留为室内任务候选；`0017:door_004` 和 `0040:door_006` 的外侧锚点及周围四个测试点没有原生地面，由全局地面支撑，**已从任务选择中排除**。显式指定门 ID 或场景 ID 也不会绕过室内门筛选。历史数据回放仍使用原记录，不把回放计作新的合格任务。

全量原门资产清单继续保留入户门及其几何，任务排除不计为资产适配失败。其余尚未核验室内／室外属性的门记为任务待核验，不因缺少房间元数据直接断言为入户门；补齐几何／室内连接证据后才能加入任务候选。

## 门洞与适用范围

完成 176 个具备房间元数据的场景筛选，得到 **34 个场景中的 39 个几何候选**。尺寸、门轴坐标、开向和门板／随机把手扫掠上限见 [门洞清单](vlnverse_doorway_catalog_zh.md)。另外 86 个场景未纳入适配筛选，原 262 场景地图册仍保留。

默认采集使用独立的任务子集，而非将 39 个几何候选全部视为全流程可用：

| 门洞 | 推门 | 拉门 | 静态拉门站位 / 256 | 依据 |
|---|---|---|---:|---|
| `kujiale_0005:door_001` | 启用 | 启用 | 23 | 已执行两侧完整流程；净宽约 74cm |
| `kujiale_0040:door_006` | 启用 | 启用 | 102 | 已执行两侧完整流程；净宽约 92cm |
| `kujiale_0006:door_002`、`0017:door_004`、`0019:door_002`、`0021:door_000` | 启用 | 不默认启用 | 各 0 | 推门有成功轨迹；首次拉门拨板站位被家具／墙体占用 |

对 39 个候选进行了每门 256 个站位的静态工作区筛选，15 个存在同时通过房间及门框几何检查的站位。上述四个不默认启用拉门的位置，其 256 个样本均被真实房间碰撞体拒绝，动态实验也在首次拨门站位失败。这说明当前 Doorman 绕到自由边一侧的策略需要额外工作区，不代表其他拉门策略物理上绝对无解。筛选没有代替 IK、整段绕行和动态验收。

[工作区筛选结果](../datasets/auto_open/vlnverse/legacy_validation_20261108/full_catalog/pull_workspace_screen.json)及[复现脚本](../datasets/auto_open/vlnverse/legacy_validation_20261108/full_catalog/reproduce_pull_workspace_screen.py)保存在仓库 Git 忽略目录。显式指定 `DOORWAY_ID` 可调试未默认启用的任务组合；正式采集建议使用默认任务筛选。

## 完整流程与安全约束

- 门、把手、机器人站位和通过方向均使用门的法向／切向计算，保留源场景朝向，支持世界任意水平偏航及左右门轴。
- 根据推、拉任务选择门的对应侧。出生复用原 Doorman 半圆随机提案及朝向规则，仅增加实际随机姿态的环境碰撞和到门中点的无墙／障碍直线检查；失败则继续原序列重采样，不使用逐门站位库或备用位置。
- 接近把手的原随机目标不改选，不新增锚点绕行；穿门保留原横向随机目标，仅按前方障碍缩短前进终点并联动停车阈值。
- 首次拨门与后续站位沿用现有 IK、门框和肩部／尖端约束，并加入整段机器人刚体与原场景三角网格的三维碰撞检查。原家具不简化成无限高的俯视禁区。
- 松把手时先做竖直脱离，再向后撤，依据另一指爪的实际余量限制竖直幅度，避免原门框净空较小时回碰把手。
- 窄门的穿门线在保留原始随机采样记录的同时，限制实际切向偏移，确保允许开角下具有可通过宽度。
- 穿门终点沿前进方向检查连续的可行空间，遇墙、家具、后续门框则缩短终点；同时缩短尾部到达验收距离。检查包络包含静态机器人、前向 15cm 的步态／制动余量及两侧各 8cm 的步态余量；低矮障碍也参与通过检查。
- 原始采样和实际采用的接近点、穿门深度、切向偏移分别记录在 `provenance.vlnverse_doorway.episode_targets`，位置使用原场景世界 XY，单位 m。
- 地面支撑只对脚部、低地面高度及可行走法向放行；墙框侧碰、家具接触、非脚部及超限穿透仍按异常接触拒收。

## 验证结果

以下同时区分状态机完成和严格数据验收；通过流程但发生异常接触不能计入严格成功。

| 场景 | 任务 | Seed | 状态机完成 | 严格数据验收 |
|---|---|---|---:|---:|
| 原 Doorman 对照 | 推门 | 1700–1707 | 8/8 | 8/8 |
| 原 Doorman 对照 | 拉门 | 1700–1707 | 8/8 | 8/8 |
| `kujiale_0005:door_001` | 推门 | 1700–1707 | 8/8 | 8/8 |
| `kujiale_0005:door_001` | 拉门 | 1700–1707 | 8/8 | 8/8 |
| `kujiale_0040:door_006` | 推门 | 1700–1703 | 4/4 | 4/4 |
| `kujiale_0040:door_006` | 拉门 | 1704–1707 | 4/4 | 4/4 |

这些是接入与回归小样本，不能据此宣称所有门洞已达到原场景的统计成功率。客观差异主要是门洞更窄、侧方缺少拨门站位以及通过后邻近家具／其他门框；默认任务子集用于排除已确认不适合现有策略的组合。

数据均位于 `datasets/auto_open/canonical/`：

| 批次 | 完整目录名 |
|---|---|
| Doorman 推门对照 | `auto_open_v1_seeds1700-1707_canonical_no_camera_20261109T004650` |
| Doorman 拉门对照 | `auto_open_v1_seeds1700-1707_canonical_no_camera_20261109T004652` |
| 0005 推门 | `auto_open_v1_seeds1700-1707_canonical_no_camera_20261109T025334` |
| 0005 拉门（包含通过终点修正） | `auto_open_v1_seeds1700-1707_canonical_no_camera_20261109T032343` |
| 0040 推门（包含通过终点修正） | `auto_open_v1_seeds1700-1703_canonical_no_camera_20261109T032525` |
| 0040 拉门（包含通过终点修正） | `auto_open_v1_seeds1704-1707_canonical_no_camera_20261109T032527` |

例如 0005 拉门 seed1707 的原请求穿门深度为 1.4558m，房间障碍和步态包络约束后的实际目标为 0.5800m，目标场景 XY 为 `(3.70556, 7.54111)`；通过后严格接触验收通过。上述随机化保持默认启用，门洞安装尺寸固定于实测值，把手、门物理参数、外观及任务目标沿用各自的确定性随机流。

正式双相机回放已验证一条 native 推门轨迹：源 canonical `auto_open_v1_seeds1700-1700_canonical_no_camera_20261109T014500`，release `auto_open_v1_seeds1700-1700_episodes1_dual_camera_20261109T014500`，状态、动作、审计、接触表逐帧一致，只增加图像。回放恢复原门洞记录、任务方向及生成门快照。

## 六视角与回归检查

最新六视角实跑 debug：`auto_open_debug_push_v1_seeds1700-1700_selected1_episodes1_six_camera_20261109T032356`，状态机与严格验收均为 **1/1**，覆盖接近、操作把手、推板、通过及末端稳定验收。

视频保存在仓库 Git 忽略目录：

- [推门 seed1700：六视角完整实跑 debug](../datasets/auto_open/vlnverse/legacy_validation_20261108/push_seed1700_final_debug_six_views.mp4)。严格验收 1/1。
- [拉门 seed1707：修正后 canonical 六视角回放](../datasets/auto_open/vlnverse/legacy_validation_20261108/final_pull_replay/vlnverse_pull_final_seed1707_six.mp4)。源轨迹严格验收通过，按原记录恢复门洞、门资产及逐帧物理状态，5fps 展示全流程，没有重新运行控制或物理仿真。
- [拉门视频来源及帧索引](../datasets/auto_open/vlnverse/legacy_validation_20261108/final_pull_replay/replay_manifest.json)。含源审计表哈希、源帧索引及门资产校验结果。

门洞坐标、连通性、源资产一致性、碰撞几何、地面支撑、穿门终点、原 Doorman 站位及终态验收的相关回归检查共 **137 项通过**。

[验收结果索引](../datasets/auto_open/vlnverse/legacy_validation_20261108/validation_results.json)、[源代码快照](../datasets/auto_open/vlnverse/legacy_validation_20261108/validated_source_snapshot.tar.gz)及[文件哈希清单](../datasets/auto_open/vlnverse/legacy_validation_20261108/validated_source_manifest.json)保存在仓库 Git 忽略目录；快照应覆盖清单指定的基准 Git 版本，源场景、机器人资产与策略权重仍需保留。

## 使用方式

在仓库根目录执行：

```bash
DOOR_SCENE=vlnverse DOORWAY_ID=kujiale_0005:door_001 \
AUTO_OPEN_MODE=canonical DOOR_MOTION=pull GPU_IDS=1 \
SEED_START=1700 SEED_END=1707 MAX_STEPS=14000 \
bash gr00t/rl/scripts/run_auto_open.sh
```

`AUTO_OPEN_MODE=debug DEBUG_SEEDS=1700` 录制六视角完整仿真。省略 `DOORWAY_ID` 时按 seed 从相应任务的默认子集选门；省略 `DOOR_SCENE` 则继续使用原 Doorman。默认清单为 `gr00t/rl/config/vlnverse/doorways.json`，`DOORWAY_CATALOG` 可替换清单。

源场景默认在容器 `/datasets/vlnverse_scenes`。运行时核对源 USD 哈希，缺失碰撞缓存则从源场景重建。目录迁移时应在运行环境设置 `VLNVERSE_SCENES_ROOT`，保持各场景及其引用资源完整。

门洞 PDF、CSV、完整 JSON、图像与视频均在仓库 Git 忽略目录，入口见 [门洞清单](vlnverse_doorway_catalog_zh.md)及[可行性说明](vlnverse_operable_door_feasibility_zh.md)。
