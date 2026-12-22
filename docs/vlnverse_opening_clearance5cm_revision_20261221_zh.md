# 当前资产追加修订：打开侧 5cm 净空与逐门开角

状态：**已发布并验证**。正式入口为资产库 `runtime_doorways.json`；本轮修订事务已提交，所有1185扇合法门采用本轮逐门限位。

本轮是对当前正式修复资产的追加修订，不改写或重跑上一轮恢复、初始清场或场景编译逻辑。保留0011邻门框修订、全场景1mm碰撞简化、纹理解析、现有语义以及后续修改；只更新本次明确涉及的碰撞表面、派生查询数据和门开角属性。

规则：以当前启用的完整闭门门板测得的范围为基准，打开侧法向从门板表面起总净空5cm，宽度左右各一个完整门厚，反侧和上下各2mm。按场景合并所有合法目标的清场范围；只裁静态碰撞面。所有门的门板、把手及活动机构均保护，其他动态物体同样保护；可见几何、材料、门轴、开向和其他物理属性保持原样。

永久排除0236 D2（`kujiale_0236:f5ffbb108cd7`）和0239 D3（`kujiale_0239:af52b876f002`）。1187为保留库存，1185为合法目标，涉及260个场景。两门不生成本轮清场目标和开角候选，保留背景几何。

逐门开角在联合清场并重新打开的USD上计算。使用已核验后端：FCL表面距离、真实三角面交点、自适应连续路径认证；接近阈值0.05mm、首事件区间目标≤0.025°。正式限位取已认证边界减0.5°后向下取0.1°。扫描至180°未受阻的项目记录为“扫描下界”，采用179.5°作为本次几何工作限位；不声称这是真实机械止挡。初始碰撞、未解决区间不得直接发布。目录 `max_open_angle_deg`、USD铰链 `physics:upperLimit` 与机构 `scene_mechanism_motion.hinge_upper_limit_deg` 必须一致。任务目标角不得超出该门限位。

新增实现：`gr00t/rl/vlnverse_doors/clearance_revision.py` 与 `gr00t/rl/scripts/append_door_clearance_revision.py`；既有开角后端收录于 `revision_backend/`。旧 `initial_clearance.py` 不改。

正式修订目录：`/datasets/vlnverse_scenes/door_assets/compiled_scenes/releases/20261221_opening_clearance5cm_angles_v1/`（宿主机对应 `/mnt/data2/yangfeihong/vlnverse_scenes/...`）。

- `source_manifest.json`、`original_catalog.json`、`recipe/<代码指纹>/`：授权范围、规则、输入目录和本轮源码快照。
- `candidate_inputs/`：清场使用的坐标基元数据快照。发布前复核1187份当前候选记录的既有目录SHA，并核对合法门坐标基与清场回执一致；不从候选记录加载旧几何。发布前和逐场景切换时再次检查原输入未变。
- 逐场景 `original_source.usd`、`baseline_source.usdc`、必要时 `baseline_scene.usdc`：保留原始字节备份并冻结当前组合入口，避免发布后自引用。
- `clearance.usda` 与 `limits.usda`：本次独立碰撞及开角意见；`canonical.usdc`仅组合这些层与冻结基线。
- `clearance_status.json`：输入依赖哈希、每门清场盒、每碰撞体裁切及面积、保护清单、序列化误差和不变性核验。
- `angle_status.json`、`analysis/results/`：逐门连续路径证据和限位属性；不复用旧单门清场结果作为联合场景结果。
- 语义、网格、发布前验证、事务日志和发布回执均已保存。发布按快照指纹逐项检查，正式目录、场景入口和资产规则由同一事务提交。

准备和验证日志会保留失败尝试；不得把未完成阶段标为已发布，不得拿旧回执替代新资产验收。

## 实施补充记录

静态范围包括固定的背景运动学碰撞体；它们不等于自由动态物体。补充层 `background_kinematic_clearance.usda` 追加这部分清场，不覆盖先前净空意见。按当前主流程已有的 `normalize_nested_kinematic_bodies` 在会话层确认有效归属，原资产的刚体属性不改写。原处理回执保留为 `clearance_status_before_kinematic_scope.json`，范围补充核验见 `kinematic_scope_status.json`。

遇到源坐标过大导致的 float32 导出误差时，新增碰撞子节点使用局部居中点与双精度平移，仍执行1µm序列化误差和禁入面复核。0120 D13 的近接触区间沿用已有细化方法，将必要的最小认证区间缩到1e-7°，接近阈值不变，不以放宽阈值掩盖未确定项。

运行时另修正一处固定94°异常判定：从实际USD读取该门上限，再加原有4°超调容差。控制目标仍按既有策略并受实际资产上限约束；不会把支持最大开角直接当作每次任务的目标角。正式库两扇永久禁用门也在共享场景机构激活入口拦截，禁止绕过目录直接激活。

本轮没有重新执行1mm简化。保留其引用与可视网格，本次净空开口属于明确授权的碰撞修订；不能把授权禁入范围内与视觉网格的差异误报成简化误差。

准备期间发现临时分析环境与既有资产发布环境的GEOS版本不同，后续派生数据流程切回既有 `mesh-audit:20261130-packages` 环境（Shapely2.1.2/GEOS3.13.1）。几何准备环境、发布环境及失败尝试记录于 `execution_environment.json` 和对应日志。正式处理继续使用原有语义算法和阈值；各工作进程处理一个场景后退出，避免USD缓存跨场景累积。采样禁用策略与后续人工处理证据单独保留，不因语义重建自动放开。

执行顺序：`freeze → stage → prepare（逐场景范围补充、开角、语义、网格）→ 单测与真实PhysX抽查 → freeze记录最终代码 → validate → publish`。已发布目录禁止再次准备或改写，只能追加下一修订。回滚会先检查所有场景、语义和目录是否有后续改动；发现冲突时不覆盖。正式资产机器规则也随发布事务备份与恢复。

语义重建会使旧源的采样复核失效。本轮适配层同时清除已删除 `sampling_review.json` 的旧哈希引用，原复核与禁用策略保存在 `prior_semantic_policy/`，禁用决定继续按语义身份迁移，不把旧复核冒充为新资产的证据。串行 footprint 查询按障碍并集的组成部分建立 STRtree，只对候选执行同一 GEOS 精确 `intersects`，等价于“与并集相交当且仅当与某个组成部分相交”。无效几何仍调用原谓词；不启用并行 GEOS、不改变判定或余量。边界接触、孔洞、多部件、混合几何、空查询及随机点有等价测试；0010实际障碍的1000点逐项比对也一致，记录于 `predicate_equivalence_benchmark.json`。

进程池曾发生未确认原因的工作进程异常退出，未据此修改几何或放宽验收。后续使用 `prepare_isolated_driver.py` 管理逐场景独立子进程，单场景退出码和日志分别保存，失败不能冒充完成。三个场景0003、0063、0011已完成真实PhysX的裁去/保留碰撞面射线抽查及动态变体限位读回，回执绑定完整组合依赖。日志中仍有个别既有碰撞几何烘焙警告，该抽查不代表全场景全部碰撞形状或机器人任务成功验收。

<!-- published-revision-validation -->
## 发布验收结果

| 项目 | 已核验结果 |
| --- | --- |
| 场景／合法目标 | 260／1185（库存1187，两门永久禁用） |
| 正式工作限位范围 | 80.8°—178.7° |
| 工作限位小于90°／85° | 215／10 |
| 已确认几何首事件小于90°／85° | 211／10 |
| 扫描至180°未受阻 | 0（采用179.5°工作限位） |
| 可用push／pull池 | 560／474 |
| 单元及运行时限位测试 | 43＋16＋53＋15＝127项通过，命令和输出见回执 |
| PhysX抽查 | 0003、0063、0011裁去／保留碰撞面射线及动态变体限位读回通过 |
| 正式语义复制核验 | 260场景，共89093个文件，与已验证输出逐项一致 |
| 事务状态 | committed |

- [正式1185扇门逐门限位CSV](/mnt/data2/yangfeihong/vlnverse_scenes/door_assets/compiled_scenes/releases/20261221_opening_clearance5cm_angles_v1/door_limits_1185.csv)
- [修订汇总](/mnt/data2/yangfeihong/vlnverse_scenes/door_assets/compiled_scenes/releases/20261221_opening_clearance5cm_angles_v1/revision_summary.json) · [全库发布前核验](/mnt/data2/yangfeihong/vlnverse_scenes/door_assets/compiled_scenes/releases/20261221_opening_clearance5cm_angles_v1/prepublication_validation.json) · [发布回执](/mnt/data2/yangfeihong/vlnverse_scenes/door_assets/compiled_scenes/releases/20261221_opening_clearance5cm_angles_v1/publication.json)
- [测试回执](/mnt/data2/yangfeihong/vlnverse_scenes/door_assets/compiled_scenes/releases/20261221_opening_clearance5cm_angles_v1/unit_validation.json) · [PhysX抽查回执](/mnt/data2/yangfeihong/vlnverse_scenes/door_assets/compiled_scenes/releases/20261221_opening_clearance5cm_angles_v1/physx_validation.json) · [修订目录说明](/mnt/data2/yangfeihong/vlnverse_scenes/door_assets/compiled_scenes/releases/20261221_opening_clearance5cm_angles_v1/README.md)

几何首事件与减去余量后的工作限位分别统计，不能混用阈值。开角不代表铰链机械额定止挡，物理抽查不等于全部场景碰撞形状或机器人任务成功验收。失败尝试、独立重试和监督器扩容接管记录均保留；未放宽几何或验收阈值。定时跨线程堆栈转储已改为可选诊断，原生异常的确定根因仍未确认。

本轮保留原清场代码；旧 `initial_clearance` 半门厚字段是前序回执。当前有效规则为每门 `opening_clearance` 与正式组合中的追加层。逐门限位属于正式门属性，不从祖先单独文件的90°恢复。

回滚使用本修订的 `--phase rollback`，先核对全部冲突再恢复；发现后续改动拒绝覆盖。当前资产入口、规则镜像和本报告互相对应。

- [工作限位小于85°的CSV](/mnt/data2/yangfeihong/vlnverse_scenes/door_assets/compiled_scenes/releases/20261221_opening_clearance5cm_angles_v1/door_working_limits_below85.csv)
<!-- /published-revision-validation -->
