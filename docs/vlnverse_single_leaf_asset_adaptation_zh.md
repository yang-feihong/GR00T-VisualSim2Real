# VLNVerse 单扇门原资产适配

> 当前资产规则：所有分析、测量和部署只使用正式目录解析的修复后资产。已修错误不作为并列版本参与比较或否决；历史段落只供追溯。详见[当前资产使用规则](vlnverse_current_asset_policy_zh.md)。

本页保留选门、资产修订及运行接入记录。本轮机器人推门200＋拉门200的结果、代码原因分析和嵌入视频已独立整理至[实验报告](vlnverse_push_pull_400_experiment_zh.md)。

场景与任务的职责、模块和装配顺序见[代码框架说明](../gr00t/rl/README.MD)。

## 2026-11-13 正式资产恢复与存储

正式门资产唯一根目录现为宿主机 `/mnt/data2/yangfeihong/vlnverse_scenes/door_assets/`，容器映射 `/datasets/vlnverse_scenes/door_assets/`；唯一实时目录为其中的 `runtime_doorways.json`。保留原1187扇、260场景名单及35扇排除项，名单指纹仍为 `3c238daa1d0ef8c2dd0dce2eb5305d424023bd9c35fdf47128e39a75aea9cd6d`，没有重新选门。

全量3561份候选、几何和绑定文件哈希匹配，3121份USD及2374份JSON依赖检查无缺失。正式运行引用不依赖实验日志目录。`mechanisms/`、`configured/`、`frame_restored/`、`vertical/`、`cleared/`是最终资产仍引用的组成层，保留其依赖关系；批次缓存另建目录、结束后清理。

[当前正式资产核验](../artifacts/current_formal_asset_receipt_20261113.json) · [全量派生哈希](../artifacts/formal_door_hash_validation_20261113.json) · [依赖闭包](../artifacts/door_bank_dependency_audit.json)。下方2026-11-11的旧路径和链接保留历史追溯，其中被删除的实验输出不作为当前资产入口；恢复状态记录在正式根目录的 `recovery_state.json`。本轮恢复未声称1187扇重新完成机械开门物理复认证。

本页不混入机器人实验成绩；最新Approach实验及完成帧见[独立报告](vlnverse_approach_400_validation_zh.md)。

## 2026-11-12 场景渲染统一

VLNVerse的地面显示与灯光由公共场景层固化，抓取、开门及状态回放共用。默认辅助地面仅隐藏可视网格，两类地面碰撞体均保留；采用原场景灯光，停用任务相机补光和备用穹顶灯，照明及阴影限定本环境，并包含装配后的机器人和任务物体。任务不再分别实现这套规则。此项是400轮实验完成后的渲染修订，不更改既有物理结果；旧实验视频尚未重渲染。

[公共实现](../gr00t/rl/simulator/isaacsim/scene_rendering.py) · [核验记录](../datasets/auto_open/analysis/vlnverse_push200_pull200_20261111/scene_rendering_revision_validation.json)

## 2026-11-11 最终1187扇全量初始禁入清场（已完成）

按用户“全量做一下清空”的要求，最终1187扇、260场景全部执行同一规则：以完整启用门板刚体碰撞几何包围范围为基础，宽度左右各追加半个厚度，法向两面、上下各追加2mm。检查所有场景静态碰撞体和自身门框，包括不可见碰撞网格及凸包代理；本轮不启动全量物理复验，35扇已排除门不重开。

**1187/1187完成派生、重新打开后的全量禁入几何核验及正式运行装配转移核验，零残留错误。** 1185扇调整自身门框，396扇调整场景碰撞体，二者重叠；共1187扇有碰撞修订。0173 D1接触的门框source_0017已按统一规则裁切，并非逐门例外。可见网格、世界变换、全部原关节属性与关系、机构绑定及开向逐门验证不变。序列化检查容差0.1mm，法向／上下名义裕量2mm，考虑容差后不低于1.9mm。与PDF仍保持可见几何一致，USD字节哈希因碰撞修订而更新，未把旧字节哈希当成新版结果。

正式名单已逐门指向新候选，并更新候选与USD哈希。派生的隐藏碰撞网格共7619项已补入运行装配清单，防止运行时只装载可见源网格而漏掉清场后的碰撞体。正式入口强制要求逐门通过本清场规则，不能使用未清场版本。运行及验收相关108项回归通过。旧查询缓存不再复用，正式入口使用新缓存目录并按需生成；旧缓存已清理，原始资产和验收证据保留。

这里完成的是全量几何清场与运行资产更新，未宣称新版1187扇已完成物理复验或机器人全流程测试；此前物理结果及6例初始化属于旧碰撞版本，保留追溯。

[全量清场逐门核验](../datasets/auto_open/vlnverse/final_selected_1187_20261111/initial_clearance_v1/geometric_verification.json) · [发布记录](../datasets/auto_open/vlnverse/final_selected_1187_20261111/initial_clearance_v1/publication_receipt.json) · [108项回归](../datasets/auto_open/vlnverse/final_selected_1187_20261111/initial_clearance_v1/regressions.log) · [0173 D1修订](../datasets/auto_open/vlnverse/final_selected_1187_20261111/initial_clearance_v1/results/kujiale_0173_e7b881b33888.json)

## 2026-11-11 全库禁入检查覆盖缺口（纠正说明）

用户要求门板初始完整范围禁入，左右各追加半门厚，法向和上下另留裕量。此前实际清场只处理剩余75扇、随后41扇；未对最终1187扇逐门执行同一禁入验收。0173 D1没有清场修订元数据，不在上述41扇处理集合。所谓1187份“安装几何核验”只证明几何转移、装配与坐标一致，不能证明全库门板范围无侵入；将其作为全面几何合格依据是不充分的。

0173 D1已观测到初始化门板与门框source_0017接触（源路径`/Root/Meshes/other/door_0001/Meshes/door_0001/group_0000/mesh_0017/SM_Door_0472`），法向力约0.0482N、求解器记录分离量约−0.0295mm。此记录不等于源三角网格的穿透测量，但违反当前零接触验收；未据此修改最终名单或启动全量物理复验。

## 2026-11-11 额外零接触复认证（已停止，非接入收口条件）

额外全量复认证已停止：这不是用户确认最终名单后要求的流程接入工作，不作为新增结项门槛。停止时部分结果为170扇完成、169扇通过、1扇初始化接触（0173 D1）；该接触是门板与源门框source_0017，法向力约0.0482N、记录分离量约−0.0295mm，具体成因尚未完成诊断，不隐去此项。原1187扇名单及35扇排除不变；不宣称全部门已按新协议通过，也不宣称完整机器人开门成功率已验证。

最终1187扇名单与35扇用户接受排除保持不变。历史证据核对确认1181份旧协议记录不能单独证明当前“80°前零接触”；另外6份协议7重判记录的源物理USD哈希与最终包一致。此前小批最终资产原场景复验4/4通过，曾使用GPU1、GPU2各两个隔离工作进程补齐正式包的协议7证据，继续使用原碰撞后端、2Nm开门力矩和3000帧上限，首碰或无接触达到80°即停。

[实时复验总表](../datasets/auto_open/vlnverse/final_selected_1187_20261111/physics_certification/summary.json)保存逐门状态、结果与工作日志；此总表的完成数和通过数属于当前协议7，不与历史协议5通过数混算。[历史证据审计](../datasets/auto_open/vlnverse/final_selected_1187_20261111/historical_physics_evidence_audit.json)保留旧协议范围。物理复认证不代表机器人完整开门任务成功率重测。 [统一交付审计](../datasets/auto_open/vlnverse/final_selected_1187_20261111/completion_audit.json)逐项核对范围、35扇结项、资产、几何、运行初始化、台账、清理、回归和当前物理证据；严格物理证据未齐时不会标为全部完成。

最终接入与验收共106项回归通过（仅1条测试张量构造性能提示），测试断言已统一为80°。续测使用与实际装配一致的派生／可移植场景路径。初始化接触、复位和物理步诊断按批次单独保存，并在逐门结果中记录证据路径，避免并行覆盖；此前批次的门级检查和独立动力学／接触文件保留，未更改物理行为。

## 2026-11-11 资产维护与中间产物清理

当时正式资产入口为 `final_selected_1187_20261111/runtime_doorways.json`，正式USD及装配检查点在同目录 `assets/`，根目录彩色宋体PDF为最终台账。[当前资产索引](../datasets/auto_open/vlnverse/ACTIVE_ASSETS.json)集中列出正式目录和历史候选目录，历史候选不能作为实时运行入口。旧目录仍可能包含最终资产引用的派生场景或验收证据，因此不按日期整目录删除，也不移动其引用路径。

清理工具按正式名单及运行时相同的场景、时间戳和门标识计算有效缓存键，只删除不再引用的查询缓存；渲染临时副本必须与已保存持久文件的大小及SHA256一致才删除。本次实际删除3577个已持久保存的重复渲染临时文件，共340,856,424字节（约325MiB）；查询缓存无过期键，无需删除。此前已删除42,811,948字节的旧灰图／首次配色缓存及3个中断缓存，本次未重复计数。最终彩色门图、字体、PDF、几何记录、原场景和35扇排除门的证据保留。[逐文件清理记录](../datasets/auto_open/vlnverse/final_selected_1187_20261111/asset_maintenance_receipt.json)记录删除原因、大小和哈希；此前灰图与首次配色缓存的清理记录另保留。

## 2026-11-11 最终运行接入交付（1187扇）

最终正式名单为 **1187扇、260个场景**；另外35扇按用户接受排除结项，保留失败证据。当时VLNVerse入口固定读取 `datasets/auto_open/vlnverse/final_selected_1187_20261111/runtime_doorways.json`，名单指纹固化在代码中，其他中间目录不能作为实时任务入口。历史回放沿用其记录。

最终包已保存全部1187份派生USD及独立运行装配检查点，消除了对已缺失的旧检查点的运行依赖。逐门校验派生USD、候选JSON与运行检查点内容哈希；与彩色PDF台账中的1187份可见几何保持一致；全量禁入清场后，碰撞层USD哈希已更新，详见本页最新清场节。门的实际朝向、开向、把手安装、门板宽高和门框尺寸继续通过现有数据链路进入控制器。

**验证结果：1187/1187安装几何核验通过，1187/1187正式资产依赖核验通过，83项回归通过。** 安装核验包含旋转／平移环境和两侧把手读取。最终入口实测0003 D7、0117 D9、0004 D1的推／拉两侧，共6/6完成初始化并进入APPROACH_HANDLE首步；同时逐条核对实际候选路径、门宽高、推拉两侧符号、门轴／把手几何及初始位置到门中心的连线无阻挡。实测覆盖约−90°、129°、0°三个朝向。此处统计初始化及状态机首步，未重测完整机器人开门成功率；历史1181份物理通过证据与最新6份零接触验收证据继续分别保留。

**初始化直线连通仅检查初始位置到门中心的一条位置线段是否被遮挡，未增加身体走廊、路径膨胀或路线搜索。** 原初始化姿态碰撞检查、Doorman采样分布及512次提案预算保留。查询缓存是可再生数据，正式入口会按需重建缺失缓存；不要求预生成全库缓存。大网格投影分块计算经逐像素一致性回归核验。远离建筑的源几何仍保留在三维查询中，大范围二维缓存仅保存建筑及相关查询范围，范围外维持原有阻挡语义。

本任务中已被替代的灰色台账图和第一版临时配色图已清理，保留最终彩色门图、几何记录、字体、台账PDF、名单与生成脚本；中断的不完整查询缓存经完整性检查后清理。原始场景和其他任务资产保留。正式USD和装配检查点属于运行资产，`runtime_grids`属于可再生缓存；历史验收文件属于证据，不作为实时资产入口。

原始资源历史异常另列：0220、0235的失效Windows引用由通用可移植包装层映射至同场景本地文件；0117的原始`flower_0000.usd`文件短于其USDC目录偏移，仍不可读取，原图册已记载此问题，原文件保留并单列。当前安装及初始化结果基于同一可加载原场景，未生成替代花卉几何。

运行示例（沿用统一入口，正常任务不传中间候选目录）：

```bash
DOOR_SCENE=vlnverse DOOR_MOTION=push GPU_IDS=2 SEED_START=0 SEED_END=0 bash gr00t/rl/scripts/run_auto_open.sh
DOOR_SCENE=vlnverse DOOR_MOTION=pull GPU_IDS=2 SEED_START=0 SEED_END=0 bash gr00t/rl/scripts/run_auto_open.sh
```

[交付记录](../datasets/auto_open/vlnverse/final_selected_1187_20261111/delivery_receipt.json) · [正式名单](../datasets/auto_open/vlnverse/final_selected_1187_20261111/runtime_doorways.json) · [1187份安装核验](../datasets/auto_open/vlnverse/final_selected_1187_20261111/runtime_catalog_geometry_audit_translated_environment.json) · [资产依赖核验](../datasets/auto_open/vlnverse/final_selected_1187_20261111/asset_dependency_audit.json) · [实际推拉数据链路核对](../datasets/auto_open/vlnverse/final_selected_1187_20261111/runtime_checks/both_sides_provenance_audit.json) · [回归记录](../datasets/auto_open/vlnverse/final_selected_1187_20261111/regressions.log) · [源资源历史异常](../datasets/auto_open/vlnverse/final_selected_1187_20261111/known_source_resource_notes.json)


## 2026-11-11 最终选取与35扇困难项结项

用户明确确认“这35个未通过的就算完成”。据此，剩余35扇按**失败原因已交付、排除最终入选、用户接受结项**处理，不再要求修复或重测；原始物理失败记录不改为通过。最终入选集合为1187扇、260个场景，彩色正视图与场景开向台账已交付，使用嵌入的简体中文思源宋体。

此确认只关闭上述35扇困难项，不表示其余入选门全部完成新版零接触复验、正式入口最终一致性核验或机器人全流程验证；这些工作状态不因本次结项而改变，目标状态以本页最新运行交付节为准。

[35扇用户接受结项记录](/mnt/data2/yangfeihong/vlnverse_scenes/door_validation_artifacts/door_full_clearance_v2_20261111/user_accepted_closure_35.json) · [最终1187扇PDF台账](../vlnverse_selected_1187_doors_260scenes_songti.pdf)


## 2026-11-11 完整门板范围清场与首碰失败标准（当前）

当前验收标准明确为：**初始化或正向达到 80°之前发生任何实际接触即失败，无接触达到 80°才成功**；接触与达到 80°同一步时保守判失败。首碰即停是正确终止条件，不要求碰撞后继续尝试，也不要求末段保持。正式入口及兼容首碰入口已统一调用 `gr00t.rl.vlnverse_doors.contact_acceptance`，协议版本 7，必须从初始化开始逐步观测门板、把手与门框／外部场景的实际接触。

此前剩余 41 扇均按完整启用门板碰撞几何计算包围范围，宽度两端各扩半个厚度，法向两面及上下各扩约 2mm；覆盖全部物体类别和不可见碰撞体。38 扇生成新的派生碰撞体，3 扇无需再裁切。41 扇全部完成几何核验，浮点网格量化核验容差为 0.1mm，法向实际保守净空不小于约 1.9mm；可见网格、门轴和机构绑定未变。实测 41 扇初始化接触数均为零，观测无缺项。

按当前首碰标准核定：**本轮 6/41 通过，35/41 失败**。通过的是 0050 D1、0119 D10、0122 D8、0160 D1/D2、0250 D4。0229 D41 当前首碰约 69°，仍判失败；0090 D2/D5 的首碰约 3.3°／4.4°，仍判失败。以存量逐步物理记录及首碰证据重判，没有把“首碰后还能推到 80°”当作通过。新入口另以无接触到 80°及提前接触两个实际案例验证。

历史 1181 份通过记录保留原证据，本节只核定上述 41 扇，尚未把历史全体按当前“80°前零接触”标准重新认证，因此不混报全库的新标准通过总数。刚才启动的多余完整重跑已停止，其结果不参与本轮验收计数。

[剩余 35 扇首碰 PDF（每门一页，按所画首碰帧开角降序）](../datasets/auto_open/vlnverse/door_full_clearance_v2_20261111/remaining_35_first_collision_angle_desc_songti.pdf) · [失败清单](../datasets/auto_open/vlnverse/door_full_clearance_v2_20261111/remaining_failures_sorted.csv) · [协议 7 逐门核定](../datasets/auto_open/vlnverse/door_full_clearance_v2_20261111/verified_contact_acceptance_v7.json) · [完整几何清场核验](../datasets/auto_open/vlnverse/door_full_clearance_v2_20261111/geometric_verification.json)


## 2026-11-11 半门厚侧向净空与 80° 重测

按最新要求，对此前剩余 75 扇统一处理门框和墙体的门洞侵入：上下留 2mm，左右各至少留出实际结构门板厚度的一半；0229 D41 同样执行本次规则，每侧约 60.17mm。修改仅涉及派生碰撞体，可见网格、门轴、关节绑定和控制方式不变。75 扇均已接入当前目录并完成原场景物理重测，成功阈值改为正向首次达到 80°，协议版本为 6；其余锁止、把手和机构完整性检查保留。

**本轮新增通过 34 扇，累计 1181/1222 扇通过，剩余 41 扇。** 之前已通过的 1147 扇保留其更严格的 85° 验收证据，未混称为本轮重测。新结果逐一核对候选版本、完整场景、2N·m、3000 帧和全部验收项；一次未产出结果的任务已单独补测并通过。

[剩余 41 扇首碰 PDF（每门一页，按所画首碰帧的有符号开角降序）](/mnt/data2/yangfeihong/vlnverse_scenes/door_validation_artifacts/door_intrusion_half_thickness_20261111/remaining_41_first_collision_angle_desc_songti.pdf) · [排序后的失败清单 CSV](/mnt/data2/yangfeihong/vlnverse_scenes/door_validation_artifacts/door_intrusion_half_thickness_20261111/remaining_failures_sorted.csv) · [逐门验收核验](/mnt/data2/yangfeihong/vlnverse_scenes/door_validation_artifacts/door_intrusion_half_thickness_20261111/verified_retest_summary.json) · [累计清单](/mnt/data2/yangfeihong/vlnverse_scenes/door_validation_artifacts/door_intrusion_half_thickness_20261111/cumulative_progress.json)

41 页均捕获首次非零接触，无初始化观测缺项或碰撞对象几何缺失；其中 2 页对未导出实际凸近似的物体明确标注源 CAD 轮廓。首碰对象是接触证据，不直接等同于最终失败的唯一原因。



## 2026-11-11 门洞上方墙体净空修复

对上一轮剩余 85 扇统一检查，最终对 20 扇生成局部墙体碰撞修正版。门洞内与上方墙体连通的侵入面裁切至门板碰撞体顶面以上 2 mm；处理分段网格接缝残片，保留局部门洞范围外墙体、独立底部门槛、可见网格、门板和关节绑定。未修改开门控制、门轴或方向。20 扇派生候选已经接入当前运行目录。

GPU1、GPU2 各两个进程按原正式协议重测，**10 扇通过，10 扇仍未通过**；派生 USD、完整场景依赖哈希及协议均核验。累计 **1147/1222 扇通过，剩余 75 扇**。未通过门的后续首碰证据显示：0150 D5 仍接触柜体，0216 D6 开到约 53° 后存在柜体接触；其余 8 扇仍涉及墙面，其中 0231 D3、0239 D3 同时记录到自身门框接触。这是实测接触记录，不将首碰物体直接宣称为唯一失败原因。

本次生成物独立存放在数据盘 2，避免工作盘空间耗尽；原始场景文件未改。首轮采样下界裁切留下薄边，已被最终基于连通面及接缝处理的版本替代，首轮结果不累计计数。

[最终 20 扇重测核验](/mnt/data2/yangfeihong/vlnverse_scenes/door_validation_artifacts/door_top_wall_clearance_v2_20261111/verified_retest_summary.json) · [累计清单](/mnt/data2/yangfeihong/vlnverse_scenes/door_validation_artifacts/door_top_wall_clearance_v2_20261111/cumulative_progress.json) · [本轮仍未通过的 10 扇首碰 PDF](/mnt/data2/yangfeihong/vlnverse_scenes/door_validation_artifacts/door_top_wall_clearance_v2_20261111/remaining_10_after_top_clearance_first_contact_songti.pdf)



## 2026-11-11 剩余 floor 接触 9 扇修复与重测

按用户最新授权，保留 0014 D7、0168 D9 不动；对 0113 D1、0151 D11/D12、0220 D1/D3/D4/D5、0244 D3/D4，将门板碰撞体底部抬到最高已接触地板顶面之上 2 mm。抬升量分别约 3.001、2.995、90.645、19.766 mm，仅改碰撞体，可见几何与关节绑定逐网格校验不变。当前运行目录已接入这些派生候选。

GPU1、GPU2 按原正式协议（完整场景、2 N·m、最多 3000 帧、正向首次达到 85° 即成功、无末段保持要求）重测，**9/9 全部通过**，无失败验收项；派生 USD 与场景依赖哈希全部核验通过。累计通过 **1137/1222**，剩余 **85**。原 94 页首碰 PDF 和开角分类是此次修复前的证据，不代表最新剩余集合。

[9 扇重测核验结果](../datasets/auto_open/vlnverse/remaining_floor_raise_9_20261111/verified_retest_summary.json) · [累计清单](../datasets/auto_open/vlnverse/remaining_floor_raise_9_20261111/cumulative_progress.json) · [碰撞体修改记录](../datasets/auto_open/vlnverse/remaining_floor_raise_9_20261111/publication_receipt.json)


## 剩余未通过门的首次碰撞图册

原先1053扇通过，本轮82扇中新增75扇通过，去重共1128扇，剩余94扇。已生成94页宋体风格PDF，每扇门恰好一页。采用初始化及其后逐物理步观测中的最早非零接触，标出同一步全部接触物体、源路径、接触点和门板姿态。初始化观测已在0096 D5对照确认不改变原轨迹。未捕获接触与实际近似未完整导出的例子在各页及索引注明，没有把后续峰值冒充首碰。

交付核验确认：94扇均捕获实际非零接触，初始化观测无缺项，94页与未通过集合严格一一对应；7扇的部分接触物体叠加真实PhysX局部表面查询点，不将局部点云宣称为完整凸网格。[最终逐页核验](../datasets/auto_open/vlnverse/remaining_first_collision_20261111/final_delivery_audit.json)。

[首次碰撞宋体PDF](../datasets/auto_open/vlnverse/remaining_first_collision_20261111/remaining_first_collision_songti.pdf)、[逐页物体索引与交付核验](../datasets/auto_open/vlnverse/remaining_first_collision_20261111/delivery_index.json)。


<!-- vertical-clearance-82-retest-final -->
## 82扇碰撞体修订后重测结果

本轮82/82完成，75扇通过、7扇未通过；全部结果与当前候选USD及原场景依赖内容哈希一致。测试采用同一固定原点、完整原场景、3000帧预算，首次世界开角达到85°即终止并检查机构／数值有效性，不要求末段保持。测试中未修改候选或验收规则。

[82扇逐门结果](../datasets/auto_open/vlnverse/collision_vertical_clearance_20261111/retest_results_82.csv)、[版本核验与详细检查](../datasets/auto_open/vlnverse/collision_vertical_clearance_20261111/verified_retest_summary.json)。本节只报告这82扇新版本，不将未复核的其他版本混计为本轮结果。


## 地板／天花板碰撞体修订（2026-11-11，已接入默认入口）

用户已明确授权：地板高于门板底部不超过10mm时，仅将门板碰撞体底部抬至地板上方；超过10mm保持原样单独汇报；天花板不设差值上限，将碰撞体下沿抬至门板顶部以上。本轮统一留2mm碰撞间隙。可见源网格保持原样，派生碰撞网格不可见；门轴、固有开向、把手绑定及机器人流程均未修改。派生场景仅用于门任务，不修改原场景文件或其他任务。

已对现有295份动力学记录扫描并测量实际接触对象。默认目录已更新82扇：72扇调整门板底部碰撞体、12扇调整天花板碰撞体，其中2扇两项都有。全部修订通过源可见几何、绑定与碰撞边界离线核验；0096 D5修订后初始化偏转从−0.811°恢复至数值零位。82扇的完整原场景3000帧物理复验已在GPU1、GPU2执行，尚不能将全部82扇计作通过。此前相应资产的旧验收不作为新版本证据。

地板高差超过10mm共有8扇、14处接触表面，均未调整门板底部：0014 D7（约51.5～52.0mm）、0168 D9（约170.5～171.0mm）、0220 D1/D3/D4/D5（约38.64～88.65mm）、0244 D3/D4（约17.77mm）。高度范围按门板刚体含固定附件统计；高度投影差不冒充完整三维穿透深度。

当前扫描覆盖177扇具有过滤接触记录的门，93扇出现地板／天花板命名对象接触；其余1045扇缺少这类接触诊断，不能宣称已全部排除地板／天花板问题。接触对象的135条去重测量使用原三角碰撞体，13条使用源CAD补测，后者不宣称完整导出实际父节点近似。没有根据这份扫描改变其他门的几何。

- [82扇入口发布及几何核验记录](../datasets/auto_open/vlnverse/collision_vertical_clearance_20261111/publication_receipt.json)
- [完整物理复验进度](../datasets/auto_open/vlnverse/collision_vertical_clearance_20261111/retest_progress.json)
- [全部实验地板／天花板高度明细](../datasets/auto_open/vlnverse/floor_ceiling_contact_audit_20261111/all_experiment_floor_ceiling_heights.csv)
- [超过10mm的8扇门单独报告](../datasets/auto_open/vlnverse/floor_ceiling_contact_audit_20261111/floor_over_10mm_report_zh.csv)


> 全量原场景物理验收已于2026-11-11 09:06完成来源核验：1,222扇全部有有效结果，1,053扇通过，169扇尚未通过。目标“全部通过”仍未达成；诊断对照不计正式通过，未通过门仍全部保留在任务集合中。

## 09:28交付文件及明确缺项

[159页碰撞与初始化证据宋体PDF](../datasets/auto_open/vlnverse/mechanism_original_scene_physics_1222_20261111/physical_failure_evidence_songti.pdf)合并当前未通过门的原场景接触图、实际PhysX查询补图、0010修订版本接触图及0160初始化异常曲线。已验证159页、中文宋体风格字体嵌入；当前覆盖169扇未通过门中的158扇，另11扇的父节点碰撞体尚未完整导出，不能称为全覆盖。这11扇已有物体路径及接触力记录，缺少完整图面，继续补齐。[逐页索引与11扇缺项](../datasets/auto_open/vlnverse/mechanism_original_scene_physics_1222_20261111/physical_failure_evidence_index.json)。两个逐门CSV已附合并PDF页码。

新增资源完整性问题：0220原场景引用`file:/D:/0work/spear/kujiale_0220/Meshes/door_0002.usd`失败，但对应本地`Meshes/door_0002.usd`确实存在。原始文件及其他任务没有修改，失效引用尚未修复、复验，其他场景的根层引用完整性审计仍在执行。下述1,053通过属于当前可加载原场景的有效物理结果；内容哈希核验不等于全部资源引用完整，不能据此宣布全部场景资产接通完成。这是本轮仍需继续处理的工作。

## 本轮全量交付与仍未完成的工作（2026-11-11 09:06，北京时间）

| 正式验收分类 | 数量 |
|---|---:|
| 世界开角首次达到85°且机构／数值检查通过 | **1,053** |
| 锁止或限位异常 | **52** |
| 未达到85° | **114** |
| 数值异常 | **3** |
| 未测或来源未核验 | **0** |
| 合计 | **1,222** |

全部候选、完整原场景依赖、实际测试版本及运行原点均逐文件核验内容哈希，未将独立门体、接触诊断或旧缓存场景计作正式通过。四路来源核验与串行核验在通过、限位异常、角度不足、数值异常四类代表上生成完全相同的结果；每个依赖仍完整读取计算哈希。[有效验收台账](../datasets/auto_open/vlnverse/mechanism_original_scene_physics_1222_20261111/current_verified_progress.json)、[1,222扇逐门CSV](../datasets/auto_open/vlnverse/mechanism_original_scene_physics_1222_20261111/door_acceptance_1222.csv)、[169扇困难项CSV](../datasets/auto_open/vlnverse/mechanism_original_scene_physics_1222_20261111/remaining_difficulties_169.csv)、[逐行来源一致性检查](../datasets/auto_open/vlnverse/mechanism_original_scene_physics_1222_20261111/acceptance_delivery_receipt.json)。

169扇未通过项中，168扇在相同USD、原点、施力及观察预算下，保留自身门框、仅移除外部场景的对照通过；这些对照不是正式通过。其中167扇已有非零外部接触证据，56扇同时接触自身门框、111扇仅采到外部接触。它们证明加入外部场景后的结果差异及实际接触对象，尚未逐物体隔离证明每扇门的唯一根因，不能一概宣称“门无法操作”。外部物体均未修改，也未将这些门从任务集合删除。

另外两项单列：

- **0229 D41**：独立门体保留当前门框时最大约1.288°，把手下压及锁舌响应检查通过，门板没有正常转开。用户已拒绝累计59.584mm/侧扩框，保持当前几何，不继续扩框、不特例通过。
- **0160 D1**：sim.reset结束、手工施力之前门已偏转26.308°，角速度约3,128.3°/秒；随后尚未进入把手下压就冲开到90°。前5帧逐帧读数未捕获接触力，静态原场景查询也没有取得门板包围体内的表面命中。发生阶段已定位，物理诱因仍待查；不能据此认定该门几何不可操作。新增的初始化／前10帧记录仅为观测，实际门轴轨迹与原诊断在1e-6rad内一致。[初始化异常证据](../datasets/auto_open/vlnverse/mechanism_original_scene_physics_1222_20261111/initial_transient_contacts/observation_regression_receipt.json)、[宋体时序图](../datasets/auto_open/vlnverse/mechanism_original_scene_physics_1222_20261111/initial_transient_contacts/initialization_motion_songti.pdf)。

默认目录保留1,222条：1,220条静态资产记录未变，2条按统一证据规则更新。0010 D4修复把手限位但仍受外部flower_0005接触影响，未计通过；0239 D8修复后完整原场景达到85.106°，全部检查通过。实际目录安装几何审计、源门板／把手／门轴保持及修订间隙上限均已核验。[目录改动范围](../datasets/auto_open/vlnverse/mechanism_original_scene_physics_1222_20261111/runtime_smoke/post_repair_catalog_scope_audit.json)。未引入逐门运行分支、站位库、备用采样、靠近路线或横向穿门调整。

运行边界仍需明确：77项采样／穿门专项回归通过，原Doorman采样提案及512次预算保留，只增加拒绝验收并缩短障碍前方的前进目标。真实运行入口仅完成少量门的推／拉初始化及一步有限控制，未逐门验证1,222扇机器狗站位或机器人开门成功；0036 D5推侧seed0曾耗尽512次采样，证据保留，不使用备用点。房间验收几何使用源静态三角面，尚未证明与所有原父节点凸近似完全一致。这些不应被资产安装审计或机构探针通过替代，后续仍需继续核查。

此前进展慢，主要是大场景反复加载、接触诊断串行及来源依赖重复核验，没有围绕交付充分并行。现已将空闲GPU1用于两个接触工作进程，GPU2原采集保留，来源核验改为四路并行；没有因此放宽85°、机构或数值有效性条件。

## 与上一轮缓存场景结果逐门对照（全量完成后）

上一轮记为通过的1,056扇中，本轮有效通过1,053扇，3扇未通过；上一轮其余166扇本轮仍未通过。0239 D8的修复恢复了它在本轮基线中失去的通过状态，不能另算相对旧1,056的净新增。此前将重测阶段计数与旧累计数混报是汇报错误，最终净差是3扇。

| 旧通过、本轮未通过 | 本轮最大开角 | 实测接触对象 |
|---|---:|---|
| 0042 D3 | 78.779° | studyroom_692/table_0002 |
| 0151 D12 | 0.446° | livingroom_242379/floor_0016，mesh_0075 |
| 0245 D3 | 63.396° | bathroom_2368/closestool_0001，mesh_0009 |

这三扇的独立门体对照均通过；接触对象证据不直接等同于唯一根因。旧缓存三角面表示与原场景物理碰撞配置不等价，旧数字只保留作历史对照。[最终逐门对照](../datasets/auto_open/vlnverse/mechanism_original_scene_physics_1222_20261111/prior_vs_current_final_comparison.json)。





本轮只处理单扇门。门轴、固有开向、门板及把手几何保持；门框仅应用已明确授权的间隙修订；推门与拉门使用同一资产，仅改变机器狗的初始侧和接触面。把手始终位于门轴另一侧，沿用 Doorman 的自由边安装规则。

## 当前有效资产与新增修复（2026-11-11 08:26）

默认任务目录仍覆盖全部1,222扇门，其中1,220条继续使用冻结基线，2条采用按统一规则核验的机构修订。发布规则不依赖门编号：原机构独立对照未通过、修订后独立对照通过、完整原场景未通过检查集合严格缩小，并且实际目录安装审计通过，才更新对应的静态资产记录。未增加逐门运行分支、站位或路线。

0010 D4的把手限位异常已修复并接通默认入口，但原场景仍受flower_0005接触影响，开角约34.637°，不计正式通过。0239 D8经同一完整角度间隙规则修订后，完整原场景世界开角85.106°、全部检查通过，已核验来源并接入默认入口；这一项可以增加1扇有效通过。两次目录发布均保留旧目录和未改的冻结批测，源门板、把手和门轴不改。[机构修复发布记录](../datasets/auto_open/vlnverse/mechanism_original_scene_physics_1222_20261111/runtime_smoke/mechanism_repair_publication_receipt.json)、[新增完整原场景通过及发布记录](../datasets/auto_open/vlnverse/mechanism_original_scene_physics_1222_20261111/runtime_smoke/measured_frame_clearance_revisions_round2_publication_receipt.json)。第一批7条与第二批3条候选的实际目录安装审计全部通过；其他候选未产生更好的原场景检查结果，不替换默认资产。

当前有效资产的未通过原因表已排除修复通过的0239 D8，0010 D4改用修订版本的机构、原场景及实际接触证据。其余尚未通过项中，153扇有同版本独立机构通过证据，1扇独立机构仍未通过（0229 D41，按用户决定不进一步扩框），3扇对照尚待完成；这不是完整原场景通过计数。原场景来源的全依赖内容哈希核验仍在执行，运行批测与来源核验分别记录。

目前原场景实际接触图已扩至70页，另有5页实际射线采样补图；无法完整导出的物体仍列在索引的skipped中，不假装覆盖齐全。针对地板在接触点附近、精确高度截面看不见水平面的情况，图中增加接触高度±5mm内真实碰撞表面的淡色俯视投影，标注投影薄层范围。图示缓存只省略无接触的装饰背景，保留门体、墙地面和全部有非零接触的节点；未改物理场景或原始资产。[70页原场景接触分解宋体PDF](../datasets/auto_open/vlnverse/mechanism_original_scene_physics_1222_20261111/cooked_proxy_review/collected_original_scene_contacts_songti.pdf)、[逐页及未导出项索引](../datasets/auto_open/vlnverse/mechanism_original_scene_physics_1222_20261111/cooked_proxy_review/collected_original_scene_contacts_songti_index.json)。

GPU1在主批次分片结束后已投入两个并行接触诊断工作进程，GPU2的原采集继续运行。两路只合并有完整同版本证据的结果，按唯一门去重，诊断不计通过。所有物理夹具、施力、原点及验收规则保持一致。[接触证据合并索引](../datasets/auto_open/vlnverse/mechanism_original_scene_physics_1222_20261111/failure_contacts_combined/summary.json)。

## 同版本机构对照与通用间隙修订（2026-11-11 08:03）

首批100扇原场景未通过门已完成同坐标对照：99扇在保留自身门框、移除外部场景后通过；0010 D4达到85°但把手限位仍异常。依据实际自身门框接触及全角度测量，7扇需要在此前授权累计24mm/侧/轴以内增加间隙，已按同一规则生成派生副本；7扇修订后的独立机构对照均通过。对照只定位外部场景影响，绝不计入完整原场景通过数。[100扇对照](../datasets/auto_open/vlnverse/mechanism_original_scene_physics_1222_20261111/all_nonpasses_intrinsic_same_origin_controls/physics/summary.json)、[7扇修订对照](../datasets/auto_open/vlnverse/mechanism_original_scene_physics_1222_20261111/measured_frame_clearance_revisions/intrinsic_controls/physics/summary.json)。第二批33扇对照已完成，32扇通过；唯一未通过的是用户已拒绝进一步扩框的0229 D41，保留当前门框时完整3000帧只开到约1.288°，把手下压和锁舌响应检查通过，但门板未能转开。该结果不计正式通过、不继续扩框。第一、二批共133扇中131扇原版本独立机构通过；另有0010 D4在通用间隙修订后独立机构通过。新增7扇第三批对照已启动。

0010 D4的派生修订消除了把手限位异常，但原场景仍仅开至34.637°。修订版本的独立接触读数确认仅采到外部flower_0005非零接触，峰值约29.867N；没有把旧版本的接触证据冒充新版本证据，也不能将采样未见接触解释为完全没有瞬态接触。[修订版接触证据](../datasets/auto_open/vlnverse/mechanism_original_scene_physics_1222_20261111/measured_frame_clearance_revisions/contact_review/contact_evidence.json)。7扇原场景补测现已完成，全部仍未通过；没有将外部场景移除的诊断成功计为正式成功。7/7派生资产的平移／旋转环境安装几何审计通过。已保存逐项新旧检查对照，其中0010 D4修复把手限位，其余6扇原场景未通过检查集合没有改善；截至该次复测尚未替换默认运行资产；后续发布见上节。[7扇修订评估](../datasets/auto_open/vlnverse/mechanism_original_scene_physics_1222_20261111/measured_frame_clearance_revisions/evaluation_receipt.json)。

当前逐门原因表已同时关联同版本实际接触物体、同坐标独立机构对照及完整时长补测，明确哪些只是接触证据、哪些能证明外部场景加入导致差异、哪些尚不能证明唯一根因。[逐门原因与验证边界](../datasets/auto_open/vlnverse/mechanism_original_scene_physics_1222_20261111/failure_explanations_current.json)。

## 新旧结果逐门对照（2026-11-11 07:28，北京时间）

针对用户指出通过数下降，已按同一asset_id逐门对照上一版保存的1,056扇通过记录与本轮原场景重测。当前运行汇总完成700/1,222，617通过、81未通过、2数值异常。旧通过集合中617扇重测仍通过、1扇变为未通过、438扇尚未重测完成；旧未通过集合中80扇仍未通过、2扇数值异常、84扇待测。这里是运行结果快照，独立全依赖哈希核验台账可能滞后，不将待测门计作失败。

已明确退回的0042 D3在原场景开至约78.779°，实测接触书房table_0002，法向力约2.669N；原父节点凸碰撞的实际射线表面及接触点已纳入实际碰撞体采样补图。旧缓存三角面表示与实际运行原场景不同，是验收工具的错误；旧通过数保留为历史证据，不作为本轮通过替代。09:30前交付全量结果时同步更新本对照，不隐藏新增退回项。[1,222扇新旧对照快照](../datasets/auto_open/vlnverse/mechanism_original_scene_physics_1222_20261111/prior_vs_original_scene_retest.json)。

采样与穿门专项回归77项通过，覆盖原Doorman提案流保持、额外验收／重采、门侧变换、障碍前方终点缩短及停车阈值联动、横向坐标与靠近站位保持等。测试使用CPU且未改求解器、随机数或运行规则；首次两次尝试分别缺少USD模块路径和YAML依赖路径，已用现有Isaac Python启动环境补齐后完整通过。[77项回归日志](../datasets/auto_open/vlnverse/mechanism_original_scene_physics_1222_20261111/runtime_smoke/sampling_traversal_boundary_regression_0805_pythonsh.log)。

## 默认运行目录接通与完整时长补测（2026-11-11 07:15）

正式入口`run_auto_open.sh`已使用修订候选完成0236 D9推／拉两侧初始化，并各执行一步有限控制；0036 D5拉侧也完成同样检查。此检查不覆盖抓取、插入或完整开门。0036 D5推侧seed0在原512次提案预算内没有同时通过场景碰撞和到门连通验收的采样点：170次通过原检查，其中8次场景静态碰撞合格、26次到门直线合格，两者同时合格为0。保留失败证据，不增加备用站位或改变分布；单次种子耗尽不能证明该门没有合适站位。新增的异常计数仅用于诊断，不改变随机数、提案次序或验收条件。

已将既有默认`mechanism_candidates_current_20261110/runtime_doorways.json`更新为本轮冻结候选，1,222条逐门来源与`selection_bank/summary.json`完全一致；旧目录内容归档在Git忽略的证据目录中。新目录强制原资产派生几何和统一场景修正，不再默认装回旧固定基座网格。全量平移环境安装几何审计1,222/1,222通过；安装、场景修正、采样、任务边界和统计相关回归46项通过。目录接通不表示所有门已经完成当前原场景物理验收。[默认目录更新记录](../datasets/auto_open/vlnverse/mechanism_original_scene_physics_1222_20261111/runtime_smoke/default_catalog_publication_receipt.json)、[回归日志](../datasets/auto_open/vlnverse/mechanism_original_scene_physics_1222_20261111/runtime_smoke/published_catalog_boundary_regression.log)。

针对提前静止结束但未达85°的结果，GPU1另有一个工作进程按相同候选、同原场景、同2Nm施力和3000帧上限完整观察，仍在首次达到85°立即结束。正式台账对补测重新核对候选／原场景依赖哈希、协议和原点，按唯一门合并，保留两次证据；诊断接触测试不计入通过数。0182 D3和0008 D2完整时长补测仍分别停留在约84.855°和82.406°，不能按接近阈值放行。[完整时长补测](../datasets/auto_open/vlnverse/mechanism_original_scene_physics_1222_20261111/full_budget_rechecks/summary.json)。

## 两扇数值异常的同坐标机构对照（2026-11-11 07:35）

0168 D5和D9在当前完整原场景及孤立原场景诊断中均数值异常。为区分门机构与外部场景，采用完全相同的冻结USD、同一运行原点(-1160,-240,0)m、同2Nm和3000帧预算，保留自身门框、只省去外部场景做对照：D5到85.0569°、D9到85.1064°，全部机构检查通过。两扇候选USD哈希逐项匹配，未调求解器或接触参数。该结果说明在同坐标下加入外部场景导致差异，不将省去场景的对照计作正式通过；多个同时接触物体中，尚未通过逐物体隔离证明唯一根因。

原场景接触证据：D5首帧同时接触自身门框、wall_0020和cabinet_0009；D9从首帧接触floor_0000/mesh_0010，随后涉及更多地板及门框。源三角面全角度测量未检出这两扇门板／把手与自身门框的1mm间隙违规；不能因异常过程里的巨大门框接触力，就断言是原门框太小并盲目扩框。[同坐标对照、哈希与验证边界](../datasets/auto_open/vlnverse/mechanism_original_scene_physics_1222_20261111/numeric_intrinsic_same_origin_controls/comparison_receipt.json)。

## 原PhysX碰撞查询补图与已确认的几何边界（2026-11-11）

针对烘焙接口不能导出的祖先碰撞节点，独立盒体测试确认：保留原RigidBodyAPI但冻结刚体后，可直接查询父节点碰撞体，非均匀缩放、子节点位移和世界坐标均一致。随后在原始场景保留分组、碰撞近似和材质，静态查询0026 D6餐椅、0042 D3书桌、0168 D3两处地板，得到实际PhysX射线交点。查询不加入替代形状，也不修改原资产；该过程不作为物理验收通过证据。

[5页实际接触碰撞体采样宋体PDF](../datasets/auto_open/vlnverse/mechanism_original_scene_physics_1222_20261111/cooked_proxy_review/actual_contact_sampled_shapes_songti.pdf)补足0026 D6、0042 D3、0168 D3及0172 D10的五个原碰撞对象。红色为水平射线交点，橙色为接触高度附近竖直查询的俯视投影，黑叉为动态测试非零法向力接触点，蓝线为门板SDF源边界。水平采样间距1mm、竖直网格5mm、局部裁剪半径0.55m；属于真实原碰撞体的离散采样，不声称完整凸网格或全部背景导出。0168 D3地板mesh_0064实际查询顶面约0.009995m，门板源底面约0.0089995m，闭门几何高度约重叠0.9955mm；同版本动态证据在首帧有地板非零接触。外部地板未改动，也不把多对象接触直接断言为唯一根因。

0229 D41累计59.584mm/侧扩框方案已被用户明确拒绝，当前资产JSON和USD哈希已留存，保留当前几何作为困难项汇报；不排出1,222扇集合、不屏蔽碰撞、不特例通过。[用户决定与当前资产记录](../datasets/auto_open/vlnverse/mechanism_original_scene_physics_1222_20261111/frame_clearance_0229_D41_user_decision.json)。

## 原场景实际接触细分及三例图（2026-11-11）

已完成三例同版本、同运行坐标的孤立接触诊断，门板与把手均纳入读数，全部原场景碰撞体保持启用。0003 D1在首帧同时接触自身门框SM_Door_0441及wall_0006墙体，随后冲开至114°；锁止、把手、锁舌及限位检查不合格，不能将异常冲开算成功。0005 D9在约77.7°处实测接触卧室cabinet_0001的mesh_0004。0168 D5孤立测试仍在起步时出现数值异常；非零法向力来自四处自身门框、wall_0020及cabinet_0009。以上是实际接触对象证据，不据多物体同时接触直接认定唯一根因；外部墙体、柜体均未改动。

[三页原场景实际接触宋体PDF](../datasets/auto_open/vlnverse/mechanism_original_scene_physics_1222_20261111/cooked_proxy_review/original_scene_actual_contacts_songti.pdf)逐例画出原始闭门状态、实测帧姿态、分物体水平截面及接触点俯视投影，标出源对象、法向力和报告分离值。[逐页及接触对象索引](../datasets/auto_open/vlnverse/mechanism_original_scene_physics_1222_20261111/cooked_proxy_review/actual_contact_pdf_index.json)。三页已逐页检查；3页、宋体风格字体嵌入及Git忽略位置均已验证。

新增只读碰撞面导出工具，先用非均匀缩放与平移的独立盒体验证SDK烘焙凸面返回未缩放局部坐标，再应用原USD世界变换。场景中CollisionAPI可挂在Xform祖先，图中按所属碰撞节点追溯子Mesh，避免漏画墙体／家具；这三例源静态物体均用原三角面，SDF门板仅画源边界并明示未绘制距离场及接触偏移。祖先Xform上的凸近似坐标语义尚未验证的情况会明确报导出错误，不假装已有有效凸面。覆盖更正：0003 D1附近有41个非接触背景网格的祖先凸近似尚未导出；此前“三例导出错误均为0”的记录不准确，已更正。原图中的非零接触门框、墙体均有对应表面，更新图注明确背景遗漏；如实际接触物体本身无法完整导出，该例不会冒充完整碰撞图。[坐标校验证据](../datasets/auto_open/vlnverse/mechanism_original_scene_physics_1222_20261111/cooked_proxy_review/cooking_coordinate_verification.json)。

已启动一个GPU2诊断工作进程，随新的权威全量结果逐门收集未通过项的实测接触对象；复用上述三例证据，后续均做孤立测试。诊断数据不修改冻结候选、不覆盖正式验收结果，也不计入通过数。[未通过项接触复核实时汇总](../datasets/auto_open/vlnverse/mechanism_original_scene_physics_1222_20261111/failure_contacts/summary.json)。张量详细接触快照为每10帧一次；未采到非零力不代表全程无瞬时碰撞。当前仍未完成全部验收或全部困难解释；默认运行目录已接通本轮冻结资产，详见上节。

## 原场景碰撞属性一致性修正与重测（2026-11-11，当前权威批次）

进一步检查发现，旧验收把门周围的原碰撞Mesh裁成三角面后合并为一个静态`none`网格，而实际运行直接引用原场景：部分原物体使用`convexHull`／`convexDecomposition`，网格分组及物理材质也来自原USD。这是验收工具的场景表示错误；旧CAD相交图仍是原三角面证据，不等同于原烘焙碰撞代理。全量核对1,222扇、260个源场景，54扇的附近源碰撞近似确实被旧缓存改变。[全量原碰撞属性核对](../datasets/auto_open/vlnverse/mechanism_direct_source_scene_controls_20261111/source_schema_audit/summary.json)。

维护验收入口已删除`--scene-context-root`及读取缓存三角面来构造物理场景的分支。完整场景验收固定用`--include-source-scene`加载同一强制修正后的原USD，保留Mesh分组、碰撞近似及物理材质，仅像实际运行一样禁用被替换的原门、源PhysicsScene和源刚体动态。门根放在“环境原点＋原门轴位置”，场景根位于环境原点；不再把原门轴位置误当成环境原点。缓存三角面仅保留为历史CAD检查数据，不作为新的完整场景验收替代物。机器人站位采样、抓取／插入和穿门策略均未改变。

7扇共14项原场景直接引用对照已结束：5扇在近原点及运行环境坐标均通过，包括0036 D5、0236 D9及0151 D5修订；两扇负控制仍因锁止、把手或关节限位等检查未通过。没有将受碰撞冲开至超过85°的异常轨迹计为成功。维护入口另对3扇做独立及同批一致性检查，状态及失败检查项相同，完整关节轨迹差异小于0.001°。场景保真、来源计数、数值和锁舌回归共41项通过。[14项对照](../datasets/auto_open/vlnverse/mechanism_direct_source_scene_controls_20261111/progress.json)、[维护入口与批内隔离等价检查](../datasets/auto_open/vlnverse/mechanism_direct_source_main_regression_20261111/regression_equivalence.json)。

当前已在GPU1／GPU2启动新的1,222扇全量验收。保持v5规则：固有开向的世界开角首次到85°立即完成，并保留截止该帧的数值、固定锚定、锁舌、把手和限位检查；没有末段85°保持或稳定要求。当前测试环境原点为(-1160,-240,0)m，每扇门均沿用自己的源世界门轴和几何。候选清单及USD哈希已冻结，旧缓存结果不复用；汇总要求原场景引用、全部源层哈希及测试原点均匹配。[当前权威物理进度](../datasets/auto_open/vlnverse/mechanism_original_scene_physics_1222_20261111/physics/summary.json)、[冻结输入及哈希](../datasets/auto_open/vlnverse/mechanism_original_scene_physics_1222_20261111/input_audit.json)。

此前164扇接触诊断因场景表示不一致已停止扩测，已完成数据保留作历史证据；后续原因及碰撞代理图以原场景验收为准。[停止范围与原因](../datasets/auto_open/vlnverse/mechanism_remaining_contacts_20261111/superseded_geometry_representation_stop.json)。现有运行资产安装审计仍为1,222/1,222通过：这证明分面、安装位置及碰撞后端的传递一致，不替代正在重做的原场景物理验收。[当前资产安装审计](../datasets/auto_open/vlnverse/mechanism_runtime_readiness_20261111/runtime_catalog_geometry_audit_translated_environment.json)。

0229 D41在直接原场景测试中仍约1.288°受门框限制。只读全角度测量表明，需在当前横向11.122mm基础上再增加每侧48.462mm，累计59.584mm；该幅度显著超过此前约10～23.5mm的授权方案。用户于2026-11-11明确回复“不接受，保留当前几何并作为困难项汇报”。因此不实施额外扩框，冻结当前几何并保留在1,222扇集合中，不授予通过；两页真实相交高度的水平截面对照作为困难证据。其他门继续验收。[两页扩框方案宋体PDF](../datasets/auto_open/vlnverse/mechanism_candidates_unit_mesh_coordinates_20261111/extended_frame_gap_readonly_survey/extended_gap_proposal_songti.pdf)。

## 缓存三角面阶段总览（历史记录，非当前原场景验收）

用户明确接受厘米级扩框。按统一测量规则调整门框间隙；当前算法累计每轴每侧参数上限24mm，这只是本轮实现上限，不是不可适配的判据。门板、门轴、把手及外部物件不随之移动，不写逐门运行分支。

统一网格坐标基线全量1,222扇结束：1,038通过、180未通过、4数值异常。随后通用间隙修订按唯一门合并，缓存三角面阶段通过为 **1,056扇**，**166扇未通过**，没有把门本体对照或平移诊断计入成功。剩余160扇有同版本门本体通过及原场景三维相交证据，1扇定位到实际场景物体接触，4扇为场景加入后数值异常，1扇为门本体未达到目标。相交证据不单独证明唯一失败根因。[逐门台账](../datasets/auto_open/vlnverse/mechanism_candidates_unit_mesh_coordinates_20261111/current_door_evidence.json)。

全量运行坐标(-1160,-240,0)m冻结版复核已完成1,222/1,222：1,047通过、171未通过、4数值异常。后续7扇及0236 D9的新间隙不在该冻结版中，使用各自同版本复核记录，不将不同版本直接混加。运行资产版本另按“正式近原点通过且同版本运行坐标通过”统一选择，避免旧成功副本遮住运行坐标失败。[版本配对清单](../datasets/auto_open/vlnverse/mechanism_runtime_readiness_20261111/readiness.json)。

最新修复：0236 D9实测接触自身门框SM_Door_1081，增加每侧横向1.278mm／竖向0.994mm后，完整场景近原点、运行坐标及门本体三项均通过。0151 D5旧副本运行坐标峰值约84.995°，实测触及自身门框；增加横向1.543mm／竖向0.228mm后也在三项测试全部通过。0151原近原点已通过，因此此修订不额外增加唯一门通过数。[0236修订](../datasets/auto_open/vlnverse/mechanism_candidates_margin_clearance_round3_20261111/normalized/summary.json)、[0151修订](../datasets/auto_open/vlnverse/mechanism_candidates_margin_clearance_round4_20261111/normalized/summary.json)。

0229 D41原闭门状态存在多处板框穿插。按同一几何规则，先增加横向11.122mm／竖向10.325mm初始间隙，完整场景及门本体均恢复为有效有限轨迹，但仍约在1.288°被门框限制，继续修复。该候选只证明消除了初始穿插相关数值异常，不证明全开角无碰撞，也未计成功。[初始间隙候选与测量边界](../datasets/auto_open/vlnverse/mechanism_candidates_initial_clearance_20261111/normalized/summary.json)。

0036 D5同版本运行坐标孤立复测仍数值异常。进一步保留全部三角面、改为按原源Mesh分组静态场景的诊断后达到85.023°；两个原成功控制仍通过，两扇原失败负控制仍因锁止／限位等检查失败，没有将撞开超过85°或限位的异常轨迹计成功。该诊断说明场景碰撞网格打包方式影响求解，尚未作为正式通过数或默认运行资产发布依据；需继续验证与实际导入场景的一致性。[六例同源对照证据](../datasets/auto_open/vlnverse/mechanism_scene_partition_diagnostic_20261111/contrast_summary.json)、[六页宋体曲线](../datasets/auto_open/vlnverse/mechanism_scene_partition_diagnostic_20261111/original_mesh_partition_comparison_songti.pdf)。

剩余164扇“同版本门本体通过、完整场景未通过且尚无实际接触记录”的门，已在GPU1／GPU2启动逐门非侵入接触读数，覆盖门板及把手，按静态物体过滤器追溯原网格，不把CAD相交直接当成唯一根因。[接触复核进度](../datasets/auto_open/vlnverse/mechanism_remaining_contacts_20261111/summary.json)、[逐门源对象与法向力](../datasets/auto_open/vlnverse/mechanism_remaining_contacts_20261111/source_map_summary.json)。

已交付当前160扇有原场景三维相交证据的完整俯视图，160页，嵌入宋体字体；图中标明实际姿态、相交点和原物体路径，不能将其当作160扇均已证明唯一失败原因。[160页碰撞体俯视宋体PDF](../datasets/auto_open/vlnverse/mechanism_candidates_unit_mesh_coordinates_20261111/selected_triangle_review/all_external_actual_colliders_songti.pdf)、[当前门框接触宋体图](../datasets/auto_open/vlnverse/mechanism_candidates_unit_mesh_coordinates_20261111/selected_triangle_review/frame_only_actual_colliders_songti.pdf)。

批测缓存设置限制在每个工作进程独立配置副本中；共享配置字节及两类缓存目录均保持不变，控制门首次通过帧与全部轨迹相同。没有将缓存禁用写进其他任务的共享偏好设置。所有本节生成资产、图和PDF均位于本仓库Git忽略目录。

## 固定场景预处理（2026-11-10，用户明确确认）

保留已有的固定场景修正：0100 的酒具／厨具三个组件、0198 的一个柜体网格在派生场景中禁用，0024 保留灯光修正。这是统一的场景前处理，**不提供原始／修正场景的运行选择**。已撤掉本轮新增的 `scene_geometry_policy` 及其绕过分支；开门场景导入、机器人碰撞几何和物理验收碰撞缓存生成均固定调用同一修正函数，其他任务中的修正没有删除。下载原件仅供来源追溯。

已复核这两处物件修正涉及的 15 扇任务门，当前门周围碰撞缓存中均不包含被禁用组件，因此这些固定修正不会改变本轮已有机构探针的碰撞三角面，也无需因此重启未受影响的批次。[逐门核对记录](../datasets/auto_open/vlnverse/mechanism_candidates_1222_20261110_fixed_base/mandatory_scene_corrections_audit.json)。缓存生成的回归同时验证统一修正确实生效、原下载文件保持不变。

## 验收规则 v5（2026-11-10确定，本轮继续沿用）

用户明确修改：删除“最后 2 秒始终至少 85°”和“末段速度／波动稳定”两项。现在按固有开向的**实际世界开角首次达到 85°即完成该门测试**，不等待保持；成功之后的回弹、振荡或批内其他门后续错误不改变该门已完成的结果。数值有效性、固定锚定、关节限位及把手／锁舌检查保留，检查范围截止该门首次达标帧。参考协议升为 v5，旧协议结果不复用，不重新包装旧计数。

已按用户要求在 GPU1、GPU2 启动 **1,222 扇全量重测**，使用固定基座派生资产和原场景碰撞体，所有门使用相同规则。此前的停止要求已被本次明确的“开始全量重测”指令更新。[实时汇总](../datasets/auto_open/vlnverse/mechanism_candidates_1222_20261110_fixed_base/physics_reach85_v5/summary.json)、[规则及代码哈希](../datasets/auto_open/vlnverse/mechanism_candidates_1222_20261110_fixed_base/physics_reach85_v5/acceptance_rule.json)。首次达标／随后回转、单帧达到阈值、达标后出现无效值、低于阈值及锚定错误等相关回归共 **16 项通过**。这次验收规则修改没有改变施力或机器人开门流程；后续经授权的小间隙修订另节记录，原始资产文件始终不改。

## 历史：缓存场景阶段的进度与运行核查（上一版累计1,042，非本轮通过数）

基线全量及中断补测已结束：1,222 扇均已产生结果，718 扇通过。219 扇门框相交项又按同一几何规则测量起步间隙：114 扇可消除所测 0～10° 起步角度的相交，78 扇起步无相交、27 扇无法靠测量上限内的小间隙解决。114 扇派生副本已生成，实际每侧间隙参数 0.356～3.403mm，门板、门轴、把手及外部场景保持不动，几何／关节属性审计 114/114 通过；带完整场景重测后仅 5 扇达到全部验收条件。几何相交消除不等于物理通过，其余 109 扇不擅自计成功或提升为当前运行资产。

上一版批测按唯一门合并后 **1,042 扇通过**（718 基线＋首批 5 扇间隙修复＋全角度毫米级 4 扇＋厘米级 290 扇＋上下沿间隙 17 扇＋把手／门框间隙 1 扇＋坐标归一化 2 扇＋固定安装附件归属与框体间隙 5 扇）；该版剩余 180 扇：135 扇未达到 85°，39 扇限位／锁止阶段异常，5 扇数值异常，1 扇把手／锁舌响应异常。因随后确认大坐标批测位置会影响结果，已另起全量局部原点复核；两轮数字不混加，1,042 是上一版累计记录，不是新布局的完成数。没有将诊断对照、瞬间越过关节限位或未按压的中断轨迹计成功。[逐门有效结果及修订来源](../datasets/auto_open/vlnverse/mechanism_candidates_1222_20261110_fixed_base/current_adaptation_progress.json)。统计同时校验候选 USD、场景缓存哈希和 v5 协议，不重复累加同一扇门的不同版本。[4 项版本计数／诊断排除回归](../datasets/auto_open/vlnverse/mechanism_candidates_1222_20261110_fixed_base/adaptation_accounting_regression.log)。

对失败项快照的 493 扇已完成原三角面复核：378 扇检出门板／附件与门框相交，14 扇检出把手与门框相交，142 扇检出与外部原物体相交；类别重叠。115 扇在模拟开始前的原始闭门姿态就与外部场景相交。7 扇在所测姿态下没有检出相交，需要继续查碰撞近似／动力学，不能宣称无接触或无法操作。[逐门源路径、三维交点、实际姿态与验证边界](../datasets/auto_open/vlnverse/mechanism_candidates_1222_20261110_fixed_base/physics_reach85_v5/actual_triangle_review/summary.json)、[142 页外部碰撞俯视宋体 PDF](../datasets/auto_open/vlnverse/mechanism_candidates_1222_20261110_fixed_base/physics_reach85_v5/actual_triangle_review/all_external_actual_colliders_songti.pdf)。PDF 是该证据快照的覆盖范围，不表示 142 扇均已证明唯一失败根因。

扩框前的统一对照保留完整门与门框，只去掉周边场景，覆盖当时剩余 499 扇，以区分门本体与外部影响。对照不作为完整场景验收通过。已有例子：0003 D1、0004 D3 在完整门框／无外部场景条件下达到 85°，原闭门姿态分别与 `wall_0006/Section21`、`wall_0024/Section50/Section51` 相交；0004 D4 无外部场景仍停在约 23.2°，且检出 `SM_Door_0615` 与门框 `SM_Door_0613` 相交，不能归为纯外部限制。提高 SDF 分辨率的三例对照未解决问题，未采用为通用修复；硬锁止诊断未产生完整模拟步，已停止，不改变当前生产协议。

此前 499 扇无周边场景对照已全部结束：117 扇通过，其中 82 扇已有闭门外部相交证据、25 扇在模拟姿态中检出外部相交、10 扇尚未定位具体接触对象。354 扇无周边场景仍未通过且有门框相交证据，27 扇无周边场景仍未通过、接触／动力学原因还待定位，1 扇数值异常。这不是额外 117 扇完整场景成功；跨修订的几何见证在清单中显式标出，未补齐同版证据前不列为最终例外放行。[上一版剩余 180 扇逐门原因、源对象、对照及边界 JSON](../datasets/auto_open/vlnverse/mechanism_candidates_1222_20261110_fixed_base/remaining_door_evidence.json)、[CSV 审阅表](../datasets/auto_open/vlnverse/mechanism_candidates_1222_20261110_fixed_base/remaining_door_evidence.csv)。

运行入口已删除旧 39 扇默认目录、可选 `--vlnverse_native_geometry` 开关和两扇试点绑定回退，两个维护启动脚本的旧开关也已移除。VLNVerse 必须加载派生候选的分面和安装位置；场景修正始终强制保留。当前发布清单只提升 324 扇实测通过的派生资产，其余沿用基线，不提升未验证收益的修订：[当前 1,222 扇资产清单](../datasets/auto_open/vlnverse/mechanism_candidates_current_20261110/summary.json)、[运行目录](../datasets/auto_open/vlnverse/mechanism_candidates_current_20261110/runtime_doorways.json)。目录不含机器人出生点，也不将未通过门剔出任务范围。

运行实测发现并修正了环境原点错误：安装器曾用父节点的完整世界变换求逆，把环境原点一并抵消，导致网格偏离实际关节。现固定使用相对门根节点的父变换；平移约 1km 并旋转 37° 的环境中，对基线 1,222 扇逐一核对几何、两侧把手及正向下压轴，全部通过。[全量非零原点审计](../datasets/auto_open/vlnverse/mechanism_candidates_1222_20261110_fixed_base/runtime_catalog_geometry_audit_translated_environment.json)、[平移／旋转回归](../datasets/auto_open/vlnverse/mechanism_candidates_1222_20261110_fixed_base/environment_origin_regression.log)。此前仅在原点做的离线审计不能证明这项运行要求。

穿门直线上无合格终点时，原入口会在初始化就报错；现在保存“原横向直线没有合格终点”这一结果，允许既定开门流程运行，真正进入穿门阶段时再报告失败码 33，不发明其他路线或放行不合格终点。可缩短时仍只缩短前进目标并联动停车阈值。另已清理遗留的各阶段房间碰撞放行钩子及未使用的退让／两段路线函数，遵守此前明确撤销流程策略修改的要求。

VLNVerse 和独立 Doorman 分别通过维护入口完成初始化、进入原 `APPROACH_HANDLE` 并运行 1 步，均正常生成结果；最大步数故意设为 1，因此 **0/1 完整任务成功是预期，不是开门成功证据**。没有修改原 Doorman 随机采样分布、抓取／插入策略或穿门横向选择。[VLNVerse 一步接通日志](../datasets/auto_open/vlnverse/mechanism_candidates_1222_20261110_fixed_base/runtime_initialization_smoke_connected.log)、[独立 Doorman 一步回归](../datasets/auto_open/vlnverse/mechanism_candidates_1222_20261110_fixed_base/doorman_initialization_regression.log)、[93 项接通及边界回归](../datasets/auto_open/vlnverse/mechanism_candidates_1222_20261110_fixed_base/runtime_connection_regression.log)。上一发布目录的非零平移／旋转环境审计为 1,222/1,222 通过。默认入口的目录现包含 324 扇验证通过的派生修复；新目录已重建，全量非零平移／旋转安装审计再次 1,222/1,222 通过。完整运行环境的多门／双侧覆盖、剩余问题修复与新布局全量复核及最终逐门例外结论仍未完成。

## 历史：全角度间隙与遗漏修复（三批缓存场景复测）

此前只从“实际轨迹检出三角面相交”的门中测量 0～10° 间隙，会漏掉物理预测接触提前制动、尚未真的穿过三角面的门，也会漏掉后续角度才出现的干涉。现在对 382 扇未通过门本体对照的修订统一测量 0～85° 离散角度。原开向仍保留；13 扇代表资产的双向原三角面检查也没有提供改向依据。

只读测量全部完成：10 扇存在不超过 5mm 的宽度间隙方案，342 扇在该统一方案下需要每侧约 6.35～23.49mm（中位数 16.26mm），29 扇在 50mm 的只读搜索范围内仍未解决，1 扇所测角度没有检出门框相交。50mm 只是诊断搜索上限，不是获准改动；离散角度、均匀宽度扩框也不是所有可能改法的下界，不能据此称源门物理无解。[382 扇测量、原始相交对象与源哈希](../datasets/auto_open/vlnverse/mechanism_candidates_1222_20261110_fixed_base/full_angle_gap_survey/summary.json)。

10 扇毫米级派生修订已生成并审计，原门板、门轴、把手不动。完整场景复测 4 扇通过：0063 D1、0072 D3、0180 D3、0243 D8；这是同一规则的测量结果，没有逐门运行分支。其余 6 扇不提升为当前运行修订：5 扇在同版几何中检出把手与门框相交，另一扇 0243 D10 尚未检出相交、仍需查碰撞表示及数值响应。[10 扇复测结果](../datasets/auto_open/vlnverse/mechanism_candidates_full_angle_small_gap_20261110/physics_reach85_v5/summary.json)、[6 扇同版实际姿态证据](../datasets/auto_open/vlnverse/mechanism_candidates_full_angle_small_gap_20261110/actual_triangle_review/summary.json)。后续把手按压序列的间隙测量记录在该修订目录；获扩框授权后，另生成 5 扇只改框体的修订并复测。

用户已明确回复“接受厘米级扩框”。据此对测量支持的 342 扇生成独立修订，每侧参数约 6.35～23.49mm，上限限定为 24mm；不采用 50mm 诊断搜索上限。门板、门轴、开向、把手及周边场景保持不动。修订须先通过安装几何审计，再在 GPU1、GPU2 完整场景复测，未通过版本不发布。[3 页宋体原框／方案对照](../datasets/auto_open/vlnverse/mechanism_candidates_1222_20261110_fixed_base/full_angle_gap_survey/gap_survey_typical_cases_songti.pdf)分别展示毫米级、典型 16.26mm 和较大 23.49mm 方案，在 0°、45°、85° 下保持同一原门板／门轴；红叉是真实截面线相交，绿色方案仅用于审阅。342 扇已完成完整场景复测，290 扇通过，51 扇未通过、1 扇数值异常。只发布其中 290 扇通过的修订。

本批 342/342 已生成并通过安装几何审计；逐门断言非门框几何位移为零、关节属性不变。GPU1、GPU2 各分配 171 扇、每卡 2 个工作进程，已完成完整场景 v5 复测（实际世界开角首次达到 85°即成功）。[本批审计](../datasets/auto_open/vlnverse/mechanism_candidates_full_angle_cm_gap_20261110/candidate_installation_geometry_audit.json)、[复测进度](../datasets/auto_open/vlnverse/mechanism_candidates_full_angle_cm_gap_20261110/physics_reach85_v5/summary.json)。

对宽度扩框仍有相交的 29 扇，统一增加上下沿间隙的只读测量，宽度与高度各自参数均限制在每侧 24mm。23 扇有采样几何清除方案，生成后安装审计 23/23 通过；完整场景 17 扇通过、6 扇未通过。5 扇把手／框体间隙修订安装审计 5/5 通过，完整场景 1 扇通过、1 扇未通过、3 扇数值异常；未把数值中断当作物理无解。所有修订都保持非门框几何世界位置和关节属性不变，没有更改机器人策略。[上下沿间隙复测](../datasets/auto_open/vlnverse/mechanism_candidates_two_axis_frame_gap_20261110/physics_reach85_v5/summary.json)、[把手／框体间隙复测](../datasets/auto_open/vlnverse/mechanism_candidates_handle_frame_gap_20261110/physics_reach85_v5/summary.json)。

上述 29 扇中另有 6 扇在宽度／高度各 24mm 的只读方案下仍相交：0214 D13/D18/D19/D20/D21 为靠近门轴的小附件与框体相交，0229 D41 为上部随门附件与框体相交。现保留原版本，继续检查部件归属、安装几何与碰撞表示，不直接扩大间隙、屏蔽碰撞或特例放行。[6 页宋体局部水平／竖直截面 PDF](../datasets/auto_open/vlnverse/mechanism_candidates_1222_20261110_fixed_base/two_axis_frame_gap_survey/unresolved_frame_geometry_songti.pdf)逐门显示原框、24mm 诊断方案、相交源网格和三维交点。此处“6 扇”是几何测量未清除项，与上段“23 扇中物理未通过的 6 扇”为不同集合。

厘米级失败项的同版实际姿态三角面复核已覆盖 51 扇；数值失效轨迹不用于碰撞根因结论。52 扇同版无周边场景对照已结束：37 扇通过、14 扇未通过、1 扇数值异常；另外 10 扇后续修订对照也已结束：7 扇通过、3 扇未通过。结果仅用于区分机构本体与外部场景影响，绝不计为完整场景成功。[同版碰撞证据](../datasets/auto_open/vlnverse/mechanism_candidates_full_angle_cm_gap_20261110/actual_triangle_review/summary.json)、[52 扇对照进度](../datasets/auto_open/vlnverse/mechanism_candidates_full_angle_cm_gap_20261110/intrinsic_review/physics_without_scene/summary.json)、[10 扇对照进度](../datasets/auto_open/vlnverse/mechanism_post_gap_intrinsic_review_20261111/physics_without_scene/summary.json)。

上一版剩余 180 扇证据清单已更新：118 扇闭门几何与场景相交且同版门本体对照通过，37 扇实际模拟姿态检出外部相交且门本体对照通过；3 扇只在理想开门扫描中定位到潜在外部物体，3 扇仍仅有接近地面的源表面距离证据。另有 4 扇本体对照未通过且有框体相交见证、14 扇本体接触／动力学待定位、1 扇本体数值异常。169 扇有同版实际模拟姿态证据；14 扇补充原闭门／理想扫描证据均检查候选及场景缓存哈希。旧版见证、数值轨迹和理想扫描均单独标明，不能冒充实际接触根因。此清单仍需结合局部原点复核更新。

SDF／贴合凸分解的 13 扇对照已完成：没有恢复任何原失败门的完整场景成功，原通过的两扇回归仍通过；不同表示对部分峰值角度有影响，但不足以作为通用替换依据，当前运行继续使用既有表示。对照资产明确标记为诊断，加载器和汇总器均拒绝将其安装／计为正常验收，相关 14 项回归通过。[对照结果](../datasets/auto_open/vlnverse/collision_backend_comparison_20261110/physics_with_scene/summary.json)、[诊断隔离回归](../datasets/auto_open/vlnverse/collision_backend_comparison_20261110/diagnostic_isolation_tests.log)。机器人流程、出生随机分布、靠近路线与穿门横向规则不变。

## 固定安装附件与坐标修订（2026-11-11）

对剩余本体项及两扇已通过对照共 28 扇做世界表面保持不变的坐标归一化诊断：将网格仿射变换烘焙进刚体局部点与法向，保留多边形拓扑、UV 和关节；最大世界顶点误差约 0.00012mm。4 扇通过，其中两扇为原通过对照，新增 0117 D9、0151 D5。两扇新增及两扇对照另生成正式候选，分面原始检查点同步按同一仿射映射转换并保留不可变父来源；安装审计 4/4、完整场景复测 4/4 通过。没有修改运行时规则或碰撞后端。[正式候选及审计](../datasets/auto_open/vlnverse/mechanism_candidates_normalized_coordinates_20261111/summary.json)。

5 扇 0214 门的 3 个小件均满足同一几何判据：小件完全位于主门板的门轴侧边界之外、与主门板表面距离超过 5mm、处于门轴附近且与静止门框相交。先更正为静止框体的安装附件，保持每个网格及世界位置不动；只改归属时仍约停在 10.7°，未据此宣称通过。随后按同一完整按压／开门扫描测量，增加每侧宽度 19.231mm、上下沿 0.247mm 的已授权框体间隙，5/5 安装审计与完整场景验收通过。没有关闭任何碰撞或按门编号写分支。[两页宋体归属／间隙对照](../datasets/auto_open/vlnverse/mechanism_candidates_hinge_mount_clearance_20261111/mount_ownership_and_clearance_songti.pdf)、[5 扇物理结果](../datasets/auto_open/vlnverse/mechanism_candidates_hinge_mount_clearance_20261111/physics_reach85_v5/summary.json)。先前六页未解决图中，0214 的五扇现已修复；0229 D41 仍待核查。

为外部对象待确认或跨版本见证的 14 扇补做当前源三角面检查，并生成 [14 页宋体外部对象俯视 PDF](../datasets/auto_open/vlnverse/mechanism_candidates_1222_20261110_fixed_base/unlocated_external_survey/external_object_evidence_songti.pdf)。图内明确区分原闭门相交、理想开门扫描相交和仅有最近点对。0232 六扇为原门槛／地板网格，0008 为壁灯，0010 为花卉物体，0173 为墙体；其中理想扫描项不能当作实际模拟接触。0034 D4、0011 D6、0172 D12 理想扫描未检出外部三角面相交，最近为地板表面约 9mm，不能将它们简单归为源地面阻挡。

## 批测坐标与数值前缀修复（2026-11-11，保持85°验收标准）

对同一资产、相同场景缓存、相同驱动做近原点／整体平移700m的对照：0011 D6、0172 D12 在近原点达到85°，远坐标分别约停在0.048°、0.129°；两扇原通过控制在两处均通过。两次候选及场景哈希一致，因此前两例不支持“真实外部障碍”的结论。[逐门对照数据](../datasets/auto_open/vlnverse/contact_margin_floor_review_20261111/origin_translation_contrast.json)。统一1mm接触裕度的诊断没有提供通用修复依据，未应用到运行资产。

批测现在统一使用局部原点，通过碰撞组隔离所有实验，隔离版本升为4。阻挡物负对照在与未阻挡副本共用原点时只限制自身约7.10°，未阻挡副本达到85°，确认没有漏掉碰撞或相互串扰。另修正数值有效性：共享物理场景中任何门发散后，其余尚未完成的结果必须拆组重测；在发散前已首次达到85°且前缀有效的结果仍保留。原始姿态文件新增完整关节历史和各实验原点，后续碰撞复核直接读取原点，旧数据保留100m网格回退以解释历史证据。此改动只涉及验收工具，没有修改机器人、源几何、开向或85°标准。[碰撞隔离正负对照](../datasets/auto_open/vlnverse/local_origin_probe_validation_20261111/physics/summary.json)、[27项数值／计数回归](../datasets/auto_open/vlnverse/contact_margin_floor_review_20261111/numerical_prefix_tests.log)。

新一轮完整1,222扇已在GPU1、GPU2启动，各卡2个工作进程；候选仍取已有派生资产，场景修正保持强制。新布局结果单独存放于 [局部原点全量复核进度](../datasets/auto_open/vlnverse/mechanism_reference_local_origins_20261111/physics_reach85_v5/summary.json)，不与上一版1,042扇混加。目标尚未完成。

## 历史：统一网格坐标修订与运行核查（缓存场景阶段）

局部原点的未统一坐标基准已测完：1,041 扇通过、175 扇未通过、6 扇数值异常。这与旧100m网格批次的1,042扇是两轮独立结果，不能混加。后续确认，运行环境本身仍使用既有seed固定坐标格，seed0的环境原点约为(-1160,-240,0)m，因此仅把探针移到局部原点不足以保证当前运行坐标下的表现。

保持现有seed映射、机器人站位分布、源世界表面和驱动不变，对3扇问题门及2扇通过控制做坐标表示对照：原网格的0011 D6、0172 D12在700m处分别仅约0.048°、0.129°；重写局部网格坐标后，全部5扇在原点及700m均通过。0034 D4的近原点数值异常也在此对照中恢复。每种表示均保留原UV、拓扑、门轴和把手关节，不移动原场景物体、不更改固有开向；对照是诊断，尚未作为任务门数计入。[15项近／远坐标对照](../datasets/auto_open/vlnverse/external_coordinate_normalization_review_20261111/contrast_summary.json)、[宋体开角曲线对照](../datasets/auto_open/vlnverse/external_coordinate_normalization_review_20261111/coordinate_representation_comparison_songti.pdf)。结论是网格局部变换与碰撞计算组合存在坐标敏感性；并非将地板约9mm的源表面距离直接认作物理阻挡。

据此，对全部1,222扇按同一算法生成正式统一坐标候选：将仿射变换烘焙进刚体局部顶点及法向，保持世界表面误差不超过1µm；实际全量最大误差约0.00013mm。所有原始分面在转换前独立核验完整覆盖，再保存各刚体的紧凑分面检查点及不可变原始面映射；未丢面、未合并把手／竖向底座。少量历史扩框副本的变换元数据仍记录扩框前值，仅在能被已有授权扩框仿射精确解释时接纳实际USD，并在派生元数据中记录该解释；不修改父USD。[全量候选](../datasets/auto_open/vlnverse/mechanism_candidates_unit_mesh_coordinates_20261111/summary.json)、[世界表面保持审计](../datasets/auto_open/vlnverse/mechanism_candidates_unit_mesh_coordinates_20261111/geometry_preservation_audit.json)。

全量目录已重建，并在非零平移／旋转环境中完成1,222/1,222安装审计，包括两侧把手及下压轴。修订版完整原场景物理验收已在GPU1、GPU2启动；仍是首次达到85°即完成，保留原数值／限位／锁止检查，未修改机器人策略。[安装审计](../datasets/auto_open/vlnverse/mechanism_candidates_unit_mesh_coordinates_20261111/runtime_catalog_geometry_audit_translated_environment.json)、[最新修订版验收进度](../datasets/auto_open/vlnverse/mechanism_candidates_unit_mesh_coordinates_20261111/physics_reach85_v5/summary.json)。正式运行目录尚未整体切换到这批未完成物理验收的资产。

维护入口的三种资产（基线、已验证坐标修订、固定附件归属修订）各测推／拉，6/6完成初始化并进入原APPROACH_HANDLE首步。记录核对3/3成对通过：同一门的关节属性、原生CAD映射、固有开向在两种任务中完全一致，机器狗的初始站位处于相反侧。穿门横向目标差异只在1mm内的世界坐标舍入范围，没有横向搜索。最大步数刻意设1，因此0/1完整机器人任务成功不作为机构失败，也不被包装为机器人开门成功。[6项运行检查](../datasets/auto_open/vlnverse/runtime_multidoor_both_sides_20261111/summary.json)、[双侧记录审计](../datasets/auto_open/vlnverse/runtime_multidoor_both_sides_20261111/both_sides_provenance_audit.json)。

针对仍未通过的本体项，另做21扇统一坐标／贴合凸分解诊断：7扇通过（含2扇原通过控制）、13扇未通过、1扇数值异常，较原表示恢复5扇；这些资产保持诊断隔离，未采用为全局运行碰撞后端。部分网格出现GPU兼容烘焙回退CPU的告警，后续须继续核对几何代理、性能及源表面接触，不把诊断通过直接当作最终解决。[诊断数据](../datasets/auto_open/vlnverse/normalized_convex_collision_review_20261111/physics_reach85_v5/summary.json)。

碰撞点绘图已增加独立三角面交线验证：FCL的contact.pos可能落在静止长三角面的参考端点，而不是两面的真实交线上。0229 D41的20项三角对已逐对确认相交，并重算真实交点；后续报告使用FCL面索引定位、再计算三角面交线，不再把其近似参考点直接画成精确交点。旧图保留为历史快照，不能依赖旧标记的高度单独认定是上框／下框阻挡。[三角对核对](../datasets/auto_open/vlnverse/mechanism_candidates_1222_20261110_fixed_base/two_axis_frame_gap_survey/verified_triangle_inspection.json)、[4项独立几何回归](../datasets/auto_open/vlnverse/mechanism_candidates_unit_mesh_coordinates_20261111/triangle_witness_tests.log)。

生成候选及初始化快照期间出现空间不足。已仅将本任务结束的坐标诊断USD和已撤销的整底座候选USD无损压缩归档，逐文件SHA校验，释放约4.6GiB；原始场景、正式候选、当前物理上下文和其他任务未处理。两个归档目录各有USD_ARCHIVE.json及恢复命令。296份已写出验收记录及被引用NPZ均经完整性检查保留，批次由这些有效结果续跑，未将写入失败计成物理失败。新修订验收仍在进行，目标未完成。

### 磁盘中断恢复与进程级缓存限制（2026-11-11）

第二次磁盘中断后核验456份逐门JSON及它们引用的57份NPZ：全部可读取，NPZ逐成员CRC正常。另有一份未被结果引用的中断轨迹损坏，不计验收、不影响403扇已通过记录；相应未完成批次仍需重新执行。[完整性审计](../datasets/auto_open/vlnverse/cache_persistence_review_20261111/result_integrity_audit.json)。

共享Kit派生缓存已达到约106GB。针对本任务一次性物理探针，加入仅作用于其进程的 `/UJITSO/datastore/allowLocalDataStore=false`，避免继续持久化烘焙网格；不删除共享缓存、不写全局持久设置、不改变SDF分辨率、碰撞几何或驱动。单门对照在关闭缓存前后逐帧门轴角度完全一致，均第1278帧首次达85°，全部检查一致，观察期间共享缓存大小及文件时间戳均未改变。[缓存对照证据](../datasets/auto_open/vlnverse/cache_persistence_review_20261111/comparison.json)。该证据只覆盖单门对照；全量续测需继续监控磁盘与完成数。GPU1、GPU2已从456份有效结果续跑。

本次恢复后已新增168份逐门结果，共享派生缓存仍无增长。另将本任务已被替代的20261109_v2候选USD无损归档，先写入并逐文件核验磁盘归档，再移除冗余散文件，共释放3.78GB，目录内保留SHA清单与恢复命令；原始资产、当前候选及其他任务数据均保留。

已对恢复前53扇未通过项完成真实三角面交点复核：15扇同时检出门框和周边场景相交、33扇仅检出周边场景相交、2扇仅检出门框相交、3扇在所采样姿态未检出相交。这是证据快照，尚未覆盖恢复后新增失败项；相交不单独证明唯一失败根因。[48页外部物体相交俯视图](../datasets/auto_open/vlnverse/mechanism_candidates_unit_mesh_coordinates_20261111/actual_triangle_review/all_external_actual_colliders_songti.pdf)、[2页门框相交俯视图](../datasets/auto_open/vlnverse/mechanism_candidates_unit_mesh_coordinates_20261111/actual_triangle_review/frame_only_actual_colliders_songti.pdf)、[PDF覆盖范围与SHA](../datasets/auto_open/vlnverse/mechanism_candidates_unit_mesh_coordinates_20261111/actual_triangle_review/pdf_delivery_manifest.json)。两份PDF已检查页数、嵌入宋体及首页中文渲染。

对其中5扇没有所测外部交点的门，以相同候选做完整场景／仅门本体的动力学对照：0193 D10仅门本体通过85°、完整场景约70.33°，确认场景影响但尚不能据此命名唯一阻挡物；0068 D1、D4两种条件均分别停在约84.19°、83.77°，应继续查门本体接触；0072 D6均约1.26°且存在附件与框体交点；0036 D5完整场景把手未压下，仅门本体虽达到85°，却出现提前解锁及把手越限，仍不能计通过。[逐门对照结果及失败检查](../datasets/auto_open/vlnverse/mechanism_candidates_unit_mesh_coordinates_20261111/residual_intrinsic_controls/comparison.json)。没有将这些诊断控制计入544扇正式通过数。

### 加密角度间隙修订与运行坐标压力对照

对原始姿态已检出门框相交、门本体控制仍失败、或运行坐标控制失败的门，统一将门扫角加密到0.25°，同时覆盖闭门时把手-15°至50°的范围；不修改实际驱动。累计宽度／高度每侧扩框参数各不超过24mm，已用参数从可用上限扣除，避免多轮修订累加越界。源候选、USD哈希及测量版本绑定，测过且版本未变的证据复用。[加密测量](../datasets/auto_open/vlnverse/mechanism_candidates_unit_mesh_coordinates_20261111/dense_frame_gap_survey/summary.json)。

已生成12扇修订并完成完整场景复测：5扇恢复通过，7扇仍未通过。恢复的是0036 D5、0072 D6、0098 D8、0068 D1／D4；全部通过固定基座、限位、锁止、把手、锁舌及世界开角检查，不按编号放行。0072 D6本轮附加宽度每侧约0.462mm、高度每侧约0.226mm；0068 D1的源几何相交出现在约84.75°至85°，原实际停角约84.19°，因此稀疏姿态复核未检出交点不能证明无接触。门框改变后再次烘焙局部坐标，世界表面与授权扩框结果差异低于1µm，其余几何和关节保持不变。[12扇复测](../datasets/auto_open/vlnverse/mechanism_candidates_dense_clearance_20261111/normalized/physics_reach85_v5/summary.json)、[5页宋体修复前后碰撞图及开角曲线](../datasets/auto_open/vlnverse/mechanism_candidates_dense_clearance_20261111/normalized/dense_clearance_recoveries_songti.pdf)。该修订尚未整体提升运行默认资产；有效计数按唯一门合并。[最新有效计数](../datasets/auto_open/vlnverse/mechanism_candidates_unit_mesh_coordinates_20261111/current_verified_progress.json)。

新增物理探针专用坐标压力参数，未改运行环境的seed映射／机器人随机站位。在既有seed0运行坐标约(-1160,-240,0)m对5扇控制门复测，隔离数值污染后4扇通过、0034 D4发生门轴／把手越限。进一步对照：保留门框、移除周边场景时仍有把手越限；关闭门框接触后，无论是否保留周边场景，全部机构检查均满足且达85°。这支持继续查门框／碰撞表示对机构的影响，不能通过运行时禁用碰撞修复，也不能称坐标归一化已解决所有运行位置问题。[运行坐标压力对照](../datasets/auto_open/vlnverse/mechanism_candidates_unit_mesh_coordinates_20261111/canonical_origin_stress_controls/summary.json)、[门框及场景控制](../datasets/auto_open/vlnverse/mechanism_candidates_unit_mesh_coordinates_20261111/canonical_residual_controls/comparison.json)。另一种凸分解表示仅作诊断，5扇为3通过、1未通过、1数值异常，并有CPU烘焙回退告警，未采用为运行后端。坐标压力对照与去碰撞控制均不计完整场景验收通过；22项探针回归和9项版本／诊断计数回归通过。

在已测结果快照中选择147扇仍未通过的门，批量启动同版本、同关节／驱动、保留完整门本体但移除周边场景的诊断控制，优先使用已有最新间隙修订并排除上述5扇已恢复项。对照结果仅用于区分场景影响与门本体问题，不当作正式通过；原1,222扇完整场景验收继续运行。[147扇控制输入清单](../datasets/auto_open/vlnverse/mechanism_candidates_unit_mesh_coordinates_20261111/remaining_intrinsic_controls/selection_bank/summary.json)。

磁盘再次趋满时，历史候选归档因无法分配完整空间而终止；原散文件未删除，失败的预分配临时文件已清理。随后仅将本任务两份已结束的max_steps=1集成诊断中的6份巨大JSON无损gzip归档，每份从磁盘解压复核SHA后才移除冗余原文，共释放约5.87GB。每个原目录保留GZIP_ARCHIVE清单及gzip -dk恢复命令，原始场景、当前候选、验收结果、其他任务数据保持不变。[逐文件归档及恢复清单](../datasets/auto_open/vlnverse/storage_recovery_20261111/diagnostic_json_archives.json)。旧双侧审计结论JSON仍保留；重跑其原文审计前应先按清单恢复所需诊断JSON。

## 历史停止记录（已由上述重测指令更新）

用户指出当前低通过率不能支持继续扩大批测。本轮固定基座全量及延长观察批次已停止，仅停止指定派生库下的本任务进程，不触碰其他任务。

停止时原始汇总为 560 扇已测、337 扇满足参考探针、222 扇参考探针条件未达、1 扇数值异常。这不是正常机构适配的通过率。223 扇未达结果中，**144 扇仅未满足参考开角／末段稳定条件**，其余检查全部满足。统一 2Nm、15 秒、参考开角至少 85°及末段 2 秒稳定，是探针设定，不是用户对每扇门的操作验收要求；源场景障碍也可能合理限制开角。不能凭此认定门资产或机构适配失败，更不能把 337 当作最终正常通过数量。

下一步先做标准与探针的小规模校准：保留固定锚定、原门轴／开向、几何不变及约束有效性的核验；将真实机构错误、已证实的环境限制、驱动力／观察时长不足分别查明。未经这项核验，不恢复全量批次，也不通过降低有效物理约束来提升数字。当前目标仍未完成；机器狗既定流程边界不变。[停止记录及计数快照](../datasets/auto_open/vlnverse/mechanism_candidates_1222_20261110_fixed_base/bulk_measurement_stop.json)。

## 固定基座错误修正与重新验收（2026-11-10）

视频复核定位到通用错误：原生机构将 `ArticulationRootAPI` 放在根刚体，PhysX 将其识别为浮动基座。原本应锚定的根节点会转动，旧批次即使关节读数到达 90°，也不证明门板在世界坐标中正常打开。因此，下方 **586 等历史成功计数不再作为当前有效验收数量**，旧几何接触结果仍保留，但须结合正确锚定后的真实姿态重新判断，不能据此直接认定源门无法操作。

已将通用构建规则改为在连接世界的固定关节上应用 `ArticulationRootAPI`；已生成 **1,222/1,222** 固定基座派生资产，并逐份确认网格、位姿和碰撞启用／近似设置相对父候选不变。此前明确授权的 20 扇小间隙派生副本被保留作为相应父候选；原始文件不改。没有场景或门编号特例。相关机构构建、世界运动验收及候选运行安装回归 **24 项通过**。

新参考协议 v4 除原锁止／下压／锁舌条件外，还检查：PhysX 实际固定基座；根节点位置／旋转；门板与原门轴的位置约束；门板保持竖直；世界开角与关节读数一致；全程关节限位；末段至少 2 秒持续达到参考开角并稳定。保存逐帧世界姿态，不把瞬间到达 90°、仅大于 2°或有限值越限计成功。此参考探针仍不证明原资产最大开角或机器狗全流程成功。

五例先导复测有 3 扇通过全部新条件；0094 D8 仍有旋转把手与原门框接触；0004 D3 虽最终到 90°，但锁止阶段曾反向越限约 14°，不计通过。所有资产统一使用同一验收规则。外部场景物体导致的真实限位／反弹，在机构约束正常且有证据时可作为允许的环境限制单独报告；不把机构错误或未经核验的视觉判断作为单门放行依据。

全量 GPU1、GPU2 复测曾启动，现已按用户要求停止；历史参考探针计数以[新协议实时汇总](../datasets/auto_open/vlnverse/mechanism_candidates_1222_20261110_fixed_base/physics_with_scene/summary.json)为准，不与先导或旧批次累加。[派生资产及来源](../datasets/auto_open/vlnverse/mechanism_candidates_1222_20261110_fixed_base/summary.json)、[回归测试](../datasets/auto_open/vlnverse/mechanism_candidates_1222_20261110_fixed_base/regression_tests.log)。当前尚未完成全量物理验收或运行入口覆盖。

[五例真实碰撞体俯视图 PDF](../datasets/auto_open/vlnverse/review_videos_20261110/collision_review/five_cases_collision_topviews_songti.pdf)包含分网格局部、实际角度时序和统一固定锚定对照；[详细核查说明](../datasets/auto_open/vlnverse/review_videos_20261110/collision_review/核查说明.txt)说明接触采样边界。通用运行安装器已支持直接装入派生候选的分面结果、安装平移及门框副本，避免重新装回旧的完整网格；候选集对应的全量任务目录与实际机器人回归仍待完成。

## 历史快照（锚定错误发现前，不作为有效验收）

以下为锚定错误发现前的历史统计，不能沿用为当前通过数。范围 **1,222 扇**，旧结果合并计数曾为 **586 扇达到旧参考分档，636 扇未结项**。通过口径为轨迹数值有效、基础机构检查全部通过，且最大／最终开角均不小于 85°，对应 90°参考探针；这不证明原资产最大开角或机器狗全流程完成，也不代表所有候选已接入运行入口。

| 当前分类 | 数量 | 含义 |
| --- | ---: | --- |
| 当前机构参考物理检查通过 | **586** | 含间隙修正新增达标的 5 扇 |
| 基础检查通过但未保持参考开角 | **460** | 部分只能开小角度，部分到达较大角度后回转 |
| 其他机构／运动检查未通过 | **164** | 起步受阻、锁止漂移、把手下压或锁舌释放条件未达等 |
| 数值／约束异常 | **12** | 9 扇非有限状态、3 扇有限值严重越限，不计成功 |
| 合计 | **1,222** | 未结项 636 扇，尚未完成全量目标 |

未结项的几何证据可以重叠：350 扇检出门板／固定附件与门框相交，12 扇检出活动把手与门框相交；143 扇检出门板／固定附件与外部原物体相交，7 扇检出活动把手与外部原物体相交。另有 134 扇在实际已达角度范围的原三角面复核中未检出相交，却仍未通过，需要继续定位碰撞近似或动力学响应；不能将其归因于源资产无法开门。上述相交是几何证据，不单独证明唯一根因。

间隙修改覆盖 20 扇，已全部生成并完成有／无原场景对照，其中 5 扇原场景最大与最终均为 90°附近，其余 15 扇继续保留未结项。当前在定位残余共性原因，本轮宏观汇总时尚未启动新的 GPU 批量复测；不能把 636 扇都描述为正在运行验证。

[逐门最新结果合并清单](../datasets/auto_open/vlnverse/physics_review_20261110/current_merged_progress.json)保存来源、分类、具体未达条件与接触证据组合。以下旧基线计数及首批 8 扇／后续 20 扇结果仅作分阶段追溯，不与本快照重复累加。

## 已授权边界

以下两项是用户明确要求的迁移修改，持续保留，不属于撤回范围：

1. 初始化根据推门／拉门选择原门对应侧，检查出生位置到门前区域确实连通，并检查机器人与原场景碰撞，避免生成在隔墙的另一房间。
2. 穿门方向随原门坐标系变化；根据原场景前方障碍限制前进终点，必要时缩短穿门目标，并让相应停车条件使用该目标，避免目标缩短后仍继续前进。

初始化直接复用原 Doorman 随机提案：以前置相机位置为采样点，在门中点对应侧的 3m 半圆内均匀采样半径、极角和全范围朝向，再按原相机偏移计算机身位置；保留原视野、门侧、关节随机化和门碰撞检查。仅将提案刚性变换到原场景坐标，并增加实际机器人与环境的碰撞检查、出生点到门中点的无墙／障碍直线检查；不合格则继续原随机序列，仍使用原 512 次提案上限，耗尽报采样失败，不使用备用位置。

已撤销逐门出生点库、门前额外 24 点采样、仅静态合格的备用放行、靠近目标改选和锚点绕行、穿门横向改选。靠近目标及穿门横向随机值沿用原流程；穿门仅允许按同一横向路径的前方障碍缩短终点，并联动停车阈值。旧 `batch_connected_spawns` 是已撤回实验，不作为当前初始化能力的依据。

撤回的是为提高抓取通过率额外引入的定制收臂、缩短靠近把手的默认站位、扩展抓取姿态／候选、改变退把手轨迹和流程碰撞验收。不能把这类额外策略与上述两项已授权的初始化／穿门接入混为一谈。

允许调整把手、锁舌的动态物理关系和颜色、纹理、材质。资产适配不以机器狗站位、IK 或通过能力作为筛选入口；这些属于后续独立任务验收。

保留 VLNVerse 原几何后，原有机器人流程不保证在每扇门上通过。若实际几何证据说明原把手伸出量、底座形状、门框或周边障碍限制了操作，可接受并在报告中列明资产、失败阶段、几何差异和实测证据，单独记录流程受限；不为追求通过率擅自修改原几何。有限候选搜索失败只能说明当前规划尚未找到解，不能证明物理无解。本轮只接通场景、门机构和现有流程，保留坐标系转换、源几何测量及明确要求的场景障碍约束；不增加抓取姿态搜索、定制收臂站位、退把手策略或新的流程碰撞验收条件。迁移接口本身的错误需要修正，原流程的能力限制则记录在报告中。

任务环境只使用室内连接门，排除入户门；运行环境添加的深色网格全局地面不满足室外环境要求。当前资产输入以 v8 地图册的室内单扇门集合为准；资产分类与实际机器人初始化的全身碰撞、原生地面及到门连通性验收分别处理。把手的法向居中与侧向安装对齐按后续明确授权写入派生副本，原始资产保留。

## 全量门框标注地图册（2026-11-09 修正版）

[262 页宋体 PDF：全部 2,232 个原门组件，v8](../datasets/auto_open/vlnverse/annotated_atlas_20261109_v8/vlnverse_all_doors_annotated_262pages_songti_v8.pdf)。嵌入思源宋体。原图编号先移除，每幅图中每个门框只保留一个与表格一致的 D 编号。蓝实线表示原门板，包括结构／开向尚不确定的组件；紫点线表示上部板件投影，可能与主门板重合。青点表示原始门轴标记；表格记录 XYZ，以区分同一水平位置、不同高度的标记。橙虚线表示按推断开向旋转 40 度的示意门板和自由边扫掠箭头，不是最大开合角。

本次按通用空间规则区分上下板件与通行门板，纠正 53 个“下方单扇＋上部板件”的误判，另有 1 个上下结构的主门轴不能唯一对应，改为待核验。上部板件原几何与原始标记保留，其运动关系不擅自认定为固定。方向推断比较完整采样曲线：反向至少两个相邻采样角连续受阻、正向起步无干涉且归一化最大干涉相差超过十倍时，支持方向推断；正向局部重叠仍明确记录，不能称为全行程无碰撞。新增单扇门按原门板和原门框补做截面检查，未找到独立门框的保留不确定。对纯线状或实体与线段混合的原门板截面，将已填充的实体多边形从截面中扣除，对剩余开放表面线段另行计算穿入实体门框内部的长度（阈值 1mm）。实体重叠面积与线段穿入长度分别按各自阈值归一化，不能因装饰件有微小面积而漏掉主门板开放表面，也不将门板实体边界重复计为开放表面。计算时门框实体向内收缩 0.1 微米以排除边界切触；两条零厚度线的点状相交不作为实体止挡。0007 的 D4、D6 据此推断顺时针打开，D5 推断逆时针打开；0072 的 D5 是客厅 R1 与书房 R3 间的单扇门，混合截面的双向检查支持顺时针开向。这些编号仅作回归样例。

室内外按建筑墙体、窗体和完整门框的围合关系判断；原生物理地面、可见地面和顶面支持另作任务环境证据，不再作为“是否在室内”的必要门槛。旧脚本漏掉窗体，且用门板附近的窄条封闭门洞，未覆盖完整门框，曾导致室内区域误连到室外；修正版已修正这两处通用离线测量错误。B* 是墙围分区，G* 是地面／顶面推断分区，R 是原房间元数据编号。仍不能证明连接两个独立房间的情况单独标明，不把“两侧室内”直接等同于“两独立房间”。

室内外建筑属性与物理就绪分开判断：不同室内房间多边形加原生可见地面可支持室内连接，地面碰撞未启用不将卧室改判室外。俯视栅格范围使用建筑墙体与顶面，防止远置柜体等水平面把范围扩到公里尺度；全量分辨率检查发现两处异常测量，已按同一规则重测。0051 的三扇和 0226 的六扇单扇门均恢复为室内连接，0287 两扇保持室外。

室内外判断先汇总同侧所有无遮挡测点，不能让门边 25cm 测点的顶面缺口覆盖 40cm 以后连续的室内证据。房间名含 balcony／terrace 不再直接代表其实际几何为室外；两侧具有原生物理及可见地面、顶面并属于不同分区时，按墙围证据或室内几何推断记录，同时保留原房间名称。仍不足以分清的继续标不确定，不声称全量无歧义。

房间元数据与墙围分区可以独立于门板下缘高度处的地面采样支持室内属性；门板下缘不等于真实地面高度。确认单扇门的两侧存在不同、有原生地面和顶面支持的封闭室内分区时，室内属性不因门口静态直线被挡而变成未知；表格单列静态通道待核验，此结果不放宽任何机器人初始化或路线验收。原生室内几何分区的轮廓也可作为外边界证据，不要求一定有 rooms.json；仍需验证向外无地面、无顶面、无其他房间且连续通往场景边界，不能仅凭缺地面判室外。

围合计算泄漏时，增加“有原生地面支持的室内房间边界，经无遮挡向外射线进入边界连通室外”的证据；要求外侧不落入任何房间，且无原生地面／顶面，不能仅凭缺地面判室外。不使用凸包替代凹形建筑边界。通用规则回归结果：`kujiale_0003` 仅 D11、`kujiale_0004` 仅 D2、`kujiale_0005` 仅 D1、`kujiale_0009` 的 D4 和 D6 连接室外；0003 的 D1/D2/D7/D9/D12、0007 的 D4/D5/D6 为单扇；0007 的 D8 推断逆时针打开。上述编号仅用于结果回归，不出现在分类规则分支中。

全量覆盖 262 场景、2,232 组件。当前 1,417 扇初判单扇门中：443 扇墙围分区室内连接、522 扇不同房间元数据证据、285 扇其他室内几何推断、58 扇连接室外、57 扇两侧在建筑内部但房间分隔未确认、52 扇室内外仍不确定。全部组件中 1,286 个有开向推断，完整三维行程均未验证。室内连接、单扇且已有几何开向推断的交叉集合为 **1,232 扇／260 场景**；0092 未提取到门，0287 为室外门，均不在该集合中。单扇且已有开向推断的组件，已无室内外属性未知项；此结论不外推到其他尚未解析组件。

全部门组件中室内外仍不确定 300 个，另有 70 个两侧均在建筑内部但房间分隔未确认。旧版 732／562、1,364／594 等统计不作为当前结构分类。

[逐门 CSV](../datasets/auto_open/vlnverse/annotated_atlas_20261109_v8/doors.csv)、[修正后的结构清单](../datasets/auto_open/vlnverse/annotated_atlas_20261109_v8/single_leaf_scope.json)、[测量协议](../datasets/auto_open/vlnverse/annotated_atlas_20261109_v8/inspection_protocol.json)、[交付检查](../datasets/auto_open/vlnverse/annotated_atlas_20261109_v8/validation.json)和每场景的 `enclosure_evidence` 均位于 Git 忽略目录。此前版本有 184 项室内外分类变化；本版补充物理就绪与远置物件栅格问题修正。变更见[逐门变更清单](../datasets/auto_open/vlnverse/annotated_atlas_20261109_v8/classification_changes.json)。修正版只涉及离线资产核查和制图，不修改资产几何、动态绑定或开门运行流程。

## 资产安装核验结果（2026-11-10，非本轮物理验收）

v8 地图册保留原始 **1,232 扇／260 场景**的筛选结果。本轮按用户要求，额外排除 **9 扇固定竖向拉手、1 扇仅单侧把手**；当前任务集合为 **1,222 扇／260 场景**。排除按测得的把手类别、双侧实际存在性生成，不根据场景号或门编号设规则。

9 扇竖向拉手：0013 D12、0025 D2、0280 D1／D4、0281 D2、0285 D2／D3、0290 D2／D3。0013 D12、0290 D2 已包含其中，未重复扣除。单侧把手为 0226 D39。[任务集合与逐门排除证据](../datasets/auto_open/vlnverse/mechanism_candidates_1222_20261110_mount_qc/task_scope.json)保留源结果引用；历史地图册与原始资产不改。

### 安装量化已全部完成

此前 133 项待量化中，10 项随上述资产排除；剩余 **123 项全部完成**：94 扇做共同法向平移，29 扇保留原位。测量规则统一利用已解析的原面片归属区分双侧零件，并归并分片门板进行实际表面射线测量。已知两侧安装面不再因源网格相同或安装面间距小于 15mm 而被拒绝测量；固定底座优先于邻近锁饰作为安装背面证据。以上均为通用离线几何规则。

| 全量安装测量结果 | 数量 | 含义 |
| --- | ---: | --- |
| 原位近似对齐 | 328 | 按既定 1mm／2mm 残差容差保留位置 |
| 法向平移后近似贴合 | 354 | 两侧完整安装组件共同平移 |
| 法向最佳平移居中 | 540 | 平移最小化两侧安装面残差，保留间距差和局部板面起伏 |
| 尚未完成量化 | **0** | 无需用户先判断的安装测量待办 |
| **当前任务集合** | **1,222** | 均已导出机构候选 |

最佳平移居中按此前授权执行，不拉开两侧、不缩放、不假称两面完全贴合。540 扇保留逐点有符号间隙、嵌入量及残差；较大残差也保留原两侧间距，并在图册最后两页画出源几何。完成量化与完全贴合是两个不同结论，不再把已测清、已执行授权拟合的尺寸差留作“待质检”。

[完成情况与实际几何图册（8 页，嵌入宋体）](../datasets/auto_open/vlnverse/mount_qc_delivery_20261110/completed_installation_qc_songti.pdf)：每种原测量缺口画一例前后对照，另画两例较大尺寸残差。[量化汇总与逐项例图索引](../datasets/auto_open/vlnverse/mount_qc_delivery_20261110/qc_summary.json)。当前没有需要用户先作几何判断的事项。

### 几何与运动学验证

当前 **1,222 份源几何检查点、1,222 份导出装配**均重新打开独立核验通过，全部按导出的刚体做 **20°** 把手运动学转动，双侧自由端均向下，固定几何位移为 **0m**。初始装配世界顶点最大误差 8.88e-16m，运动计算最大误差 8.24e-8m。894 份共同法向平移及此前 5 份完整单侧安装对齐均通过组合变换核验；门板／门框／门轴与非授权几何位移为 0m。相关测试 **66 项通过**。

已完成候选绑定、安装测量和离线运动学核验。**全量物理碰撞、锁舌实际联动和机器狗流程仍未验收**；这些没有被本轮离线结果替代，也不是当前等待用户判断的安装问题。本轮未修改机器人流程、出生采样或运行注册表。

此前误选装饰件而非实际横杆的转轴识别修复、活动横杆与固定底座按原面片分离，以及两侧完整安装组件对齐继续保留；0221 D18 等案例只用作回归证据，不存在逐门规则分支。

### 全量物理验收进行中（2026-11-10）

物理验收使用独立资产测试，不运行或修改机器人抓取流程。当前分两层：完整原门框内的门轴／把手／虚拟锁舌测试，以及加入附近原场景墙体、家具、其他门和原生地面的测试。二者分别保存结果，不将机构测试通过替代场景内可打开证明。

首轮发现默认凸分解（不做 shrink wrap、误差参数 10）在毫米级门框间隙处产生错误接触。保持全部源顶点、面片、变换、门框三角网格及碰撞启用状态，统一改为贴近原表面的动态碰撞近似：shrink wrap、误差参数 0.1、体素分辨率 1,000,000。相同 8 扇、相同 650 帧／12° 条件的对照由 3 扇通过、3 扇受阻、2 扇数值异常，改善为 7 扇通过、1 扇锁止偏移超标，未再出现数值异常。关闭门框碰撞的诊断对照单独标记，永不计入通过结果。原始数据及上一批源检查点保留。

[修正后的 1,222 份派生候选](../datasets/auto_open/vlnverse/mechanism_candidates_1222_20261110_surface_collision/summary.json)全部重新打开核验，源几何与非授权位置变化为 0。当前 15 秒测试在压把手前后持续施加相同 2Nm 门轴力矩，压把手目标 35°、缩回量达到 20mm 后释放；参考上限 90°，记录实测角度轨迹。90°是本轮测试参考上限，不是声称恢复了原资产的最大限位。未通过项保持待诊断，不直接判为原门无法适配。数值异常批次按通用规则二分至独立复核，污染批次不计通过。

[机构物理实时汇总](../datasets/auto_open/vlnverse/mechanism_candidates_1222_20261110_surface_collision/physics/summary.json)、[带原场景的物理实时汇总](../datasets/auto_open/vlnverse/mechanism_candidates_1222_20261110_surface_collision/physics_with_scene/summary.json)。未完成时不能按局部通过数量宣称全部 1,222 扇可正常打开。

[原场景碰撞上下文清单](../datasets/auto_open/vlnverse/physics_scene_contexts_20261110/summary.json)已覆盖 1,222 扇／260 场景。按完整圆形扫掠包围体加 10cm 余量，保留所有相交的原生碰撞三角形；仅排除本次被替换的原门组件，其他墙体、原生地面、家具与邻门保留。它只服务于离线碰撞验收，与机器人出生点库无关，不改变随机采样或路线逻辑。

虚拟锁舌的弹簧模型在部分装配上出现锁止漂移，正在另行比较求解精度和约束锁止；这些诊断尚未替换批量测试或运行环境中的锁舌逻辑。原生资产接入运行流程仍使用先导入口，当前候选批次还不能宣称全部进入机器人任务。

### 用户补充的碰撞处理边界（2026-11-10）

- 门板有厚度、关闭位缝隙偏小，导致转动时对角线扫掠蹭到门框的情况，允许在派生资产中适当增加门板与门框的间隙。须先用真实几何确认属于这类干涉，统一按所需间隙计算，不按门编号编写规则；保留原门轴和固有开向，记录间隙调整量及修改前后的几何／物理验证。原始源文件不改。不能以碰撞近似误差作为改门尺寸的依据。
- 门框以外的原墙体、地板、家具或邻门碰撞，查明具体物体、源路径和接触位置，最终汇报中绘制俯视碰撞体、门板扫掠范围与碰撞位置；不擅自删除、挪动物体或扩大开门流程修改范围。

上述门框间隙调整是本次明确授权的原几何保留原则例外；旧批次的“几何完全未改”核验结论只对应各自原批次，后续增加间隙的资产必须单列记录，不能继续复用未改几何的声明。

已对第一轮精确复核中 33 扇小角度门板／门框相交资产测量小间隙方案；8 扇在所测 0～10° 范围内可用每侧约 1.14～3.64mm 的小幅门框开口扩宽消除门板干涉，另 25 扇未被所测每侧最大 3～5mm 的调整消除，继续核查具体相交部件，不直接判定无法操作。[间隙派生候选（现共 20 份，首批 8 份）](../datasets/auto_open/vlnverse/mechanism_candidates_frame_clearance_20261110/summary.json)已生成并重新打开核验：只改变门框世界几何，门板、把手、门轴及其他几何位移均为 0；源文件和旧候选保留。

[匹配顺序与批大小的修改前后对照](../datasets/auto_open/vlnverse/mechanism_candidates_frame_clearance_20261110/before_after_comparison.json)分别记录有、无原场景的物理结果。0089 D2 在原场景内从几乎不动改善为最大／最终均 90°；0017 D4 改善为最大 24.78°，尚不能计为正常全开。其余仍有把手／门框、原场景接触或碰撞近似问题，不能因已增加小缝就一律计通过。当前间隙修正结果单独保存，不混入旧哈希对应的基线计数，也未改机器人抓取流程或运行注册表。 [逐门残余问题 JSON](../datasets/auto_open/vlnverse/mechanism_candidates_frame_clearance_20261110/residual_findings.json)／[CSV](../datasets/auto_open/vlnverse/mechanism_candidates_frame_clearance_20261110/residual_findings.csv)列出每扇门的实测角度、具体未达条件及相交源网格；不把相交证据单独描述成唯一根因。 全量 632 扇未完成正常打开验收的有限轨迹又完成精确三角面复核；70 扇存在小角度门板／门框相交，其中共 20 扇得到所测小间隙方案并导出（含首批 8 扇），其余 50 扇保留继续诊断。20 扇的匹配对照和有／无原场景物理验收现已全部完成，不重复覆盖首批文件：独立机构基础检查 10 通过／10 未通过，带原场景基础检查 6 通过／14 未通过；其中 5 扇最大与最终均达到 90°，其余 15 扇仍不能计作正常全开。

### 当前验收目标与 SDF 原场景复核（2026-11-10）

**目标是当前集合全部 1,222 扇通过物理验收。** 不把“机构生成成功”、大于 2° 的基础运动检查通过、或短暂达到 90° 直接称为正常打开验收完成。需要分开报告锁定漂移、把手下压、锁舌释放、最大／最终开角，以及原场景约束；确实困难的资产逐门给出原因和实际几何证据。机器人原有插入／抓取策略的失败仍按前述边界单独记录。

原场景 SDF 基线现已完成 **1,222/1,222**。旧基础检查原始计数为 1,045 通过、168 未通过、9 非有限数值异常；额外轨迹检查发现 3 扇有限值严重越限，其中 1 扇曾被旧基础检查误计通过，另 2 扇原已未通过。修正统计口径后：**581** 扇基础检查通过且最大／最终开角均达到 85°、**463** 扇基础检查通过但最终未达参考范围、**166** 扇其他基础检查未通过、**12** 扇数值／约束异常。不能把 1,045 宣称为正常全开数量。已增加轨迹有效性保护，并通过 7 项回归测试。85°是对照 90°参考探针的统计分档，不是原门最大限位结论。目标仍未完成。后续逐门证据见 [可读清单 JSON](../datasets/auto_open/vlnverse/physics_review_20261110/per_door_evidence_ledger.json)／[CSV](../datasets/auto_open/vlnverse/physics_review_20261110/per_door_evidence_ledger.csv)，包含实测角度、锁定漂移、具体未达条件及已完成的源几何接触证据；不能把尚未查清的原因描述成已证实的源资产限制。


贴合凸分解的全量独立机构测试为 1,007 通过基础检查、215 未通过。对 215 扇逐个用原三角面复核后，发现其中 80 扇在关闭位和全部 9 个所测非零角度都没有门框三角面相交，说明不能把这些失败全部归因于源门几何。随后生成 [全量 SDF 派生候选](../datasets/auto_open/vlnverse/mechanism_candidates_1222_20261110_sdf_collision/summary.json)，动态网格使用分辨率 256 的 SDF、不简化三角面；静态门框和原场景仍保持原三角面。全部几何重新核验通过，相关测试 73 项通过。3 扇凸分解下即使 20Nm 仍受阻的对照门，SDF 在 2Nm 下均达到 90°；添加已知静态挡块后同样会受阻，证明没有通过取消碰撞取得结果。

当前正在 GPU1、GPU2 上按不重叠资产区间进行原场景 SDF 验收，复用已完成且文件哈希和协议一致的结果。此前凸分解场景测试保留作历史对照，不与 SDF 计数合并。[当前实时汇总](../datasets/auto_open/vlnverse/mechanism_candidates_1222_20261110_sdf_collision/physics_with_scene/summary.json)、[GPU 分片与进程记录](../datasets/auto_open/vlnverse/mechanism_candidates_1222_20261110_sdf_collision/physics_with_scene/multigpu_processes.json)。数值异常和任务运行错误不计作资产通过，也不计作原资产无法适配。

对当前已测部分中基础检查未通过或最大开角小于 85° 的资产，已补充第一轮 **226 扇**的门框及原场景精确三角面复核。[逐门接触证据](../datasets/auto_open/vlnverse/physics_review_20261110/sdf_scene_exact_contacts/summary.json)记录源 Mesh 路径、相交位置、所测角度、最大及最终开角、未通过的具体条件。FCL 三角面相交是几何证据，不单独证明无法开门。部分原门在关闭位与原墙体或地板相交；另有未查到相交但运动很慢的情况，继续核查碰撞近似和实际物理响应。

[阶段证据 PDF（7 页，宋体）](../datasets/auto_open/vlnverse/physics_review_20261110/physics_progress_evidence_songti.pdf)画出真实水平／竖向三角面截面、关闭位相交点、固有开向和实测轨迹。它是进行中的阶段证据，不是最终验收交付；统计快照另见 [逐门开角与失败条件](../datasets/auto_open/vlnverse/physics_review_20261110/progress_snapshot.json)。原门最大行程与全量运行入口接通仍未验收，不将候选生成范围等同于机器人任务覆盖范围。

门框以外的碰撞图已整理为 [149 页宋体俯视图](../datasets/auto_open/vlnverse/physics_review_20261110/external_collision_topviews_songti.pdf)，每页一扇门；同一物体的多个源网格合并为一个 O 编号。图中画出原碰撞体、原门轴／开向、关闭及最大已达角度的门板、外部物体投影和三维相交点的俯视投影。[逐页物体索引](../datasets/auto_open/vlnverse/physics_review_20261110/external_collision_pdf_index.json)及[完整物体源路径与接触位置](../datasets/auto_open/vlnverse/physics_review_20261110/external_collision_objects.json)保留所有网格。排除了无效数值轨迹；这些是当前基线已达到扫掠范围内的几何证据，不是最终无法适配清单，不证明唯一阻挡根因，也不覆盖尚未达到角度的全部潜在物体。物体类别注明源资产命名依据；原始未命名物体保留实际几何图和路径，不编造类别。全部外部场景几何保持不变，最终汇报仍须结合后续有效物理结果。

### 当前输出与复现

全部输出位于仓库 Git 忽略目录，旧批次保留用于溯源。

- [候选汇总](../datasets/auto_open/vlnverse/mechanism_candidates_1222_20261110_mount_qc/summary.json)、[逐门 CSV](../datasets/auto_open/vlnverse/mechanism_candidates_1222_20261110_mount_qc/results.csv)
- [几何与安装核验](../datasets/auto_open/vlnverse/mechanism_candidates_1222_20261110_mount_qc/validation.json)、[全量运动学核验](../datasets/auto_open/vlnverse/mechanism_candidates_1222_20261110_mount_qc/internal_handle_motion_validation.json)
- [输入与代码哈希](../datasets/auto_open/vlnverse/mechanism_candidates_1222_20261110_mount_qc/input_sha256.json)、[66 项测试结果](../datasets/auto_open/vlnverse/handle_semantics_analysis_20261110/task_mount_full_tests.log)

在已配置 USD Python 的环境、仓库根目录下重建到新目录：

```bash
python -m gr00t.rl.scripts.generate_vlnverse_selected_mechanisms --workers 4 --task-manifest datasets/auto_open/vlnverse/mechanism_candidates_1222_20261110_mount_qc/task_scope.json --output datasets/auto_open/vlnverse/mechanism_candidates_rebuild
python -m gr00t.rl.scripts.audit_vlnverse_mechanism_candidates --output datasets/auto_open/vlnverse/mechanism_candidates_rebuild
python -m gr00t.rl.scripts.audit_vlnverse_internal_handles --output datasets/auto_open/vlnverse/mechanism_candidates_rebuild --all-candidates
```

## 历史先导资料的适用范围

以下盘点、门轴物理探针和少量机器人先导属于此前批次，不作为本批 1,223 扇已完成物理碰撞、锁舌联动或机器人流程验收的证据。

## 全量盘点

已遍历全部 262 个场景的 2,232 个门组件，不依赖房间元数据。2,231 个可读取源网格；1 个源门引用文件缺失，没有可恢复几何。此前地图册中有 9 个无有效可见包围盒，其中 8 个通过读取隐藏／停用网格取得了几何，不能按旧包围盒记录判定缺失。

| 初步结构分类 | 数量 | 处理 |
|---|---:|---|
| 初判单扇通行门，含带上部板件结构 | 1,417 | 本轮继续适配，尚不等于全部动态验收通过 |
| 同一通行高度的多个几何组及约束标记 | 540 | 初判双扇／多扇，仍是源结构初判 |
| 主门板／门轴关系未解析的结构 | 274 | 保留待核验，不判为不可适配 |
| 源门几何缺失 | 1 | 需恢复引用文件，不能凭空生成并声称与原资产一致 |
| **总计** | **2,232** | |

唯一缺失条目为 `kujiale_0220` 的 `/Root/Meshes/bathroom_990296/door_0002`；源引用指向缺失的 `file:/D:/0work/spear/kujiale_0220/Meshes/door_0002.usd`，激活整个子树后仍无 Mesh 或其他几何。

## 输出

当前结构分类见上方 v8 清单；以下 `all_assets_v2/` 保留原始提取及旧分类输入，不能将其旧分类当作 v8 结果：

- [逐资产范围与证据清单](../datasets/auto_open/vlnverse/all_assets_v2/single_leaf_scope.json)
- [CSV](../datasets/auto_open/vlnverse/all_assets_v2/single_leaf_scope.csv)
- [统计](../datasets/auto_open/vlnverse/all_assets_v2/scope_summary.json)
- [当前适配约束](../datasets/auto_open/vlnverse/all_assets_v2/scope_constraints.json)

已将完整 2,232 个组件的各阶段结果合并为 [逐资产 CSV](../datasets/auto_open/vlnverse/adaptation_results/assets.csv) 和 [汇总](../datasets/auto_open/vlnverse/adaptation_results/summary.json)，逐场景 JSON 位于 `datasets/auto_open/vlnverse/adaptation_results/`。每项独立记录源几何证据、保存后审计、原开向证据、机构绑定／物理探针、室内任务资格和机器人运行；未验证不写成通过，有限搜索失败不写成物理无解，已撤回的流程实验不计入当前版本成功率。`input_sha256.json` 记录生成清单所用输入文件的哈希。

原始开向不能根据哪一侧空间更大或当前执行推／拉任务来选择。源资产未保存带方向的关节限位时，需要进一步核验门框止口与门轴几何证据；证据不足应明确记录，不能擅自翻转开向。

当前已完成全量盘点与结构初分，正在实现和核验保留原始几何的单扇门物理适配；旧 39 处保守候选及先导成功率不代表本轮的最终覆盖率或成功率。

## 历史：批量机构接入记录

机构接入按“原门轴与门板装配、把手／锁舌、室内起点与连通性”分阶段批量处理，不以机器人插入把手是否成功作为资产接入门槛。下表为 v8 分类修正前的机构生成批次；旧结构分类未自动重跑动态装配，不能把这批次的 594 个暂停项继续当作真实多扇数量：

| 批量处理结果 | 数量 |
| --- | ---: |
| 已生成完整原 CAD 的未上锁门轴装配，并重新打开核验几何保真 | **1,094** |
| 原开向证据待进一步核验 | 225 |
| 附件刚体归属待核验 | 45 |
| 原叶片／门轴结构待核验 | 273 |
| 按旧分组判多扇而暂停，需应用新分类 | 594 |
| 原引用文件缺失 | 1 |
| **总计** | **2,232** |

每项结果及源几何证据位于 [批量门轴装配清单](../datasets/auto_open/vlnverse/batch_hinge_probes/summary.json)。1,094 份装配均沿用各自原框、原板、原门轴位置及全部附件几何；源把手暂随门板保留。它们用于批量核验门轴物理运动，**不能计为把手／锁舌接入完成或最终适配成功**。测试限位为明确标注的 12° 探针限位，目标转角 6°，不充当原门最大开角；开向采样证据也不充当完整原运动恢复证明。

物理运动检查通过独立进程批次执行，不运行机器人流程；数值异常批次拆到单门复核，异常门不会污染后续批次。首批 16 扇中，12 扇完成有效的 6° 门轴运动检查，2 扇未达到运动判据、待碰撞核验，2 扇出现非有限状态、待物理装配核验。后两类不判为原门无法适配。GPU 烘焙兼容性探针及最早发生数值污染的共享批次不计物理通过；当前采用 CPU 后端独立批测，已启动全部 1,094 份装配。结果见 [批量物理状态](../datasets/auto_open/vlnverse/batch_hinge_probes/physics/summary.json)。这只是未上锁门轴的运动检查，不计为把手／锁舌验收完成。

全场景室内连接／原生地面检查已覆盖 262 场景、2,232 组件，见 [全量结果](../datasets/auto_open/vlnverse/batch_interior_evidence/summary.json)：767 个组件取得两侧原生物理／可见地面和不同室内房间的证据，其中 732 个属于初判单扇门、35 个仍需结构核验；120 个有室外连接证据，排除出任务；1,345 个保留待核验。地面检查使用各门原本的高度，不依赖世界零高度；缺少房间元数据或测量轴不明确不导致资产淘汰。该阶段的测量点不是机器人出生指令，**尚未代替实际机器人起点的全身碰撞与到门连通性验收**。运行入口仍只选择已完成对应接入的目录项，批量候选不会未经核验直接加入运行目录。

另有 4 扇尺寸不同的原门，通过原把手全部顶点与拓扑匹配生成了把手／门轴装配候选，完整原几何保存后误差不超过 `4.44e-16m`；见 [原把手绑定迁移结果](../datasets/auto_open/vlnverse/native_handle_binding_transfer/summary.json)。其中 `kujiale_0058:160e95ec884b` 的独立把手／锁舌探针通过，`kujiale_0053:fa151fae7504` 在锁舌释放后门轴仍未明显转动，保留为装配／碰撞待核验，不宣称原门无法适配。其余候选尚未完成物理验收。这些结果与旧 2 扇运行入口绑定分别记录。

## 完整原几何提取与核验

旧分类批次为 1,364 个初判单扇门和 273 个结构待核验组件生成完整源几何 USD，共 **1,637 份**。这一步不要求房间元数据、独立门框、特定宽高或门体位于世界零高度。该批次另有 594 个按旧分组暂停的组件，其中的上部板件误判已在 v8 地图册修正；此处保存数量不代表当前适配范围。唯一缺失引用的组件没有生成替代几何。

重新打开全部生成文件后，逐项核验了 **53,632 个 Mesh 和 2 个 Cube**。所有网格的局部顶点、面拓扑、法线与 UV 等几何属性哈希均与源数据一致，世界坐标顶点最大误差为 **0m**。原门的装饰、铰链、旧把手以及额外玻璃均保留；不能确定属于哪个刚体的附件标为 `unassigned_auxiliary`，不会删除。

这些文件是完整原几何检查点，**尚不代表已接入可操作机构**。原始开向的证据核验、原把手／锁舌的动态关系、附件刚体归属和推拉流程验收仍在继续；完整几何文件没有添加猜测的开向或动态关节。先导适配器此前只继承筛出的门板主体，尚不能替代这项完整几何验收。

输出位于仓库 Git 忽略目录 `datasets/auto_open/vlnverse/source_geometry_v1/`：

- [全量保存后核验统计](../datasets/auto_open/vlnverse/source_geometry_v1/summary.json)
- 每个场景目录的 `manifest.json`：逐资产范围、状态与源路径。
- 每个资产的 `<资产ID>.usdc` 和 `<资产ID>.json`：完整几何、逐网格源路径、世界变换、几何哈希、刚体归属待核验项与保存后核验结果。

在已配置 USD Python 的运行环境、仓库根目录下，可按以下命令重建并独立核验；源 USD 仍需位于清单记录的路径：

```bash
python -m gr00t.rl.scripts.extract_vlnverse_source_geometry
python -m gr00t.rl.scripts.audit_vlnverse_source_geometry
```

原有先导视频和验证文件已迁入 `datasets/auto_open/vlnverse/legacy_validation_20261108/`，相关文档入口已更新；不再保存在仓库外的旧输出目录。

## 完整原几何动态装配先导

`kujiale_0005` 的 `/Root/Meshes/other/door_0002` 已完成独立动态装配：保留全部 49 个源 Mesh，将原门板、原装饰和原把手分配到相应刚体，原门框保持静态；没有生成新的替代门板或替代把手。初始世界顶点最大误差为 `2.22e-16m`。

物理探针中，门轴实际到达约 `6.000°`，原把手实际压下约 `20.001°`，把手尖端下降约 `3.66cm`。输入采用 PhysX GPU 张量驱动目标，没有瞬移关节状态。动态网格使用凸分解，静态框使用源三角网格；门轴销套的接触由旋转关节替代，相应接触豁免网格逐项记录。此项验证尚未包含锁舌联动、完整三维最大开角和机器人全流程，不计入开门成功率。

- [完整几何与动态探针结果](../datasets/auto_open/vlnverse/native_articulation/physics_probe.json)
- [物理逐帧轨迹](../datasets/auto_open/vlnverse/native_articulation/physics_trace.json)
- [当前运行环境的室外地面核验](vlnverse_door_integration_validation_zh.md#室外与地面核验)

全量源运动信息与门框截面检查已覆盖 262 场景、2,232 组件。未发现任何组件包含已定义的 USD 物理关节；原 `physics_constraint_*` 为变换标记。1,364 个初判单扇门中，1,139 个在所测截面／角度上只有一侧出现门框干涉，52 个两侧均出现干涉，52 个两侧均未出现干涉，121 个没有独立原门框止口几何。该采样结果作为后续原始开向核验的证据，不直接宣布原始开向或整段运动已恢复，也不把后面三类判为不可适配。

逐资产原关节元数据、实际截面与采样干涉见 [全量运动证据统计](../datasets/auto_open/vlnverse/frame_motion_evidence/summary.json)，其余文件按场景和资产 ID 保存。

## 原把手锁舌关系与流程接入进度

完整原几何装配已增加把手驱动的虚拟锁舌关系：沿用 Doorman 的 45° 把手行程、30mm 锁舌行程，缩回 20mm 后释放门轴；关闭到小角度且把手释放后重新上锁。门框不切槽，原门板与原把手几何不变。独立物理测试在压把手前、后持续施加相同的 `2Nm` 开门力矩：未压把手时门角约 `0.020°`；压下约 `35°`、对应缩回约 `23.33mm` 后释放并开门。该探针的门轴上限为专用测试的 `12°`，不代表原门最大开角。[物理结果](../datasets/auto_open/vlnverse/native_articulation/latch_physics_probe.json)

### 历史接入记录补记

磁盘写入中断发生在历史接入记录末段；此处依据保留的验证数据补全，最新结论以上文修订版验收结果为准。原CAD已接到Doorman关节与状态机接口，历史试验曾完成预抓IK并进入插入阶段，腕部因原门板／把手底座附近几何接触而未完成插入。该现象按用户边界记录为既有流程与VLNVerse几何交互的结果，不据此判门资产无法操作，也不修改抓取、插入策略。[原始接触证据](../datasets/auto_open/vlnverse/native_articulation/native_wrist_contact_evidence.json)。

当前维护入口的三类门推／拉两侧6项初始化均已通过，固有门轴、开向与CAD映射在换侧时保持一致；完整机器人开门成功未由1步检查证明。本轮允许的流程变化仍只有原采样后的碰撞／连通性拒绝重采样，以及前方障碍约束下缩短既定直线穿门终点并联动停车阈值。没有出生点库、另一种备用分布、碰撞放行后门、靠近目标搜索、两段路线或横向穿门搜索。

## 历史快照（已由本轮全量台账取代）

> 冻结基线批测运行快照（2026-11-11 08:26:53 北京时间）：已测1115/1,222，957扇通过、155扇未通过、3扇数值异常、107扇待完成。另有1扇修订版本完整原场景通过，最终有效台账按唯一门及版本合并，不与基线重复计数。下列全依赖内容哈希核验快照有时间滞后。

> 原场景权威验收快照（2026-11-11 07:27:55 北京时间）：已核验来源的已测门为656/1,222，580扇通过，20扇锁止／限位异常，54扇未达85°，2扇数值异常；其余566扇尚待测量／该次来源汇总。该台账包含13项同版本完整时长补测，逐文件内容哈希核验耗时，可能落后于运行汇总。GPU1／GPU2全量重测仍在运行。旧1,056通过属于缓存三角面阶段结果，不与本轮混加。
