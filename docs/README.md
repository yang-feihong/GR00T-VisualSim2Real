# 文档入口

VLNVerse 资产任务先读[当前资产使用规则](vlnverse_current_asset_policy_zh.md)：分析与部署统一使用当前修复资产，机器规则见 [JSON](vlnverse_asset_policy.json)。

日常查看下方5份报告；具体实现规则集中在5份手册中。

## 主线报告

|报告|用途|
|---|---|
|[开门概览](auto_open_gpu_batch_status_zh.md)|推门、拉门的能力、成功率、主要问题和入口|
|[抓取概览](pick_gpu_batch_status_zh.md)|外部、背筐抓取的能力、成功率、主要问题和入口|
|[开门完整验证](auto_open_canonical_400_signed_p_validation_zh.md)|完整本地实验、失败分布、远程首批结果与部署配置|
|[抓取完整验证](pick_current_400seed_validation_zh.md)|完整本地实验、失败主因、典型过程视频与物体名称|
|[wholebody5采集状态](pick_wholebody5_collection_status_zh.md)|实时批次、显存、耗时、落盘及交付验收|

成功率按各自代码配置、seed和严格验收范围分别记录；离线候选或阶段通过不代替完整物理成功率。

## 技术手册

|手册|内容|
|---|---|
|[开门流程与随机化](auto_open_target_randomization_zh.md)|各阶段目标、完成条件、目标扰动、门场景和初态采样|
|[抓取流程与采集](vlnverse_pick_workflow_zh.md)|采集入口、初始化、规划、前伸、闭合、抬起、恢复、六视角机位及夹持反馈研究范围|
|[共用控制与数据接口](auto_open_standard_interfaces_zh.md)|阶段接口、4mm规划标准、EE记录、夹爪限速、动力学、相机补图和鱼眼边缘增强|
|[抓取资产与准入](grasp_clearance_zh.md)|137资产、统一6mm准入、物体图册、Lightwheel及Extwin来源与材质|
|[运行环境与场景接入](vlnverse_scene_integration_zh.md)|VLNVerse场景、挂载、环境配置与运行依赖|

[VLNVerse 全量门开角离线结果](vlnverse_door_open_angle_offline_20261221_zh.md)：1187扇全量计算及247扇小于90°专项PDF；结果未应用。

- [当前资产追加净空与逐门开角修订（已发布）](vlnverse_opening_clearance5cm_revision_20261221_zh.md)
