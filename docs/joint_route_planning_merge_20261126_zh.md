# 工作区合并：接近门、穿门与机械臂协同规划

已接入两个实际入口：`approach_planning.plan_approach` 和 `TensorPlanningCoordinator.plan_doorway_traversal`。二者使用同一个底盘/机械臂联合优化器，完整碰撞体与连续区间验收保持原要求。没有启动闭环仿真。

## 代码与清理

- 共享求解器：`auto_open/joint_trajectory.py`；完整几何验收：`auto_open/joint_trajectory_acceptance.py`。
- 场景粗距离场、刚体合并包络、原始CAD距离核与统一地面规则均已合并。GPU数值求解按环境、候选和轨迹样本张量批量执行；异构场景CAD转换在初始化时逐场景完成，内存按最多4环境分组。
- 实际生成目标始终带有效标记；未生成或未允许目标不能被起点占位值代替。两种门场景采用相同政策。
- 通用的1mm命令发布余量已从离线读取假设补齐到实际穿门入口；原始任务侧边界没有放宽。
- 删除旧的顺序式机械臂图搜索、局部节奏图重试、穿门树搜索调用和小绕行后备、射线代价后处理，以及足部支撑采样工厂和类。对应旧测试替换为当前行为与共用验收约束检查，没有保留旧后端开关、兼容空壳或仅为导入而存在的别名。
- 通用位姿搜索仍用于捡物和开门的其他站位阶段。机器人FK的循环遍历固定关节，不按环境串行求解。

## 离线回归

87项中接近阶段51项使用真实归档候选重新评估；36项穿门另外补跑实际 `plan_traversal` 入口。原生64项与额外18项按相同发布余量、目标与场景数据输入共享求解器。实际入口另检查接近/穿门接口、EE路径输出、共享控制时钟，以及 `torch.inference_mode()` 下仍可进行内部梯度优化。

各集合可能重叠，不能相加成独立样本。耗时包含请求内粗模型、优化、重试、完整验收及终点准备；候选池来自历史归档，不包括资产首次重建、全局启动、绘图或闭环仿真。

|集合|通过|保留已验证成功|成功转失败|中位|P95|最长|≥10s|
|---|---:|---:|---:|---:|---:|---:|---:|
|接近/穿门固定请求|85/87|85|0|2.743s|3.547s|6.897s|0|
|原生历史穿门|63/64|63|0|3.404s|5.850s|7.575s|0|
|额外历史穿门|16/18|16|0|3.414s|6.876s|6.876s|0|

### 接近/穿门固定请求：分域与阶段

|域|阶段|通过/总数|最长|
|---|---|---:|---:|
|doorman_pull|approach|12/12|1.032s|
|doorman_pull|traversal|12/12|3.301s|
|doorman_push|approach|12/12|3.316s|
|doorman_push|traversal|12/12|3.909s|
|vlnverse_pull|approach|11/13|3.044s|
|vlnverse_push|approach|14/14|3.097s|
|vlnverse_push|traversal|12/12|6.897s|

### 原生历史穿门：分域与阶段

|域|阶段|通过/总数|最长|
|---|---|---:|---:|
|vlnverse_pull|traversal|24/25|7.575s|
|vlnverse_push|traversal|39/39|7.050s|

### 额外历史穿门：分域与阶段

|域|阶段|通过/总数|最长|
|---|---|---:|---:|
|vlnverse_pull|traversal|6/8|6.876s|
|vlnverse_push|traversal|10/10|6.145s|

## 批量计算与边界

两个不同原生场景的复杂穿门请求在同一GPU批次中均通过，总耗时11.49秒；这是整批耗时，不能当成每项的单独耗时。单请求低于10秒的统计不能推广成任意环境数量的批次都低于10秒。异构场景批次检验了场景与接触历史归属；另有相同场景多环境批量检验和无有效目标环境的隔离检验。

离线通过不等于物理闭环成功。未重启任何现有仿真或启动新闭环。图片和大体积数据继续存放在工作区外。

## 原始证据

- [最终检查日志](/mnt/data2/yangfeihong/auto_open_sandboxes/base_route_opt_20261126T094519/logs/workspace_merge_final_tests.log)。
- [真实入口及inference模式检查](/mnt/data2/yangfeihong/auto_open_sandboxes/base_route_opt_20261126T094519/results/workspace_entry_checks_inference.json)。接近入口只用归档真实目标替换采样输入获取，几何、优化、EE输出和时钟均调用真实工作区实现。
- [异构GPU批次](/mnt/data2/yangfeihong/auto_open_sandboxes/base_route_opt_20261126T094519/results/workspace_heterogeneous_batch.json)、[四环境与空目标隔离检查](/mnt/data2/yangfeihong/auto_open_sandboxes/base_route_opt_20261126T094519/logs/workspace_four_envs.log)。
- [清理后接近成功及失败返回复核](/mnt/data2/yangfeihong/auto_open_sandboxes/base_route_opt_20261126T094519/results/workspace_cleanup_confirmation.jsonl)。
- [87项分片0](/mnt/data2/yangfeihong/auto_open_sandboxes/base_route_opt_20261126T094519/results/workspace_original87_shard0.jsonl)、[87项分片1](/mnt/data2/yangfeihong/auto_open_sandboxes/base_route_opt_20261126T094519/results/workspace_original87_shard1.jsonl)；穿门结果由[实际入口分片0](/mnt/data2/yangfeihong/auto_open_sandboxes/base_route_opt_20261126T094519/results/workspace_entry_original87_shard0.jsonl)、[实际入口分片1](/mnt/data2/yangfeihong/auto_open_sandboxes/base_route_opt_20261126T094519/results/workspace_entry_original87_shard1.jsonl)覆盖。
- [原生与额外穿门分片0](/mnt/data2/yangfeihong/auto_open_sandboxes/base_route_opt_20261126T094519/results/workspace_history82_shard0.jsonl)、[分片1](/mnt/data2/yangfeihong/auto_open_sandboxes/base_route_opt_20261126T094519/results/workspace_history82_shard1.jsonl)。

## 最终清理与验收

68项针对性检查通过。四环境接近同一GPU批次4/4通过，整批4.36秒；无有效目标的环境单独拒绝，其他环境正常。旧模块、对应旧测试及未使用导入和变量已清理，不保留兼容空壳。通用位姿搜索及协同末端轨迹字段有实际调用者，继续保留。

85/87使用更正后的真实目标基线；旧87/87静止占位统计已撤回。保留合并前已有的其他工作区修改，未提交或推送Git。

[用户图册报告](/mnt/data2/yangfeihong/auto_open_sandboxes/base_route_opt_20261126T094519/visualization_20261126_trajectories/report_zh.md)保留22张图片，图示来自已验证的沙盒固定输入结果；工作区复核测量单列，未把图片重新标为工作区渲染。

[最终源码与SHA256清单](/mnt/data2/yangfeihong/auto_open_sandboxes/base_route_opt_20261126T094519/results/workspace_merge_final_source/manifest.json)与早期冻结源码分别保存。
