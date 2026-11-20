# 门缝离线重算动态调度

所有机器共用一个HTTP队列，不能各开独立队列。每张卡运行一个常驻worker；模型按机器人关节拓扑缓存，任务可跨参考状态和左右侧领取。默认64个站位一块、收尾8个站位一块；队列为空时，运行超过30秒的慢块可撤销租约并拆到单站位。旧父任务在下一次高度/深度检查点停止，不能把旧结果重复计入。

保留原提前停止：每侧25个参考状态、至少24个通过，左右取交集；未计算项保持未知。某站位所有起始门角的交集已确定后，后续参考状态直接跳过。它不会改变逐门角可行性或安全检查，也不将轨迹搜索添加到站位谓词。

启动前用当前项目Python生成配置；本例假设代码及离线输入使用既定容器路径，`/output/run`为新目录：

```bash
python -m gr00t.rl.auto_open.gap_recompute.prepare \
  --builder-dir /mnt/data2/yangfeihong/auto_open_sandboxes/pull_gap_yaw_planning_20261119/gap_stance_consistency_execution \
  --output /output/run --workers 32
python -m gr00t.rl.auto_open.gap_recompute.server \
  --config /output/run/config.json --output /output/run --host 0.0.0.0 --port 8879
```

每个远端GPU容器使用完全相同的源码/输入快照，暴露一张GPU，启动：

```bash
python -m gr00t.rl.auto_open.gap_recompute.worker \
  --url http://COORDINATOR:8879 \
  --builder-dir /mnt/data2/yangfeihong/auto_open_sandboxes/pull_gap_yaw_planning_20261119/gap_stance_consistency_execution \
  --name HOST-GPU-ID --device cuda:0
```

worker容器由部署层按失败重启；GPU或网络进程退出后，队列120秒租约到期会将任务重新分配。单任务最多3次尝试，耗尽会明确进入failed，不伪装成完成。源指纹错误直接拒绝；应修正部署，不能关闭校验。队列和已验收结果都在协调器持久目录中，协调器恢复后不重复计入已完成任务。

`GET /status`显示待领、运行、拆分、完成、失败任务数，以及已完成判定的站位数。每次结果接收验证源指纹、任务/租约、坐标、起始门角及存在性证据。只在整个站位域都已获得充分证据后运行：

```bash
python -m gr00t.rl.auto_open.gap_recompute.finalize \
  --run-dir /output/run \
  --builder-dir /mnt/data2/yangfeihong/auto_open_sandboxes/pull_gap_yaw_planning_20261119/gap_stance_consistency_execution
```

汇总会重新核对全部已接收分片及数据库观察，产出`joint_intersection.npz`和`result_summary.json`。不会覆盖已有正式站位表；发布仍需检查新结果。

## 当前四档条件：真实净门缝

新建配置默认采用 `condition_type=free_jamb_clearance_m`，四档为
`0.08、0.12、0.16、0.20m`，测量高度为离地 `1.0m`。
量的是**当前启用的门板与自由端门框碰撞表面之间的最近水平距离**。
离线标准门使用其实际解析几何；运行时从已加载 USD 的启用 Mesh/Cube
提取截面（VLNVerse 使用 native CAD 的 panel_body/frame 归属），以实时门角
旋转缓存的门板截面。缺失截面返回未知，不用名义开口代替。

`prepare` 调用共享 `gap_clearance.py`，固定典型门宽 **0.90m**，反求达到四档净间隙的
起始门角，并把这些精确边界加入逐门角计算轴。worker、server、finalize
共用 `conditions.condition_valid`，按该典型门宽对应的起始角归约，不再执行多门宽遍历或交集。
`width_policy=typical_offline_actual_runtime` 明确它是站位先验；运行时仍按
实际门宽进行预计算，不能把典型门宽结果称为全门宽通过证书。
队列的四个判定条件也已对应真实净间隙，不能使用旧门角条件的提前停止结果
直接当成新的四档判定。

旧目录、旧配置、旧结果仍保持原有含义；新任务必须使用新目录。
**这些代码改动不会启动计算，也不会覆盖正式站位表。**

若只读取此前已算出的逐门角场进行新条件汇总，可一次性执行：

```bash
python -m gr00t.rl.auto_open.gap_recompute.aggregate_clearance \
  --run-dir /output/previous_run --output /output/actual_clearance_preview
```

汇总只读旧数据库和结果，另写 `clearance_aggregate.json/npz`。边界没有精确
样本时，仅用更早门角的成功证据证明通过，用更晚门角的失败证据证明失败；
中间证据不足保留未知。输出沿用旧字段的来源指纹，不冒充当前代码重算。

运行时的 `gap_stance_sampling` 支持新条件表字段：
`condition_type`、`condition_clearance_m`、`measurement_height_m`、
`train_rates_by_clearance`、`terminal_angle_deg`。新表必须传入实测净间隙，
绝不会退回门角或 `W*sin(theta)`。已发布的旧门角表保持原语义，待新结果生成
后才能发布真实净间隙表；旧表不会仅改名称就被当作新表。

当前默认门宽数从 12 个减为 1 个；宽度维计算量约为原来的 1/12。
历史多门宽字段的只读汇总仍保留兼容性，不影响新任务的单门宽设置。
