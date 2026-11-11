# 控制与采集时序

本说明适用于共享入口下的推门、拉门、外部抓取和背筐抓取。

## 控制周期

第 k 行观察对应 t[k]；该行动作在 [t[k], t[k+1]) 执行，post 状态对应 t[k+1]。

- 物理反馈：读取当前 Isaac Lab 刚体和关节数据。EE 位置、姿态、速度不沿用步进前的张量切片。
- 策略输入：推理前刷新本轮底盘指令、EE 目标和高度参考标志。不额外推进观测历史，不重复物理步进，也不推进机身滤波器。
- IK：步进前计算。状态字段 `ik_input_ee_jacobian_arm` 和 `ik_input_sim_time` 明确描述该次控制的输入，不能当成步进后的反馈。
- 接触：记录整个控制区间内的子步最大值。`sim_time_ns` 统一指向区间起点，同时保存 `interval_start_sim_time_ns` 和 `interval_end_sim_time_ns`。它不是瞬时接触样本。

## 相机时间

实际采集记录位于每个 episode 的 `camera_timing/chunk-000/episode_000000.jsonl`，每个视频帧、每个相机各一行：

- `frame_index`：视频帧索引。
- `camera`：数据集相机流名称。
- `source_sim_time_ns`：图像对应的物理状态时刻。回放时取 canonical 状态时间，而不是回放进程运行时间。
- `render_start_unix_ns`、`readback_end_unix_ns`：实测同步渲染调用开始和读回完成的 Unix 时钟。
- `render_start_monotonic_ns`、`readback_end_monotonic_ns`：对应的单调时钟，用于测量耗时，不受系统校时影响。

同组并行渲染的相机共享采集区间。这是渲染和读回的时间包络，不声称提供传感器曝光时刻。canonical 无图像，不生成虚构的图像采集记录。

开门历史字段 `base_image_capture_time_ns`、`wrist_image_capture_time_ns` 仅表示源状态仿真时间，不应解释为真实读回时间。统计字段改称 `max_camera_source_time_skew_ns`，不再把源状态对齐误称为实测相机同步误差。

official 回放生成新的相机时间文件，不修改原 canonical 的状态、动作或碰撞表。历史数据缺少明确接触区间时保留其原记录，不自动猜测或修正。

## 验证范围

离线回归覆盖多环境 EE 缓存更新、本轮策略指令可见性、历史不重复推进、接触区间写入、采集时钟及回放状态保持。未据此宣称闭环成功率不变；本轮未启动远程采集或大型仿真实验。

2026-11-10：上述时序专项及共享控制、采集、回放相关测试共 153 项通过；12 个修改的运行模块通过语法检查。
