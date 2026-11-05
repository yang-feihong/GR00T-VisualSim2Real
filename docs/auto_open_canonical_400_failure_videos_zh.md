# AutoOpen 本轮 canonical：典型失败与长耗时六视角视频

日期：2026-11-04。源数据为本轮推、拉各200条canonical，seed 1700–1899。成功率与失败分布见[当前验收报告](auto_open_gpu_batch_status_zh.md)。

视频逐帧写入canonical记录的底盘、机械臂、四足、夹爪及门关节状态，再补六视角画面；回放过程中不推进物理、不调用策略或FSM。保留原场景USD快照并校验，失败样本仍是失败样本，不进入正式数据发布。

本页源轨迹使用原松爪目标H，未应用后来新增的左门轴H+1cm、右门轴H−1cm补偿；这些视频用于分析原问题，不能作为新补偿的效果验证。

六视角排列：上排为腕部、机身前视、机器人俯视；下排为门把手侧视、门把手俯视、门口全景。画面顶部标注原始frame、仿真时间、阶段和门角；按标注时间正常速度播放。

## 推门：首次推板站位

### Seed 1715

左门轴；首次站位过程中夹爪活动指碰门板，首事件frame 1598（31.96s，视频约4.66s）。结束时门速仍未满足低转速条件，站位验收超时。

原始帧区间：`[1365, 1865)`，仿真时间约27.30–37.30秒；视频10.00秒、25fps。

[打开六视角视频](../artifacts/door_canonical_400_20261104_videos/push/push_first_station_seed1715_six.mp4)

[![Seed 1715 六视角预览](../artifacts/door_canonical_400_20261104_videos/push/push_first_station_seed1715_preview.jpg)](../artifacts/door_canonical_400_20261104_videos/push/push_first_station_seed1715_six.mp4)

### Seed 1717

右门轴；首次站位过程中腕部link06碰门板，首事件frame 1598（31.96s，视频约5.16s）。结束时门速仍未满足低转速条件，站位验收超时。

原始帧区间：`[1340, 1840)`，仿真时间约26.80–36.80秒；视频10.00秒、25fps。

[打开六视角视频](../artifacts/door_canonical_400_20261104_videos/push/push_first_station_seed1717_six.mp4)

[![Seed 1717 六视角预览](../artifacts/door_canonical_400_20261104_videos/push/push_first_station_seed1717_preview.jpg)](../artifacts/door_canonical_400_20261104_videos/push/push_first_station_seed1717_six.mp4)

### Seed 1824

右门轴；首次站位过程中腕部link06碰门板，首事件frame 1616（32.32s，视频约5.14s）。结束时站位未就绪，机身线速度、角速度及门速仍未满足要求。

原始帧区间：`[1359, 1859)`，仿真时间约27.18–37.18秒；视频10.00秒、25fps。

[打开六视角视频](../artifacts/door_canonical_400_20261104_videos/push/push_first_station_seed1824_six.mp4)

[![Seed 1824 六视角预览](../artifacts/door_canonical_400_20261104_videos/push/push_first_station_seed1824_preview.jpg)](../artifacts/door_canonical_400_20261104_videos/push/push_first_station_seed1824_six.mp4)

[逐帧来源与回放记录](../artifacts/door_canonical_400_20261104_videos/push/replay_manifest.json) · [视频完整性检查](../artifacts/door_canonical_400_20261104_videos/push/video_verification.json)

## 拉门：耗时异常

### Seed 1836

完整记录320.00秒，推板35次，最终耗尽16000步总预算；失败阶段为FOLLOW_WALL_TO_PANEL。视频截取最后40秒，可观察反复推板、收臂和重新站位。doorOpenLR=-1。 最后40秒门角仅净增加0.0520度，范围46.407–46.459度。

原始帧区间：`[14000, 16000)`，仿真时间约280.00–320.00秒；视频40.00秒、10fps。

[打开六视角视频](../artifacts/door_canonical_400_20261104_videos/pull_slow/pull_slow_seed1836_six.mp4)

[![Seed 1836 六视角预览](../artifacts/door_canonical_400_20261104_videos/pull_slow/pull_slow_seed1836_preview.jpg)](../artifacts/door_canonical_400_20261104_videos/pull_slow/pull_slow_seed1836_six.mp4)

### Seed 1868

完整记录320.00秒，推板35次，最终耗尽16000步总预算；失败阶段为STOW_ARM_AFTER_PULL。视频截取最后40秒，可观察反复推板、收臂和重新站位。doorOpenLR=1。 最后40秒门角仅净增加0.0094度，范围45.025–45.035度。

原始帧区间：`[14000, 16000)`，仿真时间约280.00–320.00秒；视频40.00秒、10fps。

[打开六视角视频](../artifacts/door_canonical_400_20261104_videos/pull_slow/pull_slow_seed1868_six.mp4)

[![Seed 1868 六视角预览](../artifacts/door_canonical_400_20261104_videos/pull_slow/pull_slow_seed1868_preview.jpg)](../artifacts/door_canonical_400_20261104_videos/pull_slow/pull_slow_seed1868_six.mp4)

[逐帧来源与回放记录](../artifacts/door_canonical_400_20261104_videos/pull_slow/replay_manifest.json) · [视频完整性检查](../artifacts/door_canonical_400_20261104_videos/pull_slow/video_verification.json)

## 拉门：主要失败

### Seed 1721

靠近把手阶段夹爪活动指碰到把手，首事件frame 257（5.14s），力约71.4N。代表本轮13条靠近阶段接触拒收；视频中约2秒发生首事件。

原始帧区间：`[157, 657)`，仿真时间约3.14–13.14秒；视频10.00秒、25fps。

[打开六视角视频](../artifacts/door_canonical_400_20261104_videos/pull_failure/pull_failure_seed1721_six.mp4)

[![Seed 1721 六视角预览](../artifacts/door_canonical_400_20261104_videos/pull_failure/pull_failure_seed1721_preview.jpg)](../artifacts/door_canonical_400_20261104_videos/pull_failure/pull_failure_seed1721_six.mp4)

### Seed 1710

FSM完成，但因机械臂目标短时往返被严格拒收。STOW_ARM_AFTER_PULL阶段，frame 2777的joint4目标变化约3.84度，在frame 2781返回，间隔80ms。代表本轮11条此类拒收；判据来自目标记录，视频用于查看对应执行状态。

原始帧区间：`[2677, 3177)`，仿真时间约53.54–63.54秒；视频10.00秒、25fps。

[打开六视角视频](../artifacts/door_canonical_400_20261104_videos/pull_failure/pull_failure_seed1710_six.mp4)

[![Seed 1710 六视角预览](../artifacts/door_canonical_400_20261104_videos/pull_failure/pull_failure_seed1710_preview.jpg)](../artifacts/door_canonical_400_20261104_videos/pull_failure/pull_failure_seed1710_six.mp4)

### Seed 1778

打开初始门缝验收超时，结束时锁舌持续释放条件和慢速确认窗口未通过。代表本轮8条初始开缝超时；片段覆盖整个初始开缝阶段。

原始帧区间：`[777, 1727)`，仿真时间约15.54–34.54秒；视频19.00秒、25fps。

[打开六视角视频](../artifacts/door_canonical_400_20261104_videos/pull_failure/pull_failure_seed1778_six.mp4)

[![Seed 1778 六视角预览](../artifacts/door_canonical_400_20261104_videos/pull_failure/pull_failure_seed1778_preview.jpg)](../artifacts/door_canonical_400_20261104_videos/pull_failure/pull_failure_seed1778_six.mp4)

[逐帧来源与回放记录](../artifacts/door_canonical_400_20261104_videos/pull_failure/replay_manifest.json) · [视频完整性检查](../artifacts/door_canonical_400_20261104_videos/pull_failure/video_verification.json)

## 数据分析证据

- [推门分阶段失败与规划诊断](../artifacts/door_baseline_validation/push_200_20261104_analysis.json)
- [推门左右门轴松爪高度实测](../artifacts/door_baseline_validation/push_200_20261104_release_heights.json)
- [拉门四条超长循环的完整阶段时长与逐次门角](../artifacts/door_baseline_validation/pull_200_20261104_slow_analysis.json)
