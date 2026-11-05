# AutoOpen 400 seed复测：主要失败六视角视频

本轮推、拉各200 seed，范围均为1700–1899。严格成功率：**推门156/200（78.0%），拉门135/200（67.5%）**。完整分布见[当前验收报告](auto_open_gpu_batch_status_zh.md)。

本页只选主要问题，共6个样本。已知APPROACH阶段夹爪碰把手不再补录；较少的超速、拨开无进展和零散接触只在报告统计。

全部视频从本轮canonical原始状态恢复机器人、关节和门；沿用原场景USD快照并校验，**不推进物理、不调用控制器/FSM**。本轮已包含夹爪方向修复、60cm推板候选圆、最多3次推板及±1cm松爪高度补偿。视频没有应用额外控制修改，失败数据保留拒收状态。

六视角排列：上排为腕部、机身前视、机器人俯视；下排为把手侧视、把手俯视、门口全景。顶部标明原始frame、仿真时间、阶段和门角。均按原仿真时间正常速度播放。

## 本轮选取范围

| 主要问题 | 本轮数量 | 视频代表 |
| --- | ---: | --- |
| 推门首次站位碰门 | 14条首次异常事件：腕部8、活动指6 | 1824、1741 |
| 推门前往推板点的路径规划失败 | 12条FSM失败 | 1704 |
| 推门初始开缝验收超时 | 9条FSM失败 | 1711 |
| 拉门第3次推板结束仍未达标 | 18条FSM失败 | 1836 |
| 拉门机械臂目标短时往返 | 15条首要严格拒收 | 1710 |

这些统计口径不同，且可能重叠，不能相加。拉门也有6条推板路径规划失败，本页不为相同阶段再增加代表；其余类型见总报告。

## 推门：首次站位时活动指碰门，seed 1741

左门轴。首次异常发生在frame **1551**（31.02s），活动指`gripperMover`碰门板，接触力约**338.6N**，视频约4.48s。仍处于首次站位，随后门被顶开；阶段结束时门角约67.39°，机身线速度、门速和稳定窗口未满足，最终站位超时。

原始帧区间`[1327, 1827)`，25fps，10.00秒。

[打开六视角视频](../artifacts/auto_open_canonical_400_retest_20261104/videos/push_station/push_station_finger_seed1741_six.mp4)

[![1741预览](../artifacts/auto_open_canonical_400_retest_20261104/videos/push_station/push_station_finger_seed1741_preview.jpg)](../artifacts/auto_open_canonical_400_retest_20261104/videos/push_station/push_station_finger_seed1741_six.mp4)

## 推门：首次站位时腕部碰门，seed 1824

右门轴。首次异常发生在frame **1609**（32.18s），腕部`link06`碰门板，视频约5.14s；最终首次站位验收超时。与上一例合起来覆盖本轮首次站位碰门的两种主要接触部位。

原始帧区间`[1352, 1852)`，25fps，10.00秒。

[打开六视角视频](../artifacts/auto_open_canonical_400_retest_20261104/videos/push_station/push_station_wrist_seed1824_six.mp4)

[![1824预览](../artifacts/auto_open_canonical_400_retest_20261104/videos/push_station/push_station_wrist_seed1824_preview.jpg)](../artifacts/auto_open_canonical_400_retest_20261104/videos/push_station/push_station_wrist_seed1824_six.mp4)

## 推门：推板路径规划失败，seed 1704

右门轴。首次站位完成后，前往推板点的规划失败，最后记录frame **1771**（35.42s），门角约9.19°。程序检查648条到位候选路径，648条均未通过起点门板净空检查，最终没有接受任何路径。本样本没有异常接触记录。

视频展示失败前的站位和结束状态；候选路径被拒绝的原因由同一条metadata中的`panel_arrival_path_inverse`诊断确认。

原始帧区间`[1500, 1772)`，25fps，5.44秒。

[打开六视角视频](../artifacts/auto_open_canonical_400_retest_20261104/videos/push_other/push_contact_plan_seed1704_six.mp4)

[![1704预览](../artifacts/auto_open_canonical_400_retest_20261104/videos/push_other/push_contact_plan_seed1704_preview.jpg)](../artifacts/auto_open_canonical_400_retest_20261104/videos/push_other/push_contact_plan_seed1704_six.mp4)

## 推门：初始开缝后验收超时，seed 1711

左门轴。`OPEN_DOOR_WITH_HANDLE`持续900帧，约18秒，最后记录frame **1813**（36.26s）。门角已达9.93°，但末帧锁舌缩回约**19.912mm**，没有满足此阶段持续释放的**20mm**条件，稳定释放窗口未完成，因此超时。本样本没有异常接触记录。

此处20mm属于初始开缝阶段的持续释放条件，与压把手阶段的21mm加随机增量分别记录。

原始帧区间`[814, 1814)`，25fps，20.00秒，覆盖完整初始开缝阶段。

[打开六视角视频](../artifacts/auto_open_canonical_400_retest_20261104/videos/push_other/push_initial_open_seed1711_six.mp4)

[![1711预览](../artifacts/auto_open_canonical_400_retest_20261104/videos/push_other/push_initial_open_seed1711_preview.jpg)](../artifacts/auto_open_canonical_400_retest_20261104/videos/push_other/push_initial_open_seed1711_six.mp4)

## 拉门：首次拨开加两次推板后仍未达标，seed 1836

右门轴。视频覆盖三次动作及中间收臂、换站全过程：

| 次数 | 动作 | 原始帧区间 | 动作末帧门角 |
| --- | --- | --- | ---: |
| 1 | 首次拨开PRY_DOOR_OPEN | 2138–2298 | 31.59° |
| 2 | 第一次后续推板 | 2740–2763 | 40.15° |
| 3 | 第二次后续推板 | 3133–3157 | 42.48° |

最后frame **3158**（63.16s）记为FAILURE，门角约42.60°；门板与机身穿门投影间隙约**−52.35cm**，未满足至少+10cm的开门验收，因此以`panel_push_goal_not_reached_after_3_attempts`失败。此前收臂时门仍有惯性转动，表中仅列动作自身末帧角度。

原验收把最后FAILURE帧的腕部/门板接触列为首要拒收；本例的FSM终止原因是三次仍未达标。上轮同seed出现35次推板循环，本轮总计3次后结束，不再继续循环。

原始帧区间`[2038, 3159)`，每5帧取1帧，10fps，22.50秒。

[打开六视角视频](../artifacts/auto_open_canonical_400_retest_20261104/videos/pull_main/pull_three_attempts_seed1836_six.mp4)

[![1836预览](../artifacts/auto_open_canonical_400_retest_20261104/videos/pull_main/pull_three_attempts_seed1836_preview.jpg)](../artifacts/auto_open_canonical_400_retest_20261104/videos/pull_main/pull_three_attempts_seed1836_six.mp4)

## 拉门：推板转收臂时目标短时往返，seed 1710

左门轴。FSM最终完成，但严格验收拒收。收臂开始的frame **2645**（52.90s）出现joint4目标变化约**0.1013rad，即5.80°**，frame **2650**返回，间隔**100ms**。事件位于视频约2.84s。原始记录没有异常接触。

短时往返按关节目标指令记录判定；视频用于观察相应的实际执行动作，不能仅凭画面认定目标指令合格。

原始帧区间`[2503, 2903)`，25fps，8.00秒。

[打开六视角视频](../artifacts/auto_open_canonical_400_retest_20261104/videos/pull_main/pull_arm_return_seed1710_six.mp4)

[![1710预览](../artifacts/auto_open_canonical_400_retest_20261104/videos/pull_main/pull_arm_return_seed1710_preview.jpg)](../artifacts/auto_open_canonical_400_retest_20261104/videos/pull_main/pull_arm_return_seed1710_six.mp4)

## 来源与完整性

- 推门源：`datasets/auto_open/canonical/auto_open_v1_seeds1700-1899_canonical_no_camera_20261104T233528`
- 拉门源：`datasets/auto_open/canonical/auto_open_v1_seeds1700-1899_canonical_no_camera_20261104T233548`
- [本轮失败统计和逐条诊断](../artifacts/auto_open_canonical_400_retest_20261104/analysis.json)
- [推门站位逐帧来源](../artifacts/auto_open_canonical_400_retest_20261104/videos/push_station/replay_manifest.json) · [视频完整性](../artifacts/auto_open_canonical_400_retest_20261104/videos/push_station/video_verification.json)
- [推门规划/开缝逐帧来源](../artifacts/auto_open_canonical_400_retest_20261104/videos/push_other/replay_manifest.json) · [视频完整性](../artifacts/auto_open_canonical_400_retest_20261104/videos/push_other/video_verification.json)
- [拉门逐帧来源](../artifacts/auto_open_canonical_400_retest_20261104/videos/pull_main/replay_manifest.json) · [视频完整性](../artifacts/auto_open_canonical_400_retest_20261104/videos/pull_main/video_verification.json)

每组manifest记录原始audit的SHA256、逐帧索引、相机列表、原场景校验和零物理步回放声明；视频完整性报告记录完整解码帧数、帧率、时长、六个画面的抽样哈希及视频SHA256。失败样本始终留在原拒收位置，未改写原数据或验收结果。
