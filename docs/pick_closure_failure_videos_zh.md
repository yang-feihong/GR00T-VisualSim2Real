# 闭合接触不稳定：canonical 失败样本视频

外部选 seed 80、102，筐内选 seed 126、98，均来自400 seed实验最后一轮保存的 canonical 数据。直接恢复原记录中的机器人、物体和干扰物状态补图，没有重新执行控制策略或物理仿真，没有改变原实验结果。视频使用当前六视角相机布局。

视频为50 fps、1440×840。每帧标出 seed、原 canonical 帧号、记录时间、当前阶段、两侧瞬时接触力、每侧力要求，以及最近15帧夹爪关节位置变化范围。每个画面也有原始帧号。

注意：视频显示的是该帧的瞬时接触力；原验收还使用接触记忆、双侧接触关系、机械臂稳定等条件。下表“最长连续合格”直接取原实验验收记录，不是根据视频显示的两个力值推断。

| 样本 | 每侧要求 | 两侧力峰值 | 全部条件同时满足最长帧数（要求10帧） | 最后一次闭合期间物体水平位移 |
|---|---:|---:|---:|---:|
| 外部 80：李子 | 7.16N | 17.48 / 18.59N | 6 | 19.4mm |
| 外部 102：面霜罐 | 4.88N | 17.43 / 31.39N | 4 | 26.3mm |
| 筐内 126：梨 | 5.04N | 17.83 / 17.46N | 9 | 34.6mm |
| 筐内 98：橡胶玩具 | 3.65N | 13.26 / 9.41N | 8 | 5.5mm |

## 四个视频

### 外部 80：李子

[双侧受力完整曲线及8–10秒逐帧放大图](../artifacts/pick_closure_failure_replay_20261104/external_80/bilateral_force_curve.png) · [50Hz原始数值CSV](../artifacts/pick_closure_failure_replay_20261104/external_80/bilateral_force_samples.csv)。蓝色为固定夹指，橙色为活动夹指；红虚线为代码设定的7.16N阈值。

前3秒展示闭合前的前伸末段，之后完整保留约24秒的闭合过程，直到原实验超时。

[打开视频](../artifacts/pick_closure_failure_replay_20261104/external_80/external_80_closure_six.mp4)

<video controls preload="metadata" width="1100" src="../artifacts/pick_closure_failure_replay_20261104/external_80/external_80_closure_six.mp4"></video>

### 外部 102：面霜罐

部分视角被家具遮挡，建议同时对照下方曲线；外部80和筐内126的近景更清楚。

前3秒展示闭合前的前伸末段，之后完整保留约24秒的闭合过程，直到原实验超时。

[打开视频](../artifacts/pick_closure_failure_replay_20261104/external_102/external_102_closure_six.mp4)

<video controls preload="metadata" width="1100" src="../artifacts/pick_closure_failure_replay_20261104/external_102/external_102_closure_six.mp4"></video>

### 筐内 126：梨

前3秒展示闭合前的前伸末段，之后完整保留约24秒的闭合过程，直到原实验超时。

[打开视频](../artifacts/pick_closure_failure_replay_20261104/basket_126/basket_126_closure_six.mp4)

<video controls preload="metadata" width="1100" src="../artifacts/pick_closure_failure_replay_20261104/basket_126/basket_126_closure_six.mp4"></video>

### 筐内 98：橡胶玩具

该样本首次闭合通过，保持阶段脱落后重试；视频保留首次闭合、抬起、脱落、恢复和第二次闭合。**重点看视频21.56秒以后（原帧1300起）的第二次闭合**，最终在闭合阶段超时。表中数据对应最后一次闭合。

[打开视频](../artifacts/pick_closure_failure_replay_20261104/basket_98/basket_98_closure_six.mp4)

<video controls preload="metadata" width="1100" src="../artifacts/pick_closure_failure_replay_20261104/basket_98/basket_98_closure_six.mp4"></video>

## 接触力与稳定性对照

左列为两侧瞬时接触力，红虚线为该物体每侧的夹持力要求。右列为最近15帧夹爪位置变化范围，红虚线为0.002rad验收上限。筐内98只画最后一次闭合。

![接触力和夹爪稳定性](../artifacts/pick_closure_failure_replay_20261104/closure_force_and_stability.png)

## 六视角名称

视频中的 `base_0_rgb` 是头部相机，`left_wrist_0_rgb` 是腕部相机。`robot_top_diagnostic` 是机器狗/背筐俯视，`robot_rear_diagnostic` 实际是机器狗/背筐侧视。外部的 `object_side_diagnostic`、`object_top_diagnostic` 是物体侧视和俯视；筐内分别对应背筐侧上方、后上方。

## 来源及一致性记录

- 外部：`auto_open_pick_external_v1_seeds0-199_canonical_no_camera_20261104T165520`。
- 筐内：`auto_open_pick_basket_v1_seeds0-199_canonical_no_camera_20261104T165522`。
- [逐样本统计](../artifacts/pick_closure_failure_replay_20261104/analysis.json)。
- 各视频旁的 `verification.json` 保存原记录SHA256、实际补图帧区间、状态恢复最大误差及物理步数，补图前后核对原始记录未改变。

## 补图验证结果

四个视频共6332帧，全部逐帧解码通过，均为1440×840、50 fps。三个视频各27.02秒，筐内98为45.58秒。抽检状态恢复最大误差小于3×10⁻⁷，补图循环没有执行物理步；四份源控制记录、场景描述及总结文件的SHA256前后保持一致。

[视频完整性及源文件核对结果](../artifacts/pick_closure_failure_replay_20261104/video_validation.json)
