# 1700–1703 抬起与完整抓取验收

四个 seed 全部完成“靠近 → 预抓取 → 张爪和前伸 → 双侧夹持 → 抬起 → 保持确认”，全部成功。四次正常运行均未掉落，无需重试。

## 本轮实现

- 抬起从上一帧实际发布的 EE 目标开始，位置、朝向连续；不把目标突然改成实测位置。
- 提前生成竖直抬起轨迹，保持水平位置和朝向；逐渐消除低处前伸阶段积累的高度补偿，在期望实际高度达到离地 30 cm 时将其归零。抬起期间不增加 EE 高度反馈。
- 保留物体中心与 EE 均离地至少 30 cm 的高度要求，物体相对本次夹持完成位置至少上升 10 cm，规划另外留出 12 mm 跟踪余量。
- 删除抬起后的侧向撤回。抬起到位后保持确认，连续通过 50 帧验收才判成功。
- 抬起或最后保持中确认脱落时，允许一次完整重试：张爪、将 EE 恢复到离地至少 30 cm、等待物体稳定，再按新姿态重新判断方向敏感性和抓法，重新计算站位，重新靠近、对准、前伸、夹持和抬起。第二次脱落或重试失败才判失败。

## 四个 seed 的实测结果

高度取最后一帧、相对于地面；物体高度指中心高度。抬升量相对本次抬起开始时的物体位置。

| Seed | 物体 | 最终物体高度 | 最终 EE 高度 | 物体抬升量 | 重试次数 | 结果 |
|---|---|---:|---:|---:|---:|---|
| 1700 | 柠檬 | 31.23 cm | 39.52 cm | 28.73 cm | 0 | 成功 |
| 1701 | 桃子 | 113.53 cm | 116.92 cm | 10.85 cm | 0 | 成功 |
| 1702 | 骰子 | 31.14 cm | 41.19 cm | 30.34 cm | 0 | 成功 |
| 1703 | 糖盒 | 31.14 cm | 41.03 cm | 26.49 cm | 0 | 成功 |

四次抬起的首帧指令与上一阶段最后指令的位置、朝向差均为零；整段抬起的水平指令位移为零，高度单调上升。期望实际高度达到 30 cm 后，残余补偿小于 0.001 mm（浮点误差）。每次最后均记录了 64 帧保持阶段，最后 50 帧连续通过。

## 四个完整视频

六视角拼图，1440×720、50 fps，每个画面保留 seed 和帧号。帧号从 0 开始。

### Seed 1700：柠檬

[打开视频](../datasets/pick/debug/auto_open_debug_pick_external_v1_seeds1700-1703_episodes4_six_camera_20261104T074431/six_camera_mosaics/seed1700_six_camera_mosaic.mp4) · 抬起开始帧 1457，最后保持帧 2117。

<video controls preload="metadata" width="960" src="../datasets/pick/debug/auto_open_debug_pick_external_v1_seeds1700-1703_episodes4_six_camera_20261104T074431/six_camera_mosaics/seed1700_six_camera_mosaic.mp4"></video>

### Seed 1701：桃子

[打开视频](../datasets/pick/debug/auto_open_debug_pick_external_v1_seeds1700-1703_episodes4_six_camera_20261104T074431/six_camera_mosaics/seed1701_six_camera_mosaic.mp4) · 抬起开始帧 1060，最后保持帧 1342。

<video controls preload="metadata" width="960" src="../datasets/pick/debug/auto_open_debug_pick_external_v1_seeds1700-1703_episodes4_six_camera_20261104T074431/six_camera_mosaics/seed1701_six_camera_mosaic.mp4"></video>

### Seed 1702：骰子

[打开视频](../datasets/pick/debug/auto_open_debug_pick_external_v1_seeds1700-1703_episodes4_six_camera_20261104T074431/six_camera_mosaics/seed1702_six_camera_mosaic.mp4) · 抬起开始帧 1482，最后保持帧 2262。

<video controls preload="metadata" width="960" src="../datasets/pick/debug/auto_open_debug_pick_external_v1_seeds1700-1703_episodes4_six_camera_20261104T074431/six_camera_mosaics/seed1702_six_camera_mosaic.mp4"></video>

### Seed 1703：糖盒

[打开视频](../datasets/pick/debug/auto_open_debug_pick_external_v1_seeds1700-1703_episodes4_six_camera_20261104T074431/six_camera_mosaics/seed1703_six_camera_mosaic.mp4) · 抬起开始帧 1280，最后保持帧 1951。

<video controls preload="metadata" width="960" src="../datasets/pick/debug/auto_open_debug_pick_external_v1_seeds1700-1703_episodes4_six_camera_20261104T074431/six_camera_mosaics/seed1703_six_camera_mosaic.mp4"></video>

## 掉落重试验证

另外使用 seed 1701 做了一次真实物理掉落测试：仅在第一次抬起时，通过独立测试进程主动打开夹爪，让桃子脱离夹持。没有重置场景或重新摆放物体，正式实现不包含这个测试注入。

- 第 1152 帧进入掉落恢复；第 1198 帧恢复验收结束，EE 高度 110.24 cm，物体最近 30 帧最大速度仅 1.09 mm/s。
- 随后使用稳定后的实际位置和朝向重新判断：俯视长短轴比约 1.048，方向不敏感；顶部高约 105.66 cm，选择水平侧抓。
- 重新靠近 → 预抓取 → 前伸 → 夹持 → 抬起 → 保持确认，完整走完；**重试次数 1，最终成功**。第二次物体实际抬升 10.88 cm。
- 测试覆盖第二次脱落直接失败的分支；本次物理实验验证的是第一次脱落后的完整重试成功。

[重试校验记录](../datasets/pick/debug/auto_open_debug_pick_external_v1_seeds1701-1701_episodes1_six_camera_20261104T075625/retry_checks.json) · [完整控制指标](../datasets/pick/debug/auto_open_debug_pick_external_v1_seeds1701-1701_episodes1_six_camera_20261104T075625/lift_continuity_and_retry_metrics.json) · [重试视频](../datasets/pick/debug/auto_open_debug_pick_external_v1_seeds1701-1701_episodes1_six_camera_20261104T075625/six_camera_mosaics/seed1701_six_camera_mosaic.mp4)

<video controls preload="metadata" width="960" src="../datasets/pick/debug/auto_open_debug_pick_external_v1_seeds1701-1701_episodes1_six_camera_20261104T075625/six_camera_mosaics/seed1701_six_camera_mosaic.mp4"></video>

## 检查与证据

- [连续性、高度、保持与重试实测](../datasets/pick/debug/auto_open_debug_pick_external_v1_seeds1700-1703_episodes4_six_camera_20261104T074431/lift_continuity_and_retry_metrics.json)
- [视频完整解码核对](../datasets/pick/debug/auto_open_debug_pick_external_v1_seeds1700-1703_episodes4_six_camera_20261104T074431/record_video_checks.json)
- [四个完整流程的数据验收报告](../datasets/pick/debug/auto_open_debug_pick_external_v1_seeds1700-1703_episodes4_six_camera_20261104T074431/acceptance_report.json)

[相关回归测试](../artifacts/lift_retry_validation/delivery_regression_tests.log) 73 项通过（含低处 EE 恢复测试）；[代码检查](../artifacts/lift_retry_validation/final_lint.log)通过。修改保留在工作区，未暂存、未提交，任务开始前的暂存内容保持原样。预抓取规则、前伸深度选择、闭合反馈和低层控制器没有改动。

[工作区与运行版本核对](../artifacts/lift_retry_validation/workspace_and_runtime_audit.json)：暂存区校验值与任务开始时一致；运行版本与交付版本的唯一区别是 dataset.py 的导入排序。
