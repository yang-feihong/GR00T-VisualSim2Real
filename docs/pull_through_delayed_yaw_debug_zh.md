# 拉门1704–1707：前肩进入门框后转向

## 结果

2026-11-03，正式共享入口debug，四卡各一环境、六视角、完整拉门。严格通过4/4，异常环境接触0，穿透超限0，无底盘或机械臂短程往返。采集1011秒（16分51秒），视频拼接另计。未运行新的1000seed，不据此更新大批次成功率或部署远程。

本轮唯一新增控制改动：拉门THROUGH对准轨迹先保持入口yaw沿墙横移，靠墙前肩A的参考位置进入门框开口后才开始旋转；肩部墙距不变，对准期间保持已有收臂姿态，中心线前进段才开始展开middle。路点间不增加验收或等待。参考轨迹的约束不等同于实际物理状态的硬约束。

| Seed | 严格验收 | 帧数 | 仿真时长 | 异常环境接触 | 最终门角 |
|---|---|---:|---:|---:|---:|
| 1704 | 通过 | 2807 | 56.14秒 | 0 | 115.24度 |
| 1705 | 通过 | 2892 | 57.84秒 | 0 | 106.53度 |
| 1706 | 通过 | 2876 | 57.52秒 | 0 | 150.00度 |
| 1707 | 通过 | 2854 | 57.08秒 | 0 | 131.25度 |

[完整验收记录](../datasets/auto_open/debug/auto_open_debug_pull_v1_seeds1704-1707_episodes4_six_camera_20261103T092550/acceptance_report.json)

## 六视角视频

### Seed 1704

<video controls width="960" preload="metadata" src="../datasets/auto_open/debug/auto_open_debug_pull_v1_seeds1704-1707_episodes4_six_camera_20261103T092550/six_camera_mosaics/seed1704_six_camera_mosaic.mp4"></video>

### Seed 1705

<video controls width="960" preload="metadata" src="../datasets/auto_open/debug/auto_open_debug_pull_v1_seeds1704-1707_episodes4_six_camera_20261103T092550/six_camera_mosaics/seed1705_six_camera_mosaic.mp4"></video>

### Seed 1706

<video controls width="960" preload="metadata" src="../datasets/auto_open/debug/auto_open_debug_pull_v1_seeds1704-1707_episodes4_six_camera_20261103T092550/six_camera_mosaics/seed1706_six_camera_mosaic.mp4"></video>

### Seed 1707

<video controls width="960" preload="metadata" src="../datasets/auto_open/debug/auto_open_debug_pull_v1_seeds1704-1707_episodes4_six_camera_20261103T092550/six_camera_mosaics/seed1707_six_camera_mosaic.mp4"></video>
