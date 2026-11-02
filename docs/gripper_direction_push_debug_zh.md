# 当前夹爪控制：推门四 seed debug

## 结果

2026-11-03，提交`5a67059`，正式共享debug入口，四卡各一环境，六视角、physical记录。未修改运行源码或验收条件。

**抓取把手4/4通过，完整流程4/4运行完成；修正旧目标检查后，原始审计数据重验4/4通过。**

| Seed | 抓把手验收 | 验收末帧接触峰值 | 异常环境接触 | 完整流程 |
| --- | --- | ---: | ---: | --- |
| 1700 | 连续10帧满足 | 13.61 N | 0 | 完成 |
| 1701 | 连续10帧满足 | 18.32 N | 0 | 完成 |
| 1702 | 连续10帧满足 | 20.65 N | 0 | 完成 |
| 1703 | 连续10帧满足 | 16.23 N | 0 | 完成 |

采集耗时862秒（14分22秒），不包含随后六视角拼接时间。

握把沿用原标准：双侧近期接触、相对接触几何、关节速度低于0.08rad/s、峰值接触力不超过50N、门板间隙至少5mm，连续满足10帧。

## 数据拒收原因

首次验收四条仅有同一个拒收原因：`grasp_hold_high_level_target_not_zero`。

首次验收时`auto_open_writer.py`要求`GRASP_HANDLE`、`PRESS_HANDLE`、`OPEN_DOOR_WITH_HANDLE`全部帧发布的夹爪目标都为零，与授权的高层0.8rad/s渐进闭合不兼容。随后按用户要求修正：抓取阶段允许非正且不反向打开的渐进指令；压把手和带把手开门仍要求零目标。

用户要求重新验收后，从四条原始Parquet审计和接触记录重新计算全部物理、阶段边界检查，四条均无拒收原因；未变更的其他检查保留首次验收结果。没有重跑仿真，也没有改写原始数据、搬出隔离目录或重建原先未保存的训练Parquet。独立结果及源文件SHA256保存在数据目录的`revalidation_report.json`，原`acceptance_report.json`保留首次0/4结果以便追溯。

## 六视角视频

### Seed 1700

<video controls preload="metadata" width="100%" src="../datasets/auto_open/debug/auto_open_debug_push_v1_seeds1700-1703_selected4_episodes0_six_camera_20261103T122155/six_camera_mosaics/seed1700_six_camera_mosaic.mp4"></video>

### Seed 1701

<video controls preload="metadata" width="100%" src="../datasets/auto_open/debug/auto_open_debug_push_v1_seeds1700-1703_selected4_episodes0_six_camera_20261103T122155/six_camera_mosaics/seed1701_six_camera_mosaic.mp4"></video>

### Seed 1702

<video controls preload="metadata" width="100%" src="../datasets/auto_open/debug/auto_open_debug_push_v1_seeds1700-1703_selected4_episodes0_six_camera_20261103T122155/six_camera_mosaics/seed1702_six_camera_mosaic.mp4"></video>

### Seed 1703

<video controls preload="metadata" width="100%" src="../datasets/auto_open/debug/auto_open_debug_push_v1_seeds1700-1703_selected4_episodes0_six_camera_20261103T122155/six_camera_mosaics/seed1703_six_camera_mosaic.mp4"></video>

原始数据及逐帧验收记录：`datasets/auto_open/debug/auto_open_debug_push_v1_seeds1700-1703_selected4_episodes0_six_camera_20261103T122155`。
