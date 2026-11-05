# 背筐取物：1700–1703 倾斜避碰复测

**1700–1703 均已有完整成功结果；1702 在首次脱落后，使用一次重试成功。** 本轮补测 1702，沿用原场景与初始摆放，视频包含两次尝试；1700、1701、1703 保留上一轮成功视频，本轮未重跑。

## 新增的共用逻辑

外部抓取、筐内抓取，以及俯抓、侧抓，共用前伸计算入口。先以原轴向搜索 50 个前伸深度；有解时保持原方案。只有原轴向无解，才尝试倾斜避碰。

倾斜候选为 5°、10°、15°、20°，每档 16 个方向，共 64 个姿态。绕垂直于原夹爪轴向的轴旋转，让腕部有机会向远离障碍的一侧让开，不增加绕夹爪自身轴线的扭转；不移动物体，不引入拨动。64 个姿态及各自 50 个深度在 GPU 上批量计算，没有逐姿态、逐深度的 Python 搜索循环。原先的接触求解迭代与闭合阶段采样继续复用。

每个候选保持已张开的实际指令角度，重新计算侧向对齐与静态双侧支撑，保留夹爪根部、支撑面、环境 6 mm 间隙。另将“当前位置平滑转向并移动至新对齐位”和“沿新轴向直线前伸”各采样 65 点，批量检查环境间隙。优先选最小可行倾角，同倾角选间隙更大的方向；选中方向内仍取满足条件的最深样本。

执行时先通过 EE 轨迹平滑移动、转到新对齐姿态，再沿选中的倾斜轴向前伸。没有锁定任何机械臂关节。闭合反馈、抬起、保持验收的逻辑和阈值未改。

## 一次脱落重试

外部抓取和背筐抓取现在共用一次脱落恢复机会：首次抬起或保持时脱落，先张开夹爪，从上一条 EE 指令连续恢复到不低于离地 30 cm 的高度，已高于该高度则保持；等待机械臂到位和物体稳定后重新开始。重试后再次脱落才判失败。

背筐恢复完成后直接重新计算预抓取，按物体当前姿态重新判断方向敏感性，继续俯抓、前伸、闭合、抬起和保持；清理上一轮的前伸状态，不进入机器狗行走或拨物流程。外部抓取保留重新计算靠近站位的流程。

## 实测结果

| Seed | 物体 | 方向敏感 | 倾斜 | 前伸长度 | 选中深度静态最小间隙 | 结果 |
|---|---|---|---:|---:|---:|---|
| 1700 | 蜗牛卷尺 | 是 | 0° | 8.78 cm | 25.13 mm | 完整成功 |
| 1701 | 冰块 | 否 | 0° | 6.97 cm | 6.42 mm | 完整成功 |
| 1702 | 耀西玩偶 | 是 | 0° | 6.72 cm | 6.32 mm | 一次重试后成功 |
| 1703 | 瓶子 | 是 | 10° | 6.33 cm | 6.39 mm | 完整成功 |

### 1703：倾斜避碰已实际成功

原轴向无解后启用了 64 姿态的批量比较，最终选中 10° 倾斜。计算出的转向对齐和前伸路径最小环境间隙为 7.28 mm，选中深度的静态闭合检查最小间隙为 6.39 mm。实际执行完成前伸、双侧闭合、抬起和最后保持。物体抬升 11.06 cm，最后 50 帧物体底部距筐沿至少 22.10 mm。没有拨动物体。

### 1702：首次脱落，一次重试后成功

首次抓取仍在第 898 步抬起脱落。这次进入恢复而非直接失败，完整阶段如下：

| 步数 | 动作 |
|---:|---|
| 898 | 首次脱落，进入恢复，重试计数增加到 1 |
| 975 | 物体稳定、机械臂恢复完成，重新预抓取 |
| 1028 | 第二次进入前伸阶段 |
| 1307 | 第二次闭合 |
| 1571 | 第二次抬起 |
| 1990 | 进入保持验收 |
| 2054 | 成功 |

第二次按当前姿态重新计算：俯视长短轴约 10.532 cm / 6.643 cm，比例 1.585，仍判为方向敏感，仍为俯抓。原轴向有解，没有启用倾斜；前伸 6.72 cm，静态最小环境间隙 6.32 mm。物体从第二次抬起起点升高 11.06 cm，最后 50 帧物体底部距筐沿至少 22.71 mm，最终两侧接触力约 6.25 N / 6.66 N，保持验收通过。

完整视频 2054 帧，保留首次脱落、77 帧恢复等待及第二次抓取全过程；全程移动指令为零，没有进入靠近或拨物阶段。此次只补充并验证重试流程，没有调整夹持力、闭合或抬起轨迹。

### 1700、1701

均沿用原轴向完整成功，没有启动倾斜搜索。物体分别抬升约 11.10 cm、10.88 cm，最后 50 帧保持通过。

## 四个视频

均为 1440×720、50 fps 六视角视频，每个视角保留 seed 与帧号，采用最新相机位置。1702 已替换为本轮含重试的完整成功视频，其他三个沿用上一轮成功视频。

### Seed 1700：蜗牛卷尺，成功

[打开视频](../datasets/pick/debug/auto_open_debug_pick_basket_v1_seeds1700-1703_episodes3_six_camera_20261104T120412/six_camera_mosaics/seed1700_six_camera_mosaic.mp4) · 1192 帧。

<video controls preload="metadata" width="960" src="../datasets/pick/debug/auto_open_debug_pick_basket_v1_seeds1700-1703_episodes3_six_camera_20261104T120412/six_camera_mosaics/seed1700_six_camera_mosaic.mp4"></video>

### Seed 1701：冰块，成功

[打开视频](../datasets/pick/debug/auto_open_debug_pick_basket_v1_seeds1700-1703_episodes3_six_camera_20261104T120412/six_camera_mosaics/seed1701_six_camera_mosaic.mp4) · 1006 帧。

<video controls preload="metadata" width="960" src="../datasets/pick/debug/auto_open_debug_pick_basket_v1_seeds1700-1703_episodes3_six_camera_20261104T120412/six_camera_mosaics/seed1701_six_camera_mosaic.mp4"></video>

### Seed 1702：耀西玩偶，一次重试后成功

[打开视频](../artifacts/basket_camera_flicker/repaired/seed1702_six_camera_mosaic_lighting_fixed.mp4) · 2054 帧，包含首次脱落和一次完整重试。

<video controls preload="metadata" width="960" src="../artifacts/basket_camera_flicker/repaired/seed1702_six_camera_mosaic_lighting_fixed.mp4"></video>

### Seed 1703：瓶子，成功

[打开视频](../datasets/pick/debug/auto_open_debug_pick_basket_v1_seeds1700-1703_episodes3_six_camera_20261104T120412/six_camera_mosaics/seed1703_six_camera_mosaic.mp4) · 956 帧。

<video controls preload="metadata" width="960" src="../datasets/pick/debug/auto_open_debug_pick_basket_v1_seeds1700-1703_episodes3_six_camera_20261104T120412/six_camera_mosaics/seed1703_six_camera_mosaic.mp4"></video>

## 验证与证据

- 本轮 35 项抬起、重试与批量状态机测试通过，覆盖两类任务首次脱落进入恢复、二次脱落失败、等待物体稳定，以及背筐重新规划且不行走。
- 上一轮 32 项相关测试通过：原前伸/抓取规则 24 项；新增倾斜逻辑 8 项，覆盖 CPU/GPU、俯抓/侧抓、原方案成功保持不变、倾角上限、路径阻挡、实际开口保持和候选批处理。外部抓取本轮未另跑完整仿真。
- Ruff 检查和 `git diff --check` 通过；1702 新视频全帧解码确认 2054 帧，报告中的图片、视频和证据链接均检查存在。
- 四个 seed 的移动指令均为零，预抓取夹爪保持关闭，无低处高度补偿；没有进入拨动、侧移等旧流程。
- 四个 seed 的成功尝试均抬升超过 10 cm，物体底部越过筐沿至少 6 mm，并完成末尾 50 帧保持。1702 按第二次抬起的起点计算抬升量。
- [上一轮四 seed 运行目录](../datasets/pick/debug/auto_open_debug_pick_basket_v1_seeds1700-1703_episodes3_six_camera_20261104T120412/)
- [上一轮控制记录统计](../datasets/pick/debug/auto_open_debug_pick_basket_v1_seeds1700-1703_episodes3_six_camera_20261104T120412/basket_shared_metrics.json)
- [上一轮视频及控制记录核对](../datasets/pick/debug/auto_open_debug_pick_basket_v1_seeds1700-1703_episodes3_six_camera_20261104T120412/record_video_checks.json)
- [运行日志](../artifacts/basket_tilt_validation/round01.log)
- [本轮 1702 重试运行目录](../datasets/pick/debug/auto_open_debug_pick_basket_v1_seeds1702-1702_episodes1_six_camera_20261104T130245/)
- [本轮重试结果与视频核对](../artifacts/basket_tilt_validation/retry_1702_checks.json)
- [本轮 1702 控制记录统计](../datasets/pick/debug/auto_open_debug_pick_basket_v1_seeds1702-1702_episodes1_six_camera_20261104T130245/retry_metrics.json)
- [本轮 35 项测试](../artifacts/basket_tilt_validation/retry_tests.log)
- [本轮运行日志](../artifacts/basket_tilt_validation/retry_1702.log)
- [原场景清单](../artifacts/basket_tilt_validation/manifest.json)
- [原前伸与抓取规则测试](../artifacts/basket_tilt_validation/tests.log)
- [新增倾斜测试](../artifacts/basket_tilt_validation/tilt_tests.log)

此前竖直抓法的运行是 `20261104T094425`：1700、1701 成功，1702、1703 前伸无解。该旧结论不代表现在的方向敏感规则和倾斜避碰结果。1703 的前期分析见 [离线报告](pick_basket_1703_tilt_offline_zh.md)。

代码、报告修改留在工作区，未暂存。

## 1702 背筐俯视灯光修复

上方 1702 视频已换为灯光修复后版本，2054 帧；沿用相同成功重试运动记录，只重绘背筐俯视，其他五个视角保留。共享采样默认值的原因、六条链路检查和耗时评估见 [灯光与性能报告](pick_camera_lighting_validation_zh.md)。
