# 1700–1703 前伸与双侧夹取验收

四个 seed 使用同一版实现，**全部通过双侧夹取验收**。录像在验收后结束，未执行抬起、撤回或搬运。本结果不表示完整搬运成功。

## 当前流程

1. 预抓取通过后张爪；等实测夹爪打开，再计算后续动作。
2. 按物体当前姿态和夹爪实际几何形状侧向对齐，使张开的两爪分居物体两侧；水平侧抓同时避免夹爪下沿碰支撑面。先完成侧向移动，再沿夹爪轴向前伸。
3. 并行比较 **50 个前伸深度**。最浅深度使物体至少进入指尖内 1.5 mm；最深深度同时受夹爪根部和后方支撑面约束，环境间隙不小于 **6 mm**。物体姿态固定，允许沿闭合方向平移到一侧接触，再判断另一侧能否闭合接触。选满足双侧支撑和间隙条件的最深样本。没有重新搜索抓取方向，也没有恢复旧的综合打分。
4. 保留“期望实际到达的位置”和“发布给 EE 的目标”两个量。期望高度低于地面上方 30 cm 时，根据实测高度误差持续下调发布目标；进入闭爪后仍维持反馈。前伸验收要求实际位置误差小于 4 mm，低处实际高度误差小于 1.5 mm，并满足原有姿态与稳定条件。
5. 渐进闭爪，以 0.3 N 识别初次接触。一侧先接触时暂停继续收紧，并让 EE 朝该侧微移以卸力；双侧接触后继续平衡两侧接触力，逐渐达到物体对应的原有夹持力要求。修正依据实际响应持续累积，同时限制指令相对实际 EE 的侧向超前量为 12 mm，避免响应滞后造成大幅偏移。

50 个深度及物体表面点的比较使用 GPU 张量和现有 GPU 接触面查询；仅闭合角度、侧向间隙的数值求解有固定次数迭代，没有逐个深度搬回 CPU 计算。

预抓取的目标与轨迹生成保持原样。机械臂继续使用 EE 控制，没有锁关节。双侧接触力要求、相对两侧的接触位置要求、夹爪与机械臂稳定要求和连续到位验收均保留。为配合渐进闭爪，外部抓取的闭爪阶段最多等待 24 秒。

## 实测结果

“前伸高度误差”取进入闭爪前最后一帧的实际 EE 高度与期望高度之差；“最大下调”是额外发布的高度补偿，不是修改期望位置。“物体位移”覆盖整个闭爪过程。

| Seed | 物体 / 抓法 | 前伸深度 | 所选样本 | 规划最小环境间隙 | 前伸高度误差 | 最大下调 | 结束双侧力 | 每侧要求 | 物体最大位移 | 结果 |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| 1700 | 柠檬 / 俯抓 | 18.79 cm | 50/50 | 6.20 mm | 1.08 mm | 8.92 mm | 7.35 / 8.52 N | 6.98 N | 0.10 mm | 通过 |
| 1701 | 桃子 / 水平侧抓 | 13.15 cm | 50/50 | 6.53 mm | 1.01 mm | 0.00 mm | 7.24 / 7.38 N | 6.52 N | 0.20 mm | 通过 |
| 1702 | 骰子 / 俯抓 | 18.54 cm | 50/50 | 6.20 mm | 0.60 mm | 24.37 mm | 3.39 / 3.23 N | 3.00 N | 0.14 mm | 通过 |
| 1703 | 糖盒 / 俯抓 | 15.12 cm | 50/50 | 43.13 mm | 0.21 mm | 16.65 mm | 8.32 / 8.02 N | 6.79 N | 0.86 mm | 通过 |

## 四个验收视频

六视角拼图，1440×720、50 fps。每个画面都有 seed 与帧号，可按帧定位；夹爪在靠近、预抓取时保持关闭，张爪从前伸阶段开始。

### Seed 1700：柠檬

[打开视频](../datasets/pick/debug/auto_open_debug_pick_external_v1_seeds1700-1703_terminal_grasp_object_success4_six_camera_20261104T003132/six_camera_mosaics/seed1700_six_camera_mosaic.mp4) · 闭爪开始帧 1338，验收结束帧 1456（帧号从 0 开始）。

<video controls preload="metadata" width="960" src="../datasets/pick/debug/auto_open_debug_pick_external_v1_seeds1700-1703_terminal_grasp_object_success4_six_camera_20261104T003132/six_camera_mosaics/seed1700_six_camera_mosaic.mp4"></video>

### Seed 1701：桃子

[打开视频](../datasets/pick/debug/auto_open_debug_pick_external_v1_seeds1700-1703_terminal_grasp_object_success4_six_camera_20261104T003132/six_camera_mosaics/seed1701_six_camera_mosaic.mp4) · 闭爪开始帧 938，验收结束帧 1059（帧号从 0 开始）。

<video controls preload="metadata" width="960" src="../datasets/pick/debug/auto_open_debug_pick_external_v1_seeds1700-1703_terminal_grasp_object_success4_six_camera_20261104T003132/six_camera_mosaics/seed1701_six_camera_mosaic.mp4"></video>

### Seed 1702：骰子

[打开视频](../datasets/pick/debug/auto_open_debug_pick_external_v1_seeds1700-1703_terminal_grasp_object_success4_six_camera_20261104T003132/six_camera_mosaics/seed1702_six_camera_mosaic.mp4) · 闭爪开始帧 1208，验收结束帧 1481（帧号从 0 开始）。

<video controls preload="metadata" width="960" src="../datasets/pick/debug/auto_open_debug_pick_external_v1_seeds1700-1703_terminal_grasp_object_success4_six_camera_20261104T003132/six_camera_mosaics/seed1702_six_camera_mosaic.mp4"></video>

### Seed 1703：糖盒

[打开视频](../datasets/pick/debug/auto_open_debug_pick_external_v1_seeds1700-1703_terminal_grasp_object_success4_six_camera_20261104T003132/six_camera_mosaics/seed1703_six_camera_mosaic.mp4) · 闭爪开始帧 1104，验收结束帧 1279（帧号从 0 开始）。

<video controls preload="metadata" width="960" src="../datasets/pick/debug/auto_open_debug_pick_external_v1_seeds1700-1703_terminal_grasp_object_success4_six_camera_20261104T003132/six_camera_mosaics/seed1703_six_camera_mosaic.mp4"></video>

## 检查与原始证据

- 相关测试 56 项通过，代码检查通过；四个视频完整解码，帧数与各自控制记录一致。
- 四个 seed 均经历靠近、预抓取、张爪/侧向对齐/前伸、闭爪；抬起、撤回、保持搬运阶段帧数均为 0。
- [深度、实际到位、双侧接触与物体运动实测数据](../datasets/pick/debug/auto_open_debug_pick_external_v1_seeds1700-1703_terminal_grasp_object_success4_six_camera_20261104T003132/insertion_and_bilateral_metrics.json)
- [视频与控制记录核对结果](../datasets/pick/debug/auto_open_debug_pick_external_v1_seeds1700-1703_terminal_grasp_object_success4_six_camera_20261104T003132/record_video_checks.json)
- [本轮运行验收报告](../datasets/pick/debug/auto_open_debug_pick_external_v1_seeds1700-1703_terminal_grasp_object_success4_six_camera_20261104T003132/acceptance_report.json)
- [运行代码校验值](../datasets/pick/debug/auto_open_debug_pick_external_v1_seeds1700-1703_terminal_grasp_object_success4_six_camera_20261104T003132/final_source_sha256.json)

本次修改保留在工作区，**未暂存、未提交**；任务开始前已有的暂存内容保持原样。新增实时接触记录与对应测试，未修改初始化、物体/场景/seed、预抓取姿态规则或低层机械臂控制器。
