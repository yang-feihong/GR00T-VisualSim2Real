# 1700–1703 预抓取验证与视频

四个 seed 使用同一版实现，**全部通过原有预抓取验收，全部零重试**。录像在预抓取通过后结束，没有执行张爪、前伸或夹紧；本结果只表示预抓取通过。

## 本次修改

- 以预抓取开始时的实际 EE 姿态为起点，取消固定 roll、固定机身朝向带来的额外翻转。
- 方向不敏感的俯抓只改变俯仰；方向不敏感的侧抓，只绕机器狗横向水平轴俯仰，使夹爪前伸轴变为水平，不叠加 yaw、roll。
- 方向敏感的俯抓，在俯仰之外允许最小等效 roll，夹窄边；方向敏感的侧抓允许额外 yaw，夹短边。整条 EE 轨迹均按对应规则生成。
- 低处俯抓的预抓取 EE 目标不低于地面上方 30 cm。低处 z 轴跟踪偏差及向下目标补偿，留给后续前伸阶段处理，本次未实现该反馈。

继续使用 EE 控制，没有锁定 q6，也没有增加关节控制指令。单一俯仰旋转中的世界系欧拉角读数可能同时变化，不能把欧拉角读数变化直接当作额外旋转；这里核对的是实际下发姿态的旋转轴。

## 实测结果

位置、姿态误差均为结束时实际 EE 相对预抓取目标的误差。q6 最大变化为整个预抓取期间相对进入该阶段前实测角度的最大绝对变化，不做角度折返来掩盖翻转。

| Seed | 物体 | 抓法 | 位置误差 | 姿态误差 | q6 最大变化 | 重试 | 结果 |
|---|---|---|---:|---:|---:|---:|---|
| 1700 | 柠檬（014_lemon） | 方向不敏感，俯抓 | 3.58 mm | 0.277° | 2.03° | 0 | 通过 |
| 1701 | 桃子（015_peach） | 方向不敏感，水平侧抓 | 2.07 mm | 0.250° | 18.31° | 0 | 通过 |
| 1702 | 骰子（062_dice） | 方向不敏感，俯抓 | 7.36 mm | 0.685° | 25.56° | 0 | 通过 |
| 1703 | 糖盒（004_sugar_box） | 方向敏感，俯抓 | 3.17 mm | 0.291° | 25.40° | 0 | 通过 |

1701 的 q6 从 −5.34° 自然变化到 12.96°，期间最大变化 18.31°，没有接近 180° 的翻转。三个方向不敏感 seed 的下发姿态，相对允许俯仰轴的偏离均小于 0.00003°；1703 额外 roll 为 10.96°，未额外改变 yaw。

原有到位验收保持不变：轨迹走完、位置误差小于 12 mm、姿态误差小于 0.06 rad，并满足稳定及连续 10 帧到位要求。

## 四个通过的视频

视频均为 50 fps、1440×720 六视角拼图，含近距离机器狗水平侧视角；每个画面都有 seed、帧号标识。帧号从 0 开始。

### Seed 1700：柠檬

[打开视频](../datasets/pick/debug/auto_open_debug_pick_external_v1_seeds1700-1703_terminal_move_to_grasp_success4_six_camera_20261103T224000/six_camera_mosaics/seed1700_six_camera_mosaic.mp4) · 预抓取第 349–683 帧 · 共 684 帧

<video controls preload="metadata" width="960" src="../datasets/pick/debug/auto_open_debug_pick_external_v1_seeds1700-1703_terminal_move_to_grasp_success4_six_camera_20261103T224000/six_camera_mosaics/seed1700_six_camera_mosaic.mp4"></video>

### Seed 1701：桃子

[打开视频](../datasets/pick/debug/auto_open_debug_pick_external_v1_seeds1700-1703_terminal_move_to_grasp_success4_six_camera_20261103T224000/six_camera_mosaics/seed1701_six_camera_mosaic.mp4) · 预抓取第 239–352 帧 · 共 353 帧

<video controls preload="metadata" width="960" src="../datasets/pick/debug/auto_open_debug_pick_external_v1_seeds1700-1703_terminal_move_to_grasp_success4_six_camera_20261103T224000/six_camera_mosaics/seed1701_six_camera_mosaic.mp4"></video>

### Seed 1702：骰子

[打开视频](../datasets/pick/debug/auto_open_debug_pick_external_v1_seeds1700-1703_terminal_move_to_grasp_success4_six_camera_20261103T224000/six_camera_mosaics/seed1702_six_camera_mosaic.mp4) · 预抓取第 237–403 帧 · 共 404 帧

<video controls preload="metadata" width="960" src="../datasets/pick/debug/auto_open_debug_pick_external_v1_seeds1700-1703_terminal_move_to_grasp_success4_six_camera_20261103T224000/six_camera_mosaics/seed1702_six_camera_mosaic.mp4"></video>

### Seed 1703：糖盒

[打开视频](../datasets/pick/debug/auto_open_debug_pick_external_v1_seeds1700-1703_terminal_move_to_grasp_success4_six_camera_20261103T224000/six_camera_mosaics/seed1703_six_camera_mosaic.mp4) · 预抓取第 294–482 帧 · 共 483 帧

<video controls preload="metadata" width="960" src="../datasets/pick/debug/auto_open_debug_pick_external_v1_seeds1700-1703_terminal_move_to_grasp_success4_six_camera_20261103T224000/six_camera_mosaics/seed1703_six_camera_mosaic.mp4"></video>

## 验证与修改范围

- 相关回归测试 43 项通过；最终高度调整后的抓取方向测试 21 项通过。
- 四个视频逐帧解码，并与控制记录帧数核对；预抓取期间存在实际机械臂运动，夹爪保持关闭，前伸与夹紧阶段帧数均为 0。
- 仅修改预抓取目标、姿态与轨迹生成涉及的三个模块，以及两份对应测试。未修改控制器、到位验收、初始化、前伸逻辑。
- 本次修改保留在工作区，未暂存、未提交；任务开始前已有的暂存内容保持原样。

原始证据：[各 seed 实测数据](../datasets/pick/debug/auto_open_debug_pick_external_v1_seeds1700-1703_terminal_move_to_grasp_success4_six_camera_20261103T224000/pregrasp_acceptance_and_q6.json)、[视频核对结果](../datasets/pick/debug/auto_open_debug_pick_external_v1_seeds1700-1703_terminal_move_to_grasp_success4_six_camera_20261103T224000/record_video_checks.json)、[运行验收报告](../datasets/pick/debug/auto_open_debug_pick_external_v1_seeds1700-1703_terminal_move_to_grasp_success4_six_camera_20261103T224000/acceptance_report.json)。
