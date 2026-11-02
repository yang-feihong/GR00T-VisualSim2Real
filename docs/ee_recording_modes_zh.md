# EE记录坐标系与夹爪执行限速

## 记录模式

推门、拉门、外部抓取、背筐抓取共用同一选择，适用于debug、canonical、official。

| 模式 | EE姿态 | 默认 |
|---|---|---|
| `physical` | 使用URDF末端坐标系，不额外旋转 | 是 |
| `legacy` | 在URDF末端姿态上右乘局部X轴+90度旋转 | 否 |

二者位置、height-invariant参考原点、关节角（包括q6）及关节速度完全相同。模式只影响训练数据的EE姿态表达，不改变FSM、逆映射输入或发给wholebody controller的控制指令。

```bash
# 默认physical；其他任务、seed、采集模式照常配置。
EE_RECORDING_MODE=physical AUTO_OPEN_MODE=debug DOOR_MOTION=pull \
SEED_START=1700 SEED_END=1703 bash gr00t/rl/scripts/run_auto_open.sh

# 兼容旧坐标约定。
EE_RECORDING_MODE=legacy AUTO_OPEN_MODE=canonical DOOR_MOTION=pull \
SEED_START=1700 SEED_END=2699 bash gr00t/rl/scripts/run_auto_open.sh
```

底层Python入口对应参数为`--ee_recording_mode physical|legacy`。非法取值立即报错，不静默回退。

## 数据标记

每个shard的`meta/info.json`、`meta/simulation_provenance.json`、`meta/acceptance_report.json`，以及整批`manifest.json`、`acceptance_report.json`和中文摘要，均记录模式及旋转定义：

```json
{
  "ee_recording_mode": "physical",
  "ee_frame": {
    "reference": "urdf_gripper_link",
    "local_x_rotation_from_urdf_deg": 0,
    "composition": "R_recorded = R_urdf @ Rx(local_x_rotation_from_urdf_deg)",
    "position_unchanged": true,
    "joint_angles_unchanged": true
  }
}
```

`legacy`对应的旋转角为90。训练字段`observation.state[49:58]`、`action[5:14]`、`action[16:25]`共同采用所选模式，rot6d仍按旋转矩阵前两列保存。

原始审计字段保留各自语义：推拉门的`ee_pose_world_xyzw`采用所选记录模式，`gripper_ee_pose_world_xyzw`始终是仿真物理坐标；抓取的`ee_pose_world_xyzw`和`post_ee_pose_world_xyzw`始终是仿真物理坐标，不随训练数据模式转换。关节和物理子步数据不变。

同一数据集不允许混合两种模式，写入和shard聚合均检查。旧数据没有该字段时按`legacy`解读；不改写历史数据。official补图继承canonical源数据模式，不随当前默认值改标签，也不变换已保存的数值。

## 夹爪双层限速

推门、拉门、外部抓取和背筐抓取均使用同一套双层限速，开与合都覆盖：

1. 流程层：阶段给出最终开合目标，共用`TensorCommandBuffers.flush()`按照0.8rad/s渐进发布高层指令。内部最终目标可以跳变并持续保留，不因发布一个中间值而丢失终点；即使初始化暖机直接填充缓冲，也不绕过这一发布出口。
2. 低层：收到的高层指令即使跳变，低层执行器目标仍独立限速到1rad/s。该层不回写或篡改收到的高层指令。

每层在50Hz时每步最多变化0.02rad，两层同时存在，不是把速度相加。训练动作中的`gripper_target`记录流程限速后实际发布的高层指令；低层的`gripper_actuator_target`是独立审计量，不能替代高层动作。

旧的闭合意图判断、锁存保持及预载逻辑已删除。高层开合统一限速0.8rad/s；低层按指令相对执行器目标的方向限速：闭合无接触1rad/s、单侧接触0.5rad/s、双侧接触0rad/s，打开始终1rad/s。接触消失后立即恢复对应速度，不改写高层指令。PhysX夹爪关节速度上限为1rad/s，机械臂六关节仍保持原20rad/s配置。

初始化/状态回放的关节位置写回不是正常控制执行，不做轨迹限速。该改动影响实际开合耗时，不能用改动前的成功率冒充改动后的闭环验收。
