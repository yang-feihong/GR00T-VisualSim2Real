# VLNVerse 优先540扇门 Approach 闭环测试

本轮完成推门200、拉门200，共400条独立seed实验，**成功382/400（95.5%）**。从初始化开始计分，目标／路线规划失败计入分母。成功后立即结束于 `APPROACH_HANDLE`，不代表后续开门成功。

[全部成功完成帧俯视碰撞体图PDF（383页，宋体字形嵌入）](../vlnverse_approach_preferred540_400_closedloop_collision_songti_20261113.pdf) · [逐seed结果与失败分类](../datasets/auto_open/analysis/approach_preferred540_closedloop_20261113/final_report.json) · [冻结源码及资产核验](../datasets/auto_open/analysis/approach_preferred540_closedloop_20261113/source_consistency_receipt.json)

## 闭环结果

| 运动 | 成功 | 总数 | 成功率 |
|---|---:|---:|---:|
| 推门 | 190 | 200 | 95.0% |
| 拉门 | 192 | 200 | 96.0% |
| 合计 | 382 | 400 | 95.5% |

## 本轮条件

- 从两侧离线均可找到终点的540扇门中随机选取；这540扇是候选池，本轮是400个seed，不是逐扇门全量闭环验收。
- 四卡各一个持久仿真进程，每卡100个环境同时运行。VLNVerse每20个相邻seed共享场景，选门与初始化仍按seed独立随机化。
- Approach保持初始手臂目标，不收臂；几何预测排除所选门板，仍检查门框、独立把手／机构和场景碰撞体，真实物理未关闭。
- 目标横向朝门轴侧最多20cm，另一侧3cm；最多50次目标采样，使用共享SE(2)姿态／路线碰撞预测。
- 沿用原到站滞环、线／角速度、连续25帧稳定以及实际手臂关节限位判据；未降低成功门槛。
- 400条均有元数据和标准数据分片，均来自优先池；本轮实际抽到25扇不同的门。两批启动器退出0，批次派生缓存已清理。

## 失败原因与代码对应

| 分类 | 推门 | 拉门 |
|---|---:|---:|
| 起点不满足基础预测裕量 | 1 | 0 |
| 实际采样终点全部被阻挡 | 0 | 0 |
| 有限搜索未找到完整合法路线 | 9 | 7 |
| Approach到站／稳定超时 | 0 | 1 |

初始规划入口为 [plan_approach](../gr00t/rl/auto_open/approach_planning.py)，目标和路线共用 [sample_pose_routes](../gr00t/rl/robot_control/pose_collision.py)。规划固定当前实测关节姿态，先尝试局部路线，未找到时用有限双向搜索；既不改变手臂姿态，也不保证完备。因此未找到路线不能写成数学上不存在路线。基础几何裕量为5mm，路线离散扫掠在水平方向再加5mm，`initial_pose_clear=true`也不保证路线起点通过后一项检查。

执行入口为 [command_approach_handle和advance_approach_handle](../gr00t/rl/auto_open/tensor_fsm.py)，共用 [底座跟踪与到站检查](../gr00t/rl/robot_control/execution.py)。预先检查的路线由底座控制跟踪，Approach中不因跟踪停滞自动重选终点或重规划；超时由现有到站／稳定判据触发。

拉门 seed 192（kujiale_0219 D6）超时：末帧距目标20.96cm，偏航误差0.130rad，平面速度0.050m/s、偏航速度0.168rad/s；到站与稳定窗口未满足，关节限位通过。证据支持到站跟踪未收敛；本轮没有足够的接触归因证据，不能进一步指定阻挡物。

全部失败清单如下，具体采样次数与诊断见逐seed记录。

| 运动／seed | 场景／门 | 分类 |
|---|---|---|
| 推 8 | kujiale_0199 D6 | 有限搜索未找到完整合法路线 |
| 推 9 | kujiale_0199 D3 | 有限搜索未找到完整合法路线 |
| 推 11 | kujiale_0199 D5 | 有限搜索未找到完整合法路线 |
| 推 32 | kujiale_0200 D4 | 有限搜索未找到完整合法路线 |
| 推 80 | kujiale_0182 D10 | 起点不满足基础预测裕量 |
| 推 100 | kujiale_0218 D3 | 有限搜索未找到完整合法路线 |
| 推 101 | kujiale_0218 D8 | 有限搜索未找到完整合法路线 |
| 推 110 | kujiale_0218 D3 | 有限搜索未找到完整合法路线 |
| 推 111 | kujiale_0218 D3 | 有限搜索未找到完整合法路线 |
| 推 117 | kujiale_0218 D3 | 有限搜索未找到完整合法路线 |
| 拉 18 | kujiale_0199 D3 | 有限搜索未找到完整合法路线 |
| 拉 35 | kujiale_0200 D4 | 有限搜索未找到完整合法路线 |
| 拉 37 | kujiale_0200 D4 | 有限搜索未找到完整合法路线 |
| 拉 105 | kujiale_0218 D3 | 有限搜索未找到完整合法路线 |
| 拉 111 | kujiale_0218 D3 | 有限搜索未找到完整合法路线 |
| 拉 117 | kujiale_0218 D3 | 有限搜索未找到完整合法路线 |
| 拉 131 | kujiale_0096 D3 | 有限搜索未找到完整合法路线 |
| 拉 192 | kujiale_0219 D6 | Approach到站／稳定超时 |

## 完成帧碰撞体图

PDF包含每个成功seed的实际验收完成帧，统一6m×6m俯视视野。机器人使用该帧实际关节姿态，门使用该帧刚体姿态；蓝色为机器人，橙色为门与门框，灰色为场景，绿色虚线为规划路点示意连线。碰撞体为投影包络，二维投影相交不能直接判定三维真实碰撞。

推门示例 seed 0：

![推门Approach完成帧](../datasets/auto_open/analysis/approach_preferred540_closedloop_20261113/completion_pages/31f67fa96628/push_seed000.png)

拉门示例 seed 0：

![拉门Approach完成帧](../datasets/auto_open/analysis/approach_preferred540_closedloop_20261113/completion_pages/31f67fa96628/pull_seed000.png)

## 初始化与资源

| 任务／卡 | 启动至首个决策步 秒 | 启动至第40步 秒 |
|---|---:|---:|
| push GPU0 | 846.9 | 867.4 |
| push GPU1 | 682.4 | 704.5 |
| pull GPU2 | 884.8 | 908.1 |
| pull GPU3 | 698.7 | 720.9 |

最慢卡至第40步为908.1秒。并非四卡均低于900秒，初始化效率仍有改进空间，本轮未为优化计时改动或重跑控制。

| SDK进程 GPU UUID | RSS峰值 GiB | 显存峰值 GiB |
|---|---:|---:|
| GPU-d4cf8eaf-49d7-30f3-1609-a2f051545570 | 23.38 | 15.17 |
| GPU-9115ffe0-dca1-5567-61fe-356bf8024bf1 | 20.66 | 17.81 |
| GPU-27092b9f-9a4b-9864-40da-6f086c63c414 | 23.70 | 15.17 |
| GPU-59a87cca-7b4d-a307-5b4d-12051bac36fc | 20.60 | 17.81 |

[原始资源记录](../datasets/auto_open/analysis/approach_preferred540_closedloop_20261113/resource_peaks.json)。峰值来自5秒采样，非连续硬件峰值；当前批次未发生内存保护中断。

场景0221的标准溯源JSON每个seed约953MiB，任务终态后的导出因此耗时很长。本轮保留标准输出格式，没有在测量中途修改数据格式。

## 运行版本及异常处理

冻结源码指纹：`31f67fa966287b918a15c69866b1676e60f72ffc247a6aea039f02d78521e95f`。源码、优先门清单和运行目录哈希在结束后核对一致。

正式测量前遇到并修复三项基础设施问题：资产快照重复数组导致主存不足，改为按精确数组内容共享；元数据把`hold_initial`字符串转浮点，改为保留字符串／布尔值；完成帧导出引用已删除字段，改为直接传入本轮已检查路线。这些修改均不改变推／拉控制、碰撞几何或验收判据。异常批次单独存于本轮`attempts/`，不作为额外seed或任务失败混入统计。

[单环境完整导出验证](../datasets/auto_open/analysis/approach_preferred540_closedloop_20261113/export_smoke_receipt.json)通过后，才启动本轮400条正式测量。29项目标噪声和Approach策略回归检查通过。完整开门训练schema对Approach截断数据的accepted标记，不作为本轮阶段成功率。
