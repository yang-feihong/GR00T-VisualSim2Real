# 环境偏移与几何批处理普查

已修复两类问题：静态障碍物重复叠加环境平移，导致碰撞漏检；相同几何经过世界坐标往返变换后产生数值尾差，导致采样缓存或 BVH 被拆分。最终离线回归 **142 项通过**，未启动新的闭环实验。

## 坐标与缓存规则

- USD 环境父节点已经包含 `env_origins`。USD 世界变换与物理引擎返回的世界位姿，都不能再次加环境偏移。
- 不变几何保存在物体或场景局部坐标中；每个环境的放置变换单独保存。查询时把查询对象变换到几何所在坐标系。
- 相同几何只因环境平移不同，不应改变几何 hash、重复采样或建立额外 BVH。同一几何的环境查询应合批。
- 真实顶点、拓扑、碰撞分组或排除集合变化仍需区分。文件溯源 hash 也不属于几何共享缓存，不能为了共享而删除其位姿信息。

## 已确认的漏检根因

`task_runtime.place_environment_origins()` 把环境平移写到 USD 环境父节点。`GraspScene` 原先读取门根节点的 USD 世界变换后，又加了一次 `env_origins`，仅静态障碍物因此被移错；动态刚体使用物理世界位姿，没有这一重复相加。

上一轮 `20261203T075554542462`，VLNVerse 推门 seed2，首次接触为全局第 **591** 帧，夹爪精细碰撞块 `fixed_convex_023` 与门框 `source_0043` 接触。该例环境原点为 `(-1160, -80, 0)` 米。

| 静态门根坐标 | X / m | Y / m | Z / m |
| --- | ---: | ---: | ---: |
| USD 正确世界坐标 | -1165.555996175943 | -80.255459854586 | 0.006999505439 |
| 原规划读取结果 | -2325.555996175943 | -160.255459854586 | 0.006999505439 |

门框被错误移动了一个环境偏移量。规划检查的是错误位置的门框，因此漏检。这不是用接触之后的执行偏差推测出的结论。

使用冻结源码、资产和第 591 帧指令重建包含环境父节点的检查链路：**旧代码 `clear=True`，修复后 `clear=False`**。独立几何检查也确认该帧规划指令已经与门框相交；规划与实际发布的 EE 指令一致。实测首次接触深度约 0.0771 mm。修复证明此错误轨迹会被检出，尚不能据此声称重规划必定找到可行路径或闭环成功率已提高。

## 普查结果

| 路径 | 坐标语义及共享方式 | 结论 |
| --- | --- | --- |
| `task_runtime.place_environment_origins` | 环境偏移写入 USD 父节点一次 | 正确，作为坐标语义依据 |
| `auto_open/joint_grasp_scene.py` | 静态根使用 USD 世界位姿；动态体使用物理世界位姿；局部几何共享 | 修复静态重复偏移，并改为直接提取局部几何 |
| `auto_open/handle_surfaces.py` | 把手表面以把手坐标系保存，采样结果按局部几何缓存 | 修复世界坐标往返引入的缓存拆分 |
| `robot_control/scene_collision.py` | authored 子树网格根平移与几何分开保存；相同几何查询合批 | 修复平移进入几何 hash 的问题；根旋转、缩放仍烘焙进几何 |
| `simulator/isaacsim/collision_mesh.py`、`scene/collision_grid.py` | 沿 USD 层级直接计算相对变换；地面筛选仍按世界高度 | 新增共享相对坐标提取；保留 resetXformStack 和非祖先参考系语义 |
| `robot_control/robot_collision_model.py`、`collider_shapes.py`、`auto_open/native_arm_wall.py` | 物体局部碰撞体配合刚体位姿或 FK | 未发现重复加环境偏移，无需修改 |
| `auto_open/geometry.py`、`lifecycle.py` | 铰链、门板、把手参考使用 USD 世界变换 | 未发现重复相加，无需修改 |
| `auto_open/gap_clearance_scene.py` | 门截面与铰链在同一坐标系，GPU 查询相对铰链计算 | 已批量计算，不因环境平移拆分几何 hash |
| `vlnverse_doors/scene_queries.py`、`room_geometry.py` | 源场景几何与环境放置分离；公共房间与门排除差量共享 | 保留；源资产内部真实放置变换不能删除 |
| `pick/scene.py`、`scene/geometry_views.py`、`scene/batched_geometry.py` | 按源资产共享，再以独立平移视图包装；批量查询解包共享几何 | 已满足平移共享与批处理要求 |
| `pick/scene_object_geometry.py`、`scene_adapter.py` | 物体局部 BVH 配合每行位姿；源场景位置放置时加偏移一次 | 未发现同类问题；已有防重复偏移测试 |

普查覆盖当前抓取、开门、房间和物体碰撞查询的主要入口，不等于证明所有离线资产编辑脚本或所有未来坐标组合均无问题。修改保留现有规划、候选生成与碰撞查询框架。

## 离线验证

新增 `test_environment_geometry_frames.py` 和从历史首帧接触提取的 JSON fixture；同时纠正原有测试中“USD 世界位置还要加一次环境原点”的错误假设。

| 检查 | 结果 |
| --- | --- |
| 冻结版本历史首帧回归，CPU / CUDA | 均错误放行；修复后均拒绝 |
| 16 个平移不同的 USD 引用实例，把手表面采样 | 冻结版本重复采样 4 次；修复后 1 次 |
| 16 个实例，含共同旋转与非均匀缩放 | 1 个网格缓存、1 个 BVH |
| 逆序环境行的碰撞与无碰撞查询 | 每种查询各调用 1 次，单次含 16 行 |
| 修改实际网格顶点 | 正确新增第 2 个缓存条目 |
| resetXformStack、非祖先参考系 | 保留 USD 世界坐标语义 |
| 最终相关回归套件 | **142 passed，34.55 秒** |

最终套件包含环境坐标、GraspScene、approach、地面、房间共享、抓取批量几何与缓存、把手、门缝、场景适配及 task runtime。更早还执行了原始夹爪网格和布尔距离查询回归：57 passed、2 skipped。另一个原有内存断言在冻结版本也失败，已改为验证两种输入都保留恰好四个唯一源顶点，未修改对应生产代码。

## 证据与复核

离线产物目录：`/mnt/data2/yangfeihong/auto_open_sandboxes/vlnverse_push_seed2_grasp_frame_audit_20261203`。

- [旧代码完整场景结果](/mnt/data2/yangfeihong/collection_data/datasets/auto_open/analysis/environment_offset_audit_20261203/world_scene.log)、[修复后的结果](/mnt/data2/yangfeihong/collection_data/datasets/auto_open/analysis/environment_offset_audit_20261203/world_scene_fixed.log)。
- [最终测试日志](/mnt/data2/yangfeihong/collection_data/datasets/auto_open/analysis/environment_offset_audit_20261203/environment_final_tests.log)、[冻结源码反向验证](/mnt/data2/yangfeihong/collection_data/datasets/auto_open/analysis/environment_offset_audit_20261203/frozen_verified_regressions.log)。反向验证明确断言模块来自 `/frozen/`，避免 pytest 导入当前工作区造成假阳性。
- [独立首帧几何结果](/mnt/data2/yangfeihong/collection_data/datasets/auto_open/analysis/environment_offset_audit_20261203/first_contact_geometry.json)、[结构化普查摘要](/mnt/data2/yangfeihong/collection_data/datasets/auto_open/analysis/environment_offset_audit_20261203/environment_audit_summary.json)。

日志与中间产物通过忽略目录中的链接引用，不复制到代码工作区。历史实验结果保持原样；本报告记录离线发现和修复，不把它计为新的闭环实验结果。
