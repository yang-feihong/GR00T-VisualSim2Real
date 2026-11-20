# AutoOpen 高度条件联合站位表

离线只以把手高度为条件，输出机器狗x/y/yaw完整联合元组。一个站位的判定是：**存在一组抓握位置、pitch及轨迹，让抓握和后续把手操作的运动学检查通过**。不要求所有候选、所有姿态或所有扰动都通过。每种运动方向25个参考样本至少24个通过，即满足原95%工程标准。

离线不读取具体把手碰撞网格，不按半径、长度、回勾等形态筛选，不检查墙、门框、家具或真实接触几何。它保留参考样本的操作转轴、方向及初始关节，不把它们增加为查询条件。具体碰撞和真实把手拟合留在运行时；机身到站误差仍由运行时现有approach采样逻辑处理。

## 当前计算链

- `build.py`：在原高度/x/y/yaw网格上逐参考样本扫描并汇总。机身高度维持0.52m的理想站姿，采用等价竖直平移处理把手高度。
- `prepare.kinematic_orientation`：直接执行当前生命周期代码的朝向选择段，仅输入方向/转轴元数据；不使用历史CAD接触目标。
- `grasp_adjustment.robot_capture_candidates`：从机器人夹指自身几何得到名义夹持点到TCP的偏移，沿固定内侧pad可用深度和原20mm侧向窗口产生水平候选。名义点加六个固定种子的随机候选；同一pitch不独立扰动高度。
- pitch采用运行时共用的0/5/10/15/20°，随机增量上界从现有目标噪声配置读取，默认0～3°；不再固定为旧离线的1.5°。
- `grasp_qualification.qualify`：按pitch、位置候选搜索，任一完整方案成功即接受，保存选中的候选；不加入闭合量IK维度。

与运行时共用 `grasp_pitch_orientations`、`endpoint_inverse`、`sample_grasp_route`、`validate_pose_path`、`grasp_followup_inverse`。终点精度保留4mm/1e-4，关节限位使用与线上相同的机器人配置和软限位系数；路径继续使用原起点残差延续规则。目标按实际命令精度量化后验证。

## 数据和发布状态

`inputs.zip`是历史参考输入归档，包含25门的两个运动方向、机器人标定和来源信息；其中把手CAD与旧接触缓存不被当前站位筛选读取。`results.zip`保存发布版的逐参考样本结果。`stance_distribution.npz`和对应清单是运行时入口。

代码改动不会自动重算或使既有表失效。运行时仍只校验表与清单的SHA256一致性。**本次已启动独立目录中的新版本计算；完成450个分片和验证前，旧发布表保持原状。** 当前执行报告位于 `/mnt/data2/yangfeihong/auto_open_sandboxes/pull_gap_yaw_planning_20261119/stance_consistency_execution/report_zh.md`。

## 隔离复算

在具备项目Torch/CUDA、Warp、OpenUSD的环境运行；将项目根目录和 `gr00t/rl/third_party/visual_wholebody_lowlevel` 加入PYTHONPATH。

```bash
python -m gr00t.rl.auto_open.stance_table.build --part 0 --parts 4 --output-dir /path/to/rebuild
```

四个GPU进程分别使用part 0/1/2/3。所有分片完成后，在独立目录生成候选表：

```bash
python -m gr00t.rl.auto_open.stance_table.build --assemble --output-dir /path/to/rebuild
```

`--grid-limit`、`--height-index`和`--limit`用于有界验证；不完整分片不能汇总成发布表。汇总校验参考样本ID、高度、完整网格维数和来源指纹；不存在的或旧版本分片不会被当作失败值填充。新候选表仍需连续高度及运行时采样复核后发布，不用部分结果覆盖入口。

当前本轮的冻结源码、四卡调度、连续高度复核、发布前来源校验和旧版本备份均保存在上述执行目录。与旧表比较只读取旧发布结果，不重新计算旧标准。
