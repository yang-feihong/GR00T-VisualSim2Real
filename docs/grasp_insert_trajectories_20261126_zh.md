# 握把手与插门：简化规划最终轨迹的碰撞几何可视化

本报告选取 **3 个握把手案例和 3 个插门案例**，读取上一轮优化实验保存的最终接受轨迹，并按对应状态重建门板、门框、把手及夹爪碰撞体。这些图像来自临时区实验的最终输出，未在主区迁入后重新规划。主区集成与新回归结果见[合并说明](grasp_insert_optimization_20261126_zh.md)。六个结果均有上一轮完整几何认证通过记录；其中包含简化提案失败后回退通过的案例。

## 如何读图

- 蓝线是最终输出的 TCP 轨迹；绿色圆点是起点，红色星号是终点。蓝线本身不代表整个夹爪占据空间。为便于辨认，轨迹线与编号置于表面之上显示，属于透视辅助标记，不能据其遮挡关系判断穿透。
- 编号 1–5 对应有效轨迹样本序列的 0%、25%、50%、75%、100% 附近，按样本索引选择；不是按路程等距，也不是五次独立规划。夹爪从紫色渐变到黄色。
- 橙色为门板，灰蓝色为门框，红紫色为把手及相关硬件，浅灰色为局部房间碰撞网格。门板透明是为了看到后面的几何；透明不代表规划时忽略该碰撞体。
- 多视图中的夹爪使用原始凸分解碰撞体。握把手阶段按每个样本保存的开合角变形；插入阶段使用闭合夹爪。独立姿态图只显示一个时刻的夹爪，避免叠影误读。
- 每个案例均提供斜视、顶视、侧视和终点特写；另附三个单独时刻以及原始／简化夹爪同姿态对照。对照图中的简化几何是搜索表示，最终复核仍使用原始几何。
- 坐标单位为米。原点为最终 TCP；X 为该状态下朝机器人侧的门板水平法向，Y 为门板水平方向，Z 向上。不同案例分别使用自己的局部坐标系，未缩放物体。
- 外部几何仅在显示窗口处裁切，门板采用透明显示；局部窗口外的家具、地面不展示。裁切只用于出图，不改变保存的轨迹或已有认证结果。

## 案例总览

耗时来自上一轮保存的规划记录，含该算法的完整结果认证，**不包含本次绘图、模型／场景首次载入时间**；插门耗时还包含后续撬门认证。

|阶段|案例|最终接受方案|规划与认证耗时|有效样本|TCP 路程|
|---|---|---|---:|---:|---:|
|握把手|doorman_pull seed0|`low51`|0.947 s|333|0.262 m|
|握把手|doorman_push seed96|`low51`|2.276 s|429|0.143 m|
|握把手|vlnverse_push seed2|`low51_detour`|3.175 s|345|0.328 m|
|插门|doorman_pull seed0|`cart_align_0.04_0.08`|0.829 s|344|0.414 m|
|插门|doorman_pull seed40|`roadmap`|2.940 s|424|0.608 m|
|插门|vlnverse_pull seed22|`cart_align_0.14_0.08`|1.561 s|318|0.466 m|

## 1. 普通握把手：接近、调整姿态、闭合

案例：`doorman_pull_episode-seed0_plan_00001`。重点看侧视图中接近门板的距离，以及独立姿态图中从张开到闭合的变化。终点放大图显示夹爪与目标把手的接触关系。

![普通握把手：接近、调整姿态、闭合：四视图](/mnt/data2/yangfeihong/auto_open_sandboxes/grasp_insert_opt_20261125T230841/visualization_20261126/images/grasp_doorman_pull_seed0_views.png)

![普通握把手：接近、调整姿态、闭合：三个独立时刻](/mnt/data2/yangfeihong/auto_open_sandboxes/grasp_insert_opt_20261125T230841/visualization_20261126/images/grasp_doorman_pull_seed0_poses.png)

五个编号的样本索引依次为 **0, 83, 166, 249, 332**（索引从 0 开始，最后有效索引为 332）。

相应开合角为 0.0°, -36.9°, -60.0°, -51.2°, -5.7°；数值是记录中的关节开合角，不是指尖距离。

![普通握把手：接近、调整姿态、闭合：原始与简化夹爪](/mnt/data2/yangfeihong/auto_open_sandboxes/grasp_insert_opt_20261125T230841/visualization_20261126/images/grasp_doorman_pull_seed0_proxy.png)

同一终点姿态下，左侧为 **52 块原始碰撞体**，右侧为 **52 块简化碰撞体**。握把手的简化主要减少每块多面体的顶点数，保留部件划分，并非把整个夹爪变成一个盒子。

## 2. 绕行接近：需要保留不同路线模板

案例：`doorman_push_episode-seed96_plan_00001`。这是此前只保留少量路线模板会遗漏、恢复完整模板组后找回的成功案例。重点比较顶视与侧视：TCP 的二维投影不足以判断避障，腕部姿态和夹爪开合共同决定实际占据空间。

![绕行接近：需要保留不同路线模板：四视图](/mnt/data2/yangfeihong/auto_open_sandboxes/grasp_insert_opt_20261125T230841/visualization_20261126/images/grasp_doorman_push_seed96_views.png)

![绕行接近：需要保留不同路线模板：三个独立时刻](/mnt/data2/yangfeihong/auto_open_sandboxes/grasp_insert_opt_20261125T230841/visualization_20261126/images/grasp_doorman_push_seed96_poses.png)

五个编号的样本索引依次为 **0, 107, 214, 321, 428**（索引从 0 开始，最后有效索引为 428）。

相应开合角为 0.0°, -34.1°, -60.0°, -60.0°, -7.0°；数值是记录中的关节开合角，不是指尖距离。

![绕行接近：需要保留不同路线模板：原始与简化夹爪](/mnt/data2/yangfeihong/auto_open_sandboxes/grasp_insert_opt_20261125T230841/visualization_20261126/images/grasp_doorman_push_seed96_proxy.png)

同一终点姿态下，左侧为 **52 块原始碰撞体**，右侧为 **52 块简化碰撞体**。握把手的简化主要减少每块多面体的顶点数，保留部件划分，并非把整个夹爪变成一个盒子。

## 3. 原生 CAD：完整场景复核触发回退

案例：`vlnverse_push_episode-seed2_plan_00001`。首个局部简化提案通过了自身检查，但未通过完整几何复核；本页展示的是回退后接受的最终轨迹。这个例子说明简化提案的成功与最终认证成功需要区分。最终接受的是 low51_detour：继续使用低顶点夹爪，并恢复完整场景下的绕行搜索。

![原生 CAD：完整场景复核触发回退：四视图](/mnt/data2/yangfeihong/auto_open_sandboxes/grasp_insert_opt_20261125T230841/visualization_20261126/images/grasp_vlnverse_push_seed2_views.png)

![原生 CAD：完整场景复核触发回退：三个独立时刻](/mnt/data2/yangfeihong/auto_open_sandboxes/grasp_insert_opt_20261125T230841/visualization_20261126/images/grasp_vlnverse_push_seed2_poses.png)

五个编号的样本索引依次为 **0, 86, 172, 258, 344**（索引从 0 开始，最后有效索引为 344）。

相应开合角为 0.0°, -14.9°, -59.9°, -60.0°, -13.3°；数值是记录中的关节开合角，不是指尖距离。

![原生 CAD：完整场景复核触发回退：原始与简化夹爪](/mnt/data2/yangfeihong/auto_open_sandboxes/grasp_insert_opt_20261125T230841/visualization_20261126/images/grasp_vlnverse_push_seed2_proxy.png)

同一终点姿态下，左侧为 **52 块原始碰撞体**，右侧为 **52 块简化碰撞体**。握把手的简化主要减少每块多面体的顶点数，保留部件划分，并非把整个夹爪变成一个盒子。

## 4. 模板插入：先对齐，再进入门缝

案例：`doorman_pull_episode-seed0_plan_00008`。最终选中 cart_align_0.04_0.08。重点看顶视图中轨迹与门板、门框的关系，以及终点放大图中闭合夹爪所占据的空间。

![模板插入：先对齐，再进入门缝：四视图](/mnt/data2/yangfeihong/auto_open_sandboxes/grasp_insert_opt_20261125T230841/visualization_20261126/images/insert_doorman_pull_seed0_views.png)

![模板插入：先对齐，再进入门缝：三个独立时刻](/mnt/data2/yangfeihong/auto_open_sandboxes/grasp_insert_opt_20261125T230841/visualization_20261126/images/insert_doorman_pull_seed0_poses.png)

五个编号的样本索引依次为 **0, 86, 172, 257, 343**（索引从 0 开始，最后有效索引为 343）。

![模板插入：先对齐，再进入门缝：原始与简化夹爪](/mnt/data2/yangfeihong/auto_open_sandboxes/grasp_insert_opt_20261125T230841/visualization_20261126/images/insert_doorman_pull_seed0_proxy.png)

同一终点姿态下，左侧为 **51 块原始碰撞体**，右侧为 **7 块简化碰撞体**。插门搜索合并为七块保守多面体，保留关键指尖部件；支撑方向根据该案例最终插入姿态构造。

## 5. 模板未通过：路线图搜索回退

案例：`doorman_pull_episode-seed40_plan_00008`。首个 cart_align_0.04_0.08 模板在完整认证中失败，最终由 roadmap 回退产生接受轨迹。图中仅绘制保存的最终输出，不混入失败模板。

![模板未通过：路线图搜索回退：四视图](/mnt/data2/yangfeihong/auto_open_sandboxes/grasp_insert_opt_20261125T230841/visualization_20261126/images/insert_doorman_pull_seed40_views.png)

![模板未通过：路线图搜索回退：三个独立时刻](/mnt/data2/yangfeihong/auto_open_sandboxes/grasp_insert_opt_20261125T230841/visualization_20261126/images/insert_doorman_pull_seed40_poses.png)

五个编号的样本索引依次为 **0, 106, 212, 317, 423**（索引从 0 开始，最后有效索引为 423）。

![模板未通过：路线图搜索回退：原始与简化夹爪](/mnt/data2/yangfeihong/auto_open_sandboxes/grasp_insert_opt_20261125T230841/visualization_20261126/images/insert_doorman_pull_seed40_proxy.png)

同一终点姿态下，左侧为 **51 块原始碰撞体**，右侧为 **7 块简化碰撞体**。插门搜索合并为七块保守多面体，保留关键指尖部件；支撑方向根据该案例最终插入姿态构造。

## 6. 原生 CAD 插入：不同门体与对齐走廊

案例：`vlnverse_pull_episode-seed22_plan_00008`。最终选中 cart_align_0.14_0.08。与 Doorman 的规则几何对比，可以直接观察相同规划框架在另一套门体、把手和局部门框碰撞几何上的最终结果。

![原生 CAD 插入：不同门体与对齐走廊：四视图](/mnt/data2/yangfeihong/auto_open_sandboxes/grasp_insert_opt_20261125T230841/visualization_20261126/images/insert_vlnverse_pull_seed22_views.png)

![原生 CAD 插入：不同门体与对齐走廊：三个独立时刻](/mnt/data2/yangfeihong/auto_open_sandboxes/grasp_insert_opt_20261125T230841/visualization_20261126/images/insert_vlnverse_pull_seed22_poses.png)

五个编号的样本索引依次为 **0, 79, 158, 238, 317**（索引从 0 开始，最后有效索引为 317）。

![原生 CAD 插入：不同门体与对齐走廊：原始与简化夹爪](/mnt/data2/yangfeihong/auto_open_sandboxes/grasp_insert_opt_20261125T230841/visualization_20261126/images/insert_vlnverse_pull_seed22_proxy.png)

同一终点姿态下，左侧为 **51 块原始碰撞体**，右侧为 **7 块简化碰撞体**。插门搜索合并为七块保守多面体，保留关键指尖部件；支撑方向根据该案例最终插入姿态构造。

## 这些图能说明什么

这些案例让我们直接检查最终路线是否围绕任务相关的局部几何组织：握把手包含夹爪开合和接触，插门包含对齐与进入间隙。简化表示仍然需要保留影响通过性的指尖、掌部和腕部外形；仅看 TCP 线条会漏掉姿态与开合带来的空间占据。

两个回退案例也展示了当前方案的边界：快速简化提案并非每次都能直接接受，完整认证与回退机制是上一轮最终成功率的一部分。这六例是有意挑选的可视化案例，不能用来重新估算整体成功率。

本报告展示插入的到达轨迹，终点是后续撬门动作的起始姿态。没有把后续门板转动过程叠加在静止门板上；后续撬门的通过状态和耗时来自原有认证记录。

## 数据来源、复现与限制

- 轨迹：实验区 `/mnt/data2/yangfeihong/auto_open_sandboxes/grasp_insert_opt_20261125T230841/results/*_grasp_bounded_v3_0.pt` 和 `results/*_insert_templates_0.pt`；插门读取 `certificate` 中的最终重定时轨迹。
- 认证记录：实验区 `/mnt/data2/yangfeihong/auto_open_sandboxes/grasp_insert_opt_20261125T230841/results/grasp_bounded.jsonl` 中 `bounded_frozen_v3`，以及 `results/insert.jsonl` 中 `templates` 的 trial 0。
- 几何：根据归档碰撞快照与记录的刚体状态恢复；目标把手接触面单独补回显示，避免把规划中允许接触的目标遗漏。解析碰撞体按规划器实际使用的 OBB 表示，网格碰撞体保留三角面。夹爪显示原始凸分解面，不使用视觉外观模型。
- 归档缺少实测机器人各刚体姿态，沿用上一轮由关节状态 FK 重建的模型。这里的认证属于该回放状态下的规划认证，不是新增的物理闭环执行成功证明。
- [机器可读清单与逐例记录](/mnt/data2/yangfeihong/auto_open_sandboxes/grasp_insert_opt_20261125T230841/integration_20261126/visualization_manifest.json) 保存轨迹文件 SHA-256、坐标变换、样本索引和图像路径；[出图脚本](/mnt/data2/yangfeihong/auto_open_sandboxes/grasp_insert_opt_20261125T230841/visualization_20261126/render.py) 与 [报告生成脚本](/mnt/data2/yangfeihong/auto_open_sandboxes/grasp_insert_opt_20261125T230841/visualization_20261126/write_report.py) 位于原临时区；图像与机器可读清单保留在临时区，本文直接引用。

复现绘图（使用保留的实验容器；只向本临时目录写文件）：

```bash
docker start grasp-insert-opt-1125
docker exec grasp-insert-opt-1125 /isaac-sim/python.sh /experiment/visualization_20261126/render.py
python3 /mnt/data2/yangfeihong/auto_open_sandboxes/grasp_insert_opt_20261125T230841/visualization_20261126/write_report.py
```
