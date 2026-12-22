# VLNVerse 全量门开角离线结果（2026-12-21）

状态：**发布前的离线分析记录，数值仅作溯源。** 当前正式净空和逐门限位已按[追加修订](vlnverse_opening_clearance5cm_revision_20261221_zh.md)发布；不能以本页离线表覆盖正式资产属性。

依据[当前资产使用规则](vlnverse_current_asset_policy_zh.md)，计算正式目录全部1187扇门、260个场景，只使用当前修复资产中启用的碰撞几何。逐门沿既定门轴与开向，取闭门起点可连续到达的首次阻挡。

结果：247扇几何开角小于90°，涉及140个场景；其中33扇首先受本门框限制，214扇首先受场景障碍限制。其余940扇的几何边界不小于90°，没有遗留未确定项。小于90°的边界范围为1.09375°—89.953125°；一般显示到0.1°，临界项额外保留三位小数，避免舍入为90.0°。

- [小于90°专项PDF（259页）](/mnt/data2/yangfeihong/auto_open_sandboxes/door_open_angle_all1187_20261221/vlnverse_all1187_max_open_angle_below90_20261221_zh.pdf)：247扇逐门扫掠、接近点、局部截面、距离曲线和台账标识；汇总行可跳转逐门页。
- [全量1187扇CSV](/mnt/data2/yangfeihong/auto_open_sandboxes/door_open_angle_all1187_20261221/results/door_angles_all1187.csv) · [小于90°的CSV](/mnt/data2/yangfeihong/auto_open_sandboxes/door_open_angle_all1187_20261221/results/door_angles_below90.csv)
- [数据与复现脚本ZIP](/mnt/data2/yangfeihong/auto_open_sandboxes/door_open_angle_all1187_20261221/vlnverse_all1187_offline_angles_data_and_scripts_20261221.zip)
- [完整结构化结果](/mnt/data2/yangfeihong/auto_open_sandboxes/door_open_angle_all1187_20261221/results/analysis.json) · [数值核验](/mnt/data2/yangfeihong/auto_open_sandboxes/door_open_angle_all1187_20261221/results/numeric_validation.json)

PDF严格按已确认首事件区间上端小于90°筛选，不按减去余量后的候选限位筛选。仅因0.5°余量使候选值小于90°的门，另见输出目录的 `results/candidate_below90_but_geometry_at_least90.csv`。

近接触阈值0.05mm，区间宽度目标≤0.025°；本批实际最大区间宽度为0.025000°。检查了236106个静态曲线见证点及逐门首事件的运动/静态表面位置。点到三角面核验采用无量纲重心坐标和边投影，避免毫米级小三角面的固定绝对容差误判；开角结果未因此更改。

候选工作限位为几何区间下端减0.5°后向下取到0.1°，仅供审查。180°只是扫描上界；本分析不确定铰链内部真实额定止挡，也不代替PhysX烹饪形状、动力学或机器人流程验收。所有其他门闭合，家具保持当前布置；未应用任务专属家具移除策略。
