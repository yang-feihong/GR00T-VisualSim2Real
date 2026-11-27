# seed7：全部27个放置目标候选的碰撞体多视角图

> 当前输入生成链路已修复，见[独立生成修复与验证报告](pick_place_independent_inputs_20261125_zh.md)。本文图像仍复现11月24日的历史失败输入，不代表修复后重新生成的任务。

实验：2026-11-24 15:08:31，筐内抓取 → 外部放置，`kujiale_0094`，seed7。候选由该轮冻结代码和第2102帧的规划输入重建。这里展示每个目标姿态对应的**夹爪、所持物和桌面碰撞体**，不是流程图。

**物体身份更正：这27张图全部使用本轮筐内取出的睫毛膏纸盒。A点原本为历史外部seed7的另一件果汁包装选定；原果汁包装在原摆放姿态下投影完全在桌面内，纸盒中心候选约82.9%在桌面内。详见[原选点物体与本轮物体对照](seed7_place_20261124T150831_analysis_zh.md)。**

**共27个候选，每个4个视角，共108个视角。编号从0开始，编号8是历史最终采用方案。**

所有图使用相同局部坐标、相同视角和比例。坐标等于世界坐标减去房间原点 `(-1856,512,0) m`。

- 橙色：指定桌面碰撞体；蓝色：规划开始时夹持状态的夹爪碰撞体；紫色：物体在该候选姿态下的碰撞体。
- A：原目标在桌面的投影；B：根据规划时夹持关系推算的物体中心；C：该候选的机械臂末端目标。
- 每张图包括斜视、俯视XY、正视XZ、侧视YZ。末端坐标轴随候选朝向旋转。
- 固定夹持关系，未模拟滑动或落放。未给未采用候选补画整条机械臂：这些候选的整臂逆解没有保存，不能把任意整臂姿态当作其真实结果。
- 历史记录只保存27个端点检查、12个通过、1次完整路径尝试以及最终编号8，没有保存逐候选通过掩码与分数。**以下除编号8外均不标注通过或失败；几何图也不等于重新完成了可达性或碰撞验算。**

夹爪三角面来自先前恢复的部署机器人碰撞网格，按本轮规划输入的关节、根位姿和EE位姿变换到各候选；房间和物体沿用前述seed7碰撞几何。端点重建调用该轮冻结的 `release_pose`、`release_height_bank`、`fallback_wrist_bank`、`grasp_orientation`；编号8的末端位置与历史记录在2微米容差内一致。

[全部27页四视角PDF](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/candidates/seed7_all27_multiview.pdf) · [全部候选坐标与朝向JSON](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/candidates/candidates.json) · [原seed7分析](seed7_place_20261124T150831_analysis_zh.md)

## 全部27个候选的俯视总览

总览只展示物体投影与桌面边缘的位置关系；夹爪与其余视角在后续逐候选图中。

![seed7全部27个放置目标候选俯视总览](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/candidates/all27_top_overview.png)

## 候选参数索引

|编号|候选类别|水平偏移X、Y，cm|手腕倾角 / 局部方向角|末端高度，cm|
|---:|---|---|---|---:|
|00|中心高度|+0，+0|0°|48.41|
|01|中心高度|+0，+0|0°|50.70|
|02|中心高度|+0，+0|0°|53.00|
|03|水平偏移|-3，+0|0°|53.00|
|04|水平偏移|+3，+0|0°|53.00|
|05|水平偏移|+0，-3|0°|53.00|
|06|水平偏移|+0，+3|0°|53.00|
|07|水平偏移|-3，-3|0°|53.00|
|08|水平偏移（历史采用）|-3，+3|0°|53.00|
|09|水平偏移|+3，-3|0°|53.00|
|10|水平偏移|+3，+3|0°|53.00|
|11|手腕倾斜|+0，+0|5° / 0°|53.00|
|12|手腕倾斜|+0，+0|5° / 90°|53.00|
|13|手腕倾斜|+0，+0|5° / 180°|53.00|
|14|手腕倾斜|+0，+0|5° / 270°|53.00|
|15|手腕倾斜|+0，+0|10° / 0°|53.00|
|16|手腕倾斜|+0，+0|10° / 90°|53.00|
|17|手腕倾斜|+0，+0|10° / 180°|53.00|
|18|手腕倾斜|+0，+0|10° / 270°|53.00|
|19|手腕倾斜|+0，+0|15° / 0°|53.00|
|20|手腕倾斜|+0，+0|15° / 90°|53.00|
|21|手腕倾斜|+0，+0|15° / 180°|53.00|
|22|手腕倾斜|+0，+0|15° / 270°|53.00|
|23|手腕倾斜|+0，+0|20° / 0°|53.00|
|24|手腕倾斜|+0，+0|20° / 90°|53.00|
|25|手腕倾斜|+0，+0|20° / 180°|53.00|
|26|手腕倾斜|+0，+0|20° / 270°|53.00|

方向角是代码生成附加手腕旋转时使用的局部方位角，不能直接理解成世界坐标的朝向。

## 候选 00：中心高度

末端目标 C = `(1.2321, -0.2034, 0.4841) m`。

![候选 00：中心高度，夹爪、物体与桌面四视角碰撞体](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/candidates/candidate_00_multiview.png)

## 候选 01：中心高度

末端目标 C = `(1.2321, -0.2034, 0.5070) m`。

![候选 01：中心高度，夹爪、物体与桌面四视角碰撞体](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/candidates/candidate_01_multiview.png)

## 候选 02：中心高度

末端目标 C = `(1.2321, -0.2034, 0.5300) m`。

![候选 02：中心高度，夹爪、物体与桌面四视角碰撞体](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/candidates/candidate_02_multiview.png)

## 候选 03：水平偏移

末端目标 C = `(1.2021, -0.2034, 0.5300) m`。 水平偏移：X -3 cm、Y +0 cm。

![候选 03：水平偏移，夹爪、物体与桌面四视角碰撞体](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/candidates/candidate_03_multiview.png)

## 候选 04：水平偏移

末端目标 C = `(1.2621, -0.2034, 0.5300) m`。 水平偏移：X +3 cm、Y +0 cm。

![候选 04：水平偏移，夹爪、物体与桌面四视角碰撞体](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/candidates/candidate_04_multiview.png)

## 候选 05：水平偏移

末端目标 C = `(1.2321, -0.2334, 0.5300) m`。 水平偏移：X +0 cm、Y -3 cm。

![候选 05：水平偏移，夹爪、物体与桌面四视角碰撞体](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/candidates/candidate_05_multiview.png)

## 候选 06：水平偏移

末端目标 C = `(1.2321, -0.1734, 0.5300) m`。 水平偏移：X +0 cm、Y +3 cm。

![候选 06：水平偏移，夹爪、物体与桌面四视角碰撞体](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/candidates/candidate_06_multiview.png)

## 候选 07：水平偏移

末端目标 C = `(1.2021, -0.2334, 0.5300) m`。 水平偏移：X -3 cm、Y -3 cm。

![候选 07：水平偏移，夹爪、物体与桌面四视角碰撞体](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/candidates/candidate_07_multiview.png)

## 候选 08：水平偏移（历史最终采用）

末端目标 C = `(1.2021, -0.1734, 0.5300) m`。 水平偏移：X -3 cm、Y +3 cm。

![候选 08：水平偏移（历史最终采用），夹爪、物体与桌面四视角碰撞体](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/candidates/candidate_08_multiview.png)

## 候选 09：水平偏移

末端目标 C = `(1.2621, -0.2334, 0.5300) m`。 水平偏移：X +3 cm、Y -3 cm。

![候选 09：水平偏移，夹爪、物体与桌面四视角碰撞体](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/candidates/candidate_09_multiview.png)

## 候选 10：水平偏移

末端目标 C = `(1.2621, -0.1734, 0.5300) m`。 水平偏移：X +3 cm、Y +3 cm。

![候选 10：水平偏移，夹爪、物体与桌面四视角碰撞体](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/candidates/candidate_10_multiview.png)

## 候选 11：手腕倾斜

末端目标 C = `(1.2379, -0.1983, 0.5300) m`。 附加倾角 5°，局部方向角 0°。

![候选 11：手腕倾斜，夹爪、物体与桌面四视角碰撞体](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/candidates/candidate_11_multiview.png)

## 候选 12：手腕倾斜

末端目标 C = `(1.2371, -0.2092, 0.5300) m`。 附加倾角 5°，局部方向角 90°。

![候选 12：手腕倾斜，夹爪、物体与桌面四视角碰撞体](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/candidates/candidate_12_multiview.png)

## 候选 13：手腕倾斜

末端目标 C = `(1.2263, -0.2084, 0.5300) m`。 附加倾角 5°，局部方向角 180°。

![候选 13：手腕倾斜，夹爪、物体与桌面四视角碰撞体](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/candidates/candidate_13_multiview.png)

## 候选 14：手腕倾斜

末端目标 C = `(1.2270, -0.1976, 0.5300) m`。 附加倾角 5°，局部方向角 270°。

![候选 14：手腕倾斜，夹爪、物体与桌面四视角碰撞体](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/candidates/candidate_14_multiview.png)

## 候选 15：手腕倾斜

末端目标 C = `(1.2438, -0.1932, 0.5300) m`。 附加倾角 10°，局部方向角 0°。

![候选 15：手腕倾斜，夹爪、物体与桌面四视角碰撞体](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/candidates/candidate_15_multiview.png)

## 候选 16：手腕倾斜

末端目标 C = `(1.2421, -0.2150, 0.5300) m`。 附加倾角 10°，局部方向角 90°。

![候选 16：手腕倾斜，夹爪、物体与桌面四视角碰撞体](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/candidates/candidate_16_multiview.png)

## 候选 17：手腕倾斜

末端目标 C = `(1.2206, -0.2133, 0.5300) m`。 附加倾角 10°，局部方向角 180°。

![候选 17：手腕倾斜，夹爪、物体与桌面四视角碰撞体](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/candidates/candidate_17_multiview.png)

## 候选 18：手腕倾斜

末端目标 C = `(1.2220, -0.1918, 0.5300) m`。 附加倾角 10°，局部方向角 270°。

![候选 18：手腕倾斜，夹爪、物体与桌面四视角碰撞体](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/candidates/candidate_18_multiview.png)

## 候选 19：手腕倾斜

末端目标 C = `(1.2497, -0.1881, 0.5300) m`。 附加倾角 15°，局部方向角 0°。

![候选 19：手腕倾斜，夹爪、物体与桌面四视角碰撞体](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/candidates/candidate_19_multiview.png)

## 候选 20：手腕倾斜

末端目标 C = `(1.2470, -0.2207, 0.5300) m`。 附加倾角 15°，局部方向角 90°。

![候选 20：手腕倾斜，夹爪、物体与桌面四视角碰撞体](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/candidates/candidate_20_multiview.png)

## 候选 21：手腕倾斜

末端目标 C = `(1.2151, -0.2181, 0.5300) m`。 附加倾角 15°，局部方向角 180°。

![候选 21：手腕倾斜，夹爪、物体与桌面四视角碰撞体](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/candidates/candidate_21_multiview.png)

## 候选 22：手腕倾斜

末端目标 C = `(1.2171, -0.1861, 0.5300) m`。 附加倾角 15°，局部方向角 270°。

![候选 22：手腕倾斜，夹爪、物体与桌面四视角碰撞体](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/candidates/candidate_22_multiview.png)

## 候选 23：手腕倾斜

末端目标 C = `(1.2556, -0.1830, 0.5300) m`。 附加倾角 20°，局部方向角 0°。

![候选 23：手腕倾斜，夹爪、物体与桌面四视角碰撞体](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/candidates/candidate_23_multiview.png)

## 候选 24：手腕倾斜

末端目标 C = `(1.2519, -0.2263, 0.5300) m`。 附加倾角 20°，局部方向角 90°。

![候选 24：手腕倾斜，夹爪、物体与桌面四视角碰撞体](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/candidates/candidate_24_multiview.png)

## 候选 25：手腕倾斜

末端目标 C = `(1.2099, -0.2226, 0.5300) m`。 附加倾角 20°，局部方向角 180°。

![候选 25：手腕倾斜，夹爪、物体与桌面四视角碰撞体](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/candidates/candidate_25_multiview.png)

## 候选 26：手腕倾斜

末端目标 C = `(1.2122, -0.1805, 0.5300) m`。 附加倾角 20°，局部方向角 270°。

![候选 26：手腕倾斜，夹爪、物体与桌面四视角碰撞体](/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208/analysis/seed7_place_20261125/candidates/candidate_26_multiview.png)
