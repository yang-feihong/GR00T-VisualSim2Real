# 外部22例初始化复查与视频

**原22例已逐次核查。5例被静态支撑模型排除；其余17例中16例曾经通过初始化。反复复核把轻微状态变化不断转成新的检查，最终撤销了部分已通过环境。**

本页将原实验的逐次证据与带录像复跑分开；不把“检查次数耗尽”当作根因。这里只复查初始化，没有重测抓取成功率，也没有放宽或修改初始化规则。

## 录像与逐例结果

当前已整理物理初始化录像 **1/17**，布局诊断可视化 **5/5**。物理录像为实时速度，并附目标局部放大版（如已生成）；时间和检查状态直接标在画面上。布局诊断是原候选计算的可视化，5例没有进入物理仿真，不能冒充物理初始化录像。

|seed|目标|原实验检查情况|带录像复查|视频|
|---:|---|---|---|---|
|35|lightwheel_Juice012|1000个布局候选均被排除|复现：支撑检查0/1000|[布局诊断，非物理仿真](../datasets/pick/analysis/external_initialization22_20261110/videos/seed_35_layout_diagnostic.mp4)|
|36|lightwheel_Mayonnaise011|1000个布局候选均被排除|复现：支撑检查0/1000|[布局诊断，非物理仿真](../datasets/pick/analysis/external_initialization22_20261110/videos/seed_36_layout_diagnostic.mp4)|
|54|012_strawberry|1000个布局候选均被排除|复现：支撑检查0/1000|[布局诊断，非物理仿真](../datasets/pick/analysis/external_initialization22_20261110/videos/seed_54_layout_diagnostic.mp4)|
|57|gso_Toysmith_Windem_Up_Flippin_Animals_Dog|7条记录，0条记为通过|未通过：selected_settled_pose_group_matched|[六视角](../datasets/pick/analysis/external_initialization22_20261110/videos/seed_57_initialization.mp4) · [目标放大](../datasets/pick/analysis/external_initialization22_20261110/videos/seed_57_target_zoom.mp4)|
|102|lightwheel_CookieDoughBall006|1000个布局候选均被排除|复现：支撑检查0/1000|[布局诊断，非物理仿真](../datasets/pick/analysis/external_initialization22_20261110/videos/seed_102_layout_diagnostic.mp4)|
|103|lightwheel_CreamCheeseStick001|8条记录，6条记为通过|录像复跑进行中|生成中|
|106|058_golf_ball|8条记录，5条记为通过|录像复跑进行中|生成中|
|111|012_strawberry|8条记录，6条记为通过|录像复跑进行中|生成中|
|115|gso_Cole_Hardware_Mini_Honey_Dipper|8条记录，7条记为通过|录像复跑进行中|生成中|
|128|gso_Cole_Hardware_Mini_Honey_Dipper|7条记录，5条记为通过|录像复跑进行中|生成中|
|129|gso_Cole_Hardware_Mini_Honey_Dipper|8条记录，5条记为通过|录像复跑进行中|生成中|
|130|040_large_marker|7条记录，2条记为通过|录像复跑进行中|生成中|
|133|057_racquetball|7条记录，5条记为通过|录像复跑进行中|生成中|
|134|073-a_lego_duplo|7条记录，5条记为通过|录像复跑进行中|生成中|
|136|018_plum|8条记录，5条记为通过|录像复跑进行中|生成中|
|139|extwin_lemon_003|8条记录，6条记为通过|录像复跑进行中|生成中|
|146|058_golf_ball|8条记录，7条记为通过|录像复跑进行中|生成中|
|157|lightwheel_CookieDoughBall001|8条记录，6条记为通过|录像复跑进行中|生成中|
|158|017_orange|8条记录，7条记为通过|录像复跑进行中|生成中|
|174|extwin_lemon_003|8条记录，6条记为通过|录像复跑进行中|生成中|
|183|gso_Perricone_MD_No_Mascara_Mascara|8条记录，4条记为通过|录像复跑进行中|生成中|
|184|lightwheel_HotdogBun005|1000个布局候选均被排除|复现：支撑检查0/1000|[布局诊断，非物理仿真](../datasets/pick/analysis/external_initialization22_20261110/videos/seed_184_layout_diagnostic.mp4)|

## 反复复核实际在检查什么

初始化同时要求：机器人稳定25帧，目标与全部已安装干扰物最近15帧的位置变化不超过1mm、姿态变化不超过0.003rad（约0.172°），没有超限非足接触，支撑正确，且目标仍属于抽中的主要落姿组。

此外，已通过环境等待同批其他环境时仍继续物理演化。最终复核比较其与上次通过状态的差异：底盘或物体位置/四元数任一分量变化超过0.001，或任一关节角变化超过0.001rad，就触发再次检查。这里的关节包括腿部；四元数分量变化也不等同于“跨落姿组”。该触发规则比“仍在同一落姿组且已落稳”的含义更广。

因此会出现两条路径：

1. 每次物理检查都通过，但球体缓慢自转、干扰物缓慢转动或机器狗保持平衡时的关节微调又触发复核。它们不是一次次物理检查失败，而是重复消耗检查预算。
2. 曾通过检查，之后在共享等待中某个物体的15帧姿态变化略超0.172°，于是整条环境重置/重采样；新状态再次通过后还要等待其他环境，形成反馈循环。

原记录中的蜂蜜棒115、高尔夫球146、橙子158没有保存任何一条物理条件不通过的检查；其最后一条记录的所有条件仍为真，`accepted`却因预算耗尽被改为假。其他7例预算终止中有过真正不通过的检查，但也多次通过，必须把两者区分。

量化例子：高尔夫球146在第960～1600物理步之间，中心仅移动约0.015mm，姿态缓慢变化1.75°；它可以在每个短窗口内通过稳定检查，同时累积姿态变化又反复触发复核。橙子158同一段中心位移约0.000015mm、姿态变化1.95°。这证明“姿态分量变了”并不等于“目标滚离了原位置”。详见[相邻检查的运动量](../datasets/pick/analysis/external_initialization22_20261110/check_motion_examples.json)。

## 原来6例“未稳定”的具体对象

这些是原实验最后一次带失败条件的物理检查数值。位置变化均很小，越界项是姿态变化；它们描述数值门槛触发，不声称画面中发生明显倾倒。

|seed|越界对象|15帧位置变化|15帧姿态变化|
|---:|---|---:|---:|
|111|干扰物：柠檬extwin_lemon_001|0.150mm|0.186°|
|128|干扰物：玩具狗|0.187mm|0.213°|
|130|干扰物：柠檬瓣LemonWedge007|0.079mm|0.217°|
|133|目标壁球；干扰高尔夫球|0.184／0.150mm|0.329／0.177°|
|134|目标乐高|0.143mm|0.177°|
|136|目标李子|0.177mm|0.209°|

记号笔130的5次不通过均来自干扰物，而不是记号笔目标。这不能归因成“目标物体难以落稳”。草莓111也主要被干扰柠檬卡住。完整每次检查的失败项、具体payload编号与变化量见[逐次机制记录](../datasets/pick/analysis/external_initialization22_20261110/original_mechanisms.json)。payload 0为目标，1起为干扰物。

## 5例布局候选为何全部被排除

复跑1000候选/seed，原检查计数全部重现。直接卡住的是`flat_supported`：该检查从选定姿态的碰撞外壳底部2mm范围提取接触点，构造支撑多边形，再要求碰撞壳体质心投影离其边界至少1mm。对这5例，质心投影位于所取底部接触多边形之外，所有位置都被拒绝；即使局部支撑面平整、接触射线均命中，也无法通过。

|seed|目标|1000候选中全部接触探针命中的数量|通过支撑检查|
|---:|---|---:|---:|
|35|lightwheel_Juice012|796|0|
|36|lightwheel_Mayonnaise011|848|0|
|54|012_strawberry|786|0|
|102|lightwheel_CookieDoughBall006|899|0|
|184|lightwheel_HotdogBun005|887|0|

这说明失败不是简单的“房间没有地方放”，而是选定物体姿态与当前静态支撑模型不兼容。静态模型不允许物体先微倾、微滚后落稳；仅凭这个结果，不能证明物理上没有合法落姿。是否需要修改支撑模型或姿态取样，应另行决定，本次未修改。诊断图同时画出底部接触点、支撑多边形和质心投影；布局候选图只显示候选位置，未伪装成实景录像。

## 玩具狗57：确实跨了主要落姿组

原实验7次检查都满足稳定条件，但均未落在抽中的“倒放”组，与该组最近支持方向相差约81.8°。单例录像复跑也7次因同一条件未通过。它与微小角度超限或重复复核是不同机制。录像包含每次重摆、落下和落稳；相机因重采样而换位不代表机器狗主动行走。

## 复查范围与证据边界

物理复跑使用原rank级`prepared_scenes.json`中的初始配置，不使用被重采样改写后的最终`episode.json`。玩具狗57单例运行，其余16例分成四卡各4环境；同批等待长度与原100环境实验不同，因此新的通过/失败不能替换上一轮统计。原失败归因依据原逐次检查，录像用于核对物理过程。当前工作区已含用户要求的3rad/s关节目标限速及高处40～50cm停车间距；初始化结束后仅运行1步，不把它作为抓取复测。

[输入来源](../datasets/pick/analysis/external_initialization22_20261110/input_provenance.json) · [原22例清单](../datasets/pick/analysis/external_initialization22_20261110/original22.json) · [物理录像复查记录](../datasets/pick/analysis/external_initialization22_20261110/physical_recheck.json) · [布局复跑记录](../datasets/pick/analysis/external_initialization22_20261110/sampling5_results.json) · [支撑模型诊断量](../datasets/pick/analysis/external_initialization22_20261110/sampling5_mechanisms.json)
