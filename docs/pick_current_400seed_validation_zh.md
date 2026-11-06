# 抓取400 seed实验结果

实验日期：2026-11-06。外部、筐内各200 seed（0–199），各使用两张GPU，每卡100环境并行canonical，最大5000控制步。所有400个seed均有最终结果，两类任务均正常结束。成功按完整抓取及保持的严格验收统计，包含初始化失败，未剔除困难场景。

## 成功率

|任务|成功|失败|成功率|其中经一次重试成功|
|---|---:|---:|---:|---:|
|外部|144/200|56|72.0%|21|
|筐内|130/200|70|65.0%|28|
|合计|274/400|126|68.5%|49|

前伸同时搜索65种姿态、每种50个深度。满足伸入至少3cm或物体该候选轴向尺度25%后，优先较小倾角，同倾角优先更深。俯抓固定竖直向下前伸，侧抓沿固定水平方向前伸，姿态倾斜不改变运动方向。抬起允许连续转腕；规划至少抬升100mm、离地300mm，实际验收90mm、290mm，随后保持50帧。抬起或保持时掉落允许一次完整重试。

## 失败分布

|最终失败阶段|外部|筐内|合计|
|---|---:|---:|---:|
|初始化|9|0|9|
|预抓取|4|1|5|
|前伸|17|36|53|
|闭合|2|1|3|
|抬起|21|31|52|
|掉落恢复|3|1|4|
|合计|56|70|126|

**前伸和抬起占105/126个失败（83.3%），是本轮的主体问题。** 按最终失败阶段计数；同一seed首次掉落、重试后在前伸失败，只计入前伸，不重复统计。

## 抬起：51个案例触发持物丢失判定

外部21个、筐内30个在抬起时触发持物丢失判定，均已进行一次重试。判定依据是物体相对EE的位置漂移达到15mm并连续10帧，而不是要求双侧接触力归零。因此这个标签本身不等于已经完全脱离夹爪。50个案例在最后一次尝试结束时物体净抬升不足10mm，表现为没有被带起或已经回落；筐内156需要单独看待，见下文。

|两次抬起尝试中的最高物体抬升|外部|筐内|
|---|---:|---:|
|两次均不足10mm|8|10|
|最高达到10mm、但不足90mm|7|17|
|至少一次达到90mm、随后仍掉落|6|3|

以每次LIFT_OBJECT入口的物体高度为参照，按两次尝试中的最大抬升分组；这是描述运动的统计，不替代最终验收。外部126两次只升约0.3/0.1mm；外部84曾升166.9mm，回落后重试仅升29.7mm。筐内5第一次只升1.35mm，第二次升95.11mm后回落；筐内58两次分别升71.68/46.70mm后回落。对应视频包含闭合、首次抬起、恢复、第二次抓取及最终掉落。

控制与受力记录还显示一个具体问题：闭合阶段达到双侧接触后会保持开度，并做横向卸力反馈；进入抬起后改为继续向全闭合目标收拢，不再延续这套接触平衡反馈。发布开度经过限速，例中首帧向闭合方向变化0.016rad，并非一步跳到全闭合。筐内5首次闭合末双侧约2.62/3.19N，进入抬起后的前10帧峰值升至14.85/14.22N，随后夹爪接近全闭合，物体最高只升1.35mm。筐内58同一阶段切换附近从5.75/4.20N升至22.96/23.58N。

这说明闭合验收时的平衡接触没有被原样保持到抬起阶段，继续收拢及缺少接触卸力是明确的控制差异，可能促成挤移、接触位置变化或滑脱；目前没有对照实验能把51个案例全部归因于这一项，也不能只凭力峰值判为摩擦不足。

**筐内156没有足够证据称为真实脱落。** 最后一次尝试终止时物体仍净升41.67mm，而且仍处于该次最高点，双侧接触力约22.17/20.95N。此时触发的是15mm相对位置漂移条件；记录在终止点结束，不能断言后续必定掉落。它属于持物判据可能提前终止的案例，不能与已经回落的50个混为一谈。

## 前伸：规划受限与执行不到位分别统计

|前伸终止原因|外部|筐内|
|---|---:|---:|
|搜索未找到同时满足双侧支撑、可达性及间隙的深度|8|22|
|有候选，但伸入同时不足3cm和物体轴向尺度25%|2|14|
|候选生成后，发布前轨迹可达性检查未通过|3|0|
|已执行，未连续满足到位条件而超时|3|0|
|执行期间发生异常非足部环境接触|1|0|

前两行发生在实际前伸之前。后面的3个轨迹检查拒绝也没有执行前伸；超时和异常接触才是执行阶段的问题。

### 筐内：几何限制占主体，但存在过于保守的碰撞排除

对全部36个前伸失败恢复其记录状态，进行约束拆分复算。恢复帧与保存的前伸起点位置差最大0.252mm；使用原物体、干扰物、机身和场景几何，保留原来的65姿态×50深度搜索。结果为：

|离线检查结果|数量|能说明什么|
|---|---:|---|
|保留环境几何、移除机械臂可达性检查，仍不足；再移除背筐及机身组件几何后可解|29|背筐/机身几何检查是主要阻塞|
|移除背筐/机身组件仍不足，移除其余环境几何后可解|6|还受到场景或其他物体的几何限制|
|保留全部环境，仅移除机械臂可达性检查就可解|1|筐内170受到机械臂路径求解约束|

进一步按背筐部件拆分，28个案例仅保留侧壁时仍无法达到所需深度；单独保留筐底或机身组件时，36个都存在足够深的几何方案。部件单独检查的可解结果不代表组合环境一定可解。

**其中至少5个案例，不能认定为实际无空间抓取。** 筐内12、19、137、147、176在停用移动爪保守包络后找到完整可达候选；再用实际夹爪各碰撞体凸包，对整条对准/前伸路径及闭合扫掠共135个位姿进行独立检查，均避开膨胀6mm的背筐碰撞体，其余环境间隙检查也通过。这说明这些方案是被在线包络过于保守地排除了。

|筐内seed|独立复核通过候选的倾角|物体伸入深度|该候选最低要求|
|---|---:|---:|---:|
|12|15°|13.07mm|11.44mm|
|19|15°|25.33mm|9.26mm|
|137|15°|19.82mm|11.52mm|
|147|15°|19.96mm|14.33mm|
|176|10°|20.65mm|11.39mm|

这5个是离线候选通过，不计为物理抓取成功。相同复核中，135的替代候选与移动爪碰撞体发生间隙冲突；170的候选既未通过完整可达性检查，也有碰撞体间隙冲突，不能用它们证明存在可执行路线。其余案例仅确认当前搜索受几何约束，未证明连续空间内绝对无解。

筐内19在线只选到伸入3.08mm的候选，低于7.46mm要求，因此没有执行前伸；上表替代候选的倾角不同，物体轴向投影尺度随之改变，最低深度按各自姿态计算。对应视频展示的是实际停止的位置，不是离线候选的执行录像。

### 外部：10个深度规划终止、3个发布检查终止、4个执行终止

对10个未选到足够深度的案例拆分约束：7个（26、31、36、58、88、103、156）在移除可达性检查后仍无足够深度，移除环境几何后可解；只保留房间几何时也不可解，说明静态场景/支撑面限制已足以阻塞当前候选。其余3个（17、25、46）保留环境几何、只移除可达性检查即有解，属于当前机械臂路径求解没有给出可用方案，不能直接认定为目标靠障碍太近。

外部31最多进入6.36mm，最低要求13.12mm，因此未执行前伸。外部17没有通过全部检查的候选。视频分别展示这两种停止位置。

外部72、149、169生成候选后，在发布完整路径时被拒绝。72的前伸第0点出现386.8mm位置求解残差；149在第253点出现姿态残差不达标；169在对准第287点姿态残差刚超过阈值。它们的规划诊断中关节最小余量均为0.001rad。这里能确认的是求解/检查未给出可发布路径，不能据此断言物理无解，也不是实际前伸途中撞停。

外部27、146、192实际执行了前伸，但到位条件没有连续满足。146结束时EE位置误差7.59mm，超过4mm；192实际高度误差2.18mm，超过低处高度反馈的1.5mm要求；27位置误差8.39mm、高度误差3.87mm。低处反馈均已启用。外部76在执行期间因异常非足部环境接触终止。

## 其他阶段

外部9个初始化失败中，6个已经生成并物理放置场景，但最终15帧物体稳定窗口未通过；其中93还未通过机器狗25帧稳定要求。这6个最终检查均满足“所有物体得到支撑”和“仍在原支撑物上”，不能描述为物体掉下支撑面。另3个（67、98、125）在GPU位置采样阶段没有生成有效初始场景。canonical没有保存这6个的初始化逐帧状态，无法从本轮记录补出该过程视频；采样未生成场景的3个没有对应物理运动。

5个预抓取失败（外部1、22、49、54，筐内68）均未搜索到通过检查的预抓取路径，不能仅据此认定环境确实无解。3个闭合超时（外部61、127，筐内22）没有连续满足双侧接触与稳定条件。4个掉落恢复失败（外部82、112、150，筐内114）未找到可达且有足够间隙的退开路径。

此外，筐内121首次实际抬起后掉落，第二次闭合完成，但抬起发布检查在第315个采样点拒绝了轨迹；本次没有执行第二次抬起。该例按最终失败阶段计入抬起规划，区别于前述51个持物丢失判定案例。

## 典型过程视频

视频均从本轮canonical保存的实际物理状态补图，不推进物理。六视角标注seed、原控制帧号、阶段及仿真时间，每4控制帧取样，以12.5fps按原速度播放。视频时间从所列控制帧起算；短片中未出现前伸动作的案例，实际记录就是在发布前停止，不用静止片段暗示执行过前伸。

### 外部126：双侧接触后，物体两次都基本没有被带起

**物体：火鸡肉片**（资产编号：`lightwheel_TurkeySlice004`）。

两次物体最高抬升约0.3mm、0.1mm，随后失去夹持。

原控制帧 1513–4539，片长 60.56秒。

阶段定位：1.00s GRASP_OBJECT；21.08s LIFT_OBJECT；23.54s RECOVER_DROPPED_OBJECT；33.88s APPROACH_OBJECT；34.56s MOVE_TO_GRASP；35.44s AXIAL_INSERT；51.14s GRASP_OBJECT；57.82s LIFT_OBJECT。

<video controls preload="metadata" width="100%" poster="../artifacts/pick_current_400_20261106T152912/videos/external_126/poster.jpg" src="../artifacts/pick_current_400_20261106T152912/videos/external_126/external_126_six.mp4"></video>

[打开视频](../artifacts/pick_current_400_20261106T152912/videos/external_126/external_126_six.mp4)

### 外部84：先带起，随后脱落

**物体：热狗面包**（资产编号：`lightwheel_HotdogBun007`）。

第一次最高抬升166.9mm后脱落；重试最高抬升29.7mm后再次脱落。

原控制帧 1388–3093，片长 34.16秒。

阶段定位：1.00s GRASP_OBJECT；2.94s LIFT_OBJECT；10.28s RECOVER_DROPPED_OBJECT；12.52s APPROACH_OBJECT；13.20s MOVE_TO_GRASP；14.12s AXIAL_INSERT；27.90s GRASP_OBJECT；29.98s LIFT_OBJECT。

<video controls preload="metadata" width="100%" poster="../artifacts/pick_current_400_20261106T152912/videos/external_84/poster.jpg" src="../artifacts/pick_current_400_20261106T152912/videos/external_84/external_84_six.mp4"></video>

[打开视频](../artifacts/pick_current_400_20261106T152912/videos/external_84/external_84_six.mp4)

### 筐内5：第二次已抬升约95mm，随后脱落

**物体：瓢虫串珠**（资产编号：`gso_LADYBUG_BEAD`）。

首次抬升最高1.35mm；第二次最高95.11mm，最终回到支撑面附近。

原控制帧 451–1555，片长 22.16秒。

阶段定位：1.00s GRASP_OBJECT；3.16s LIFT_OBJECT；5.46s RECOVER_DROPPED_OBJECT；7.26s MOVE_TO_GRASP；9.52s AXIAL_INSERT；13.78s GRASP_OBJECT；15.16s LIFT_OBJECT。

<video controls preload="metadata" width="100%" poster="../artifacts/pick_current_400_20261106T152912/videos/basket_5/poster.jpg" src="../artifacts/pick_current_400_20261106T152912/videos/basket_5/basket_5_six.mp4"></video>

[打开视频](../artifacts/pick_current_400_20261106T152912/videos/basket_5/basket_5_six.mp4)

### 筐内156：物体仍在上升，但相对位置漂移触发终止

**物体：棉花糖**（资产编号：`lightwheel_Marshmallow003`）。

最后一次净升41.67mm，终止时仍有双侧接触，不能仅据失败标签认定已脱落。

原控制帧 360–1450，片长 21.84秒。

阶段定位：1.00s GRASP_OBJECT；2.60s LIFT_OBJECT；7.70s RECOVER_DROPPED_OBJECT；9.34s MOVE_TO_GRASP；10.20s AXIAL_INSERT；15.06s GRASP_OBJECT；17.22s LIFT_OBJECT。

<video controls preload="metadata" width="100%" poster="../artifacts/pick_current_400_20261106T152912/videos/basket_156/poster.jpg" src="../artifacts/pick_current_400_20261106T152912/videos/basket_156/basket_156_six.mp4"></video>

[打开视频](../artifacts/pick_current_400_20261106T152912/videos/basket_156/basket_156_six.mp4)

### 筐内58：两次抬起均中途掉落

**物体：金枪鱼罐头**（资产编号：`007_tuna_fish_can`）。

两次最高抬升71.68mm、46.70mm，均未保持夹持。

原控制帧 301–1303，片长 20.08秒。

阶段定位：1.00s GRASP_OBJECT；1.90s LIFT_OBJECT；7.88s RECOVER_DROPPED_OBJECT；9.62s MOVE_TO_GRASP；10.76s AXIAL_INSERT；15.36s GRASP_OBJECT；16.26s LIFT_OBJECT。

<video controls preload="metadata" width="100%" poster="../artifacts/pick_current_400_20261106T152912/videos/basket_58/poster.jpg" src="../artifacts/pick_current_400_20261106T152912/videos/basket_58/basket_58_six.mp4"></video>

[打开视频](../artifacts/pick_current_400_20261106T152912/videos/basket_58/basket_58_six.mp4)

### 筐内17：前伸候选未通过几何检查

**物体：虾**（资产编号：`lightwheel_Shrimp008`）。

实际停止在前伸发布前；离线去除机械臂可达性约束仍无足够深度，移除背筐/机身几何后有解。

原控制帧 101–196，片长 1.92秒。

阶段定位：1.50s AXIAL_INSERT。

<video controls preload="metadata" width="100%" poster="../artifacts/pick_current_400_20261106T152912/videos/basket_17/poster.jpg" src="../artifacts/pick_current_400_20261106T152912/videos/basket_17/basket_17_six.mp4"></video>

[打开视频](../artifacts/pick_current_400_20261106T152912/videos/basket_17/basket_17_six.mp4)

### 筐内19：伸入深度不足，未执行前伸

**物体：火鸡肉片**（资产编号：`lightwheel_TurkeySlice004`）。

在线伸入3.08mm、要求7.46mm；独立碰撞体复核找到15°、伸入25.33mm的替代候选，视频不包含该离线候选执行。

原控制帧 61–192，片长 2.64秒。

阶段定位：1.50s AXIAL_INSERT。

<video controls preload="metadata" width="100%" poster="../artifacts/pick_current_400_20261106T152912/videos/basket_19/poster.jpg" src="../artifacts/pick_current_400_20261106T152912/videos/basket_19/basket_19_six.mp4"></video>

[打开视频](../artifacts/pick_current_400_20261106T152912/videos/basket_19/basket_19_six.mp4)

### 外部31：场景间隙限制了可用深度

**物体：桃子**（资产编号：`015_peach`）。

在线伸入6.36mm、要求13.12mm，在实际前伸前结束。

原控制帧 346–484，片长 2.80秒。

阶段定位：1.50s AXIAL_INSERT。

<video controls preload="metadata" width="100%" poster="../artifacts/pick_current_400_20261106T152912/videos/external_31/poster.jpg" src="../artifacts/pick_current_400_20261106T152912/videos/external_31/external_31_six.mp4"></video>

[打开视频](../artifacts/pick_current_400_20261106T152912/videos/external_31/external_31_six.mp4)

### 外部17：当前机械臂路径求解未得到可用方案

**物体：玩具火车**（资产编号：`gso_Thomas_Friends_Wooden_Railway_Porter_5JzRhMm3a9o`）。

保留环境几何、移除机械臂可达性约束后可解；实际没有执行前伸。

原控制帧 315–453，片长 2.80秒。

阶段定位：1.50s AXIAL_INSERT。

<video controls preload="metadata" width="100%" poster="../artifacts/pick_current_400_20261106T152912/videos/external_17/poster.jpg" src="../artifacts/pick_current_400_20261106T152912/videos/external_17/external_17_six.mp4"></video>

[打开视频](../artifacts/pick_current_400_20261106T152912/videos/external_17/external_17_six.mp4)

### 外部72：完整前伸路径发布检查未通过

**物体：粉色狗狗磨牙玩具**（资产编号：`gso_Kong_Puppy_Teething_Rubber_Small_Pink`）。

前伸第0点求解残差异常，候选未发布，实际前伸未开始。

原控制帧 245–557，片长 6.32秒。

阶段定位：1.50s AXIAL_INSERT。

<video controls preload="metadata" width="100%" poster="../artifacts/pick_current_400_20261106T152912/videos/external_72/poster.jpg" src="../artifacts/pick_current_400_20261106T152912/videos/external_72/external_72_six.mp4"></video>

[打开视频](../artifacts/pick_current_400_20261106T152912/videos/external_72/external_72_six.mp4)

### 外部146：已执行前伸，但实际位置没有通过到位条件

**物体：品红色打印机墨盒包装盒**（资产编号：`gso_Brother_Ink_Cartridge_Magenta_LC75M`）。

低处反馈已启用；结束时位置误差7.59mm，要求4mm。

原控制帧 333–1585，片长 25.12秒。

阶段定位：1.50s AXIAL_INSERT。

<video controls preload="metadata" width="100%" poster="../artifacts/pick_current_400_20261106T152912/videos/external_146/poster.jpg" src="../artifacts/pick_current_400_20261106T152912/videos/external_146/external_146_six.mp4"></video>

[打开视频](../artifacts/pick_current_400_20261106T152912/videos/external_146/external_146_six.mp4)

### 外部22：靠近后未得到预抓取路径

**物体：小鸟摇铃**（资产编号：`gso_BIRD_RATTLE`）。

展示机器狗靠近完成后的停止位置；预抓取规划没有找到通过检查的路径，未执行该阶段动作。

原控制帧 0–449，片长 9.04秒。

阶段定位：0.00s APPROACH_OBJECT。

<video controls preload="metadata" width="100%" poster="../artifacts/pick_current_400_20261106T152912/videos/external_22/poster.jpg" src="../artifacts/pick_current_400_20261106T152912/videos/external_22/external_22_six.mp4"></video>

[打开视频](../artifacts/pick_current_400_20261106T152912/videos/external_22/external_22_six.mp4)

### 筐内121：首次掉落后，第二次抬起路径未发布

**物体：泡沫砖**（资产编号：`061_foam_brick`）。

包含首次闭合、掉落、恢复及第二次闭合，终止在第二次抬起规划。

原控制帧 536–1410，片长 17.52秒。

阶段定位：1.00s GRASP_OBJECT；3.64s LIFT_OBJECT；5.06s RECOVER_DROPPED_OBJECT；6.82s MOVE_TO_GRASP；8.04s AXIAL_INSERT；14.10s GRASP_OBJECT。

<video controls preload="metadata" width="100%" poster="../artifacts/pick_current_400_20261106T152912/videos/basket_121/poster.jpg" src="../artifacts/pick_current_400_20261106T152912/videos/basket_121/basket_121_six.mp4"></video>

[打开视频](../artifacts/pick_current_400_20261106T152912/videos/basket_121/basket_121_six.mp4)

### 筐内10：一次重试后抓取成功

**物体：虾**（资产编号：`lightwheel_Shrimp008`）。

首次抬起约64.74mm后掉落；第二次净抬升约110.82mm并完成保持。末次前伸选择0°额外倾角。

原控制帧 0–1780，片长 35.68秒。

阶段定位：0.00s MOVE_TO_GRASP；4.54s AXIAL_INSERT；10.58s GRASP_OBJECT；12.02s LIFT_OBJECT；17.60s RECOVER_DROPPED_OBJECT；19.04s MOVE_TO_GRASP；19.92s AXIAL_INSERT；23.46s GRASP_OBJECT；24.46s LIFT_OBJECT；34.34s VERIFY_RETENTION。

<video controls preload="metadata" width="100%" poster="../artifacts/pick_current_400_20261106T152912/videos/basket_10/poster.jpg" src="../artifacts/pick_current_400_20261106T152912/videos/basket_10/basket_10_six.mp4"></video>

[打开视频](../artifacts/pick_current_400_20261106T152912/videos/basket_10/basket_10_six.mp4)

## 耗时与数据

|任务|两卡200 seed总墙钟耗时|各rank到首次正式控制步的等待|
|---|---:|---:|
|外部|1695秒（28分15秒）|440–441秒|
|筐内|967秒（16分7秒）|376–426秒|

两类同时启动，上述为各任务端到端耗时，包含场景准备、初始化、执行及落盘；不包含视频补图和离线分析。等待项包含场景加载与初始化，不是轨迹求解单项耗时。外部执行后半段与已结束的筐内视频补图重叠，墙钟耗时不作为独占性能测量。

[外部逐seed结果](../artifacts/pick_current_400_20261106T152912/external_results.json) · [筐内逐seed结果](../artifacts/pick_current_400_20261106T152912/basket_results.json) · [离线约束与碰撞体复核](../artifacts/pick_current_400_20261106T152912/offline_analysis.json) · [抬起开度与受力记录](../artifacts/pick_current_400_20261106T152912/gripper_hold_analysis.json) · [运行源码核对](../artifacts/pick_current_400_20261106T152912/source_audit.json) · [视频校验](../artifacts/pick_current_400_20261106T152912/video_validation.json)

本轮数据：

- `datasets/pick/canonical/auto_open_pick_external_v1_seeds0-199_canonical_no_camera_20261106T152922`
- `datasets/pick/canonical/auto_open_pick_basket_v1_seeds0-199_canonical_no_camera_20261106T152922`
