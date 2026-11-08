# 当前取放流程：两组各200 seed评估

2026-11-08，当前工作区 `pick_place` 完整物理评估：**外部取→筐内放114/200（57.0%），筐内取→外部放72/200（36.0%）**，合计186/400（46.5%）。

两组均为seed 0–199，全部400个请求都有最终结果，场景采样与初始化失败计入分母。成功须完成取物、真实抬起和保持、持物搬运、目的地落稳、空爪闭合及回middle，并通过严格数据验收；控制器成功数与严格验收数一致。实验期间控制、规划及数据验收代码保持冻结。

## 完成情况

|结果或最终终止阶段|外部取→筐内放|筐内取→外部放|
|---|---:|---:|
|严格成功|114|72|
|场景采样与初始化|8|3|
|靠近/重新靠近|7|0|
|切back准备取物|0|1|
|预抓取|2|1|
|对准与前伸|25|57|
|闭合|11|3|
|抬起|21|33|
|抬起后保持|0|1|
|掉落恢复|3|14|
|持物到preset|8|12|
|放置姿态准备|1|2|
|松爪落稳|0|0|
|侧放后开爪后缩|0|1|
|闭爪、复位前后退、回middle|0|0|

每个请求只按最终终止阶段计一次；恢复前的掉落不能再加到该表中。尤其“恢复失败”不是独立起因，下面另外追溯它来自哪一步。

|至少到达的阶段（每个请求计一次）|外部|筐内|
|---|---:|---:|
|通过抬起保持、进入持物搬运|135|108|
|到达放置姿态准备|116|76|
|到达松爪落放|114|73|
|完成闭爪及回middle|114|72|

**进入松爪落放后的完成比例为外部114/114、筐内72/73。** 当前主要损失集中在前伸和持续持物，而非物体放下后反复验收不过。筐内另1例（seed17，犀牛公仔）在落稳后未找到安全后缩姿态，未闭爪复位，仍计失败。

## 主体失败原因

### 前伸：外部25例、筐内57例

|最终原因|外部|筐内|
|---|---:|---:|
|没有同时满足双侧支撑和环境间隙的深度|14|36|
|伸入量同时不足30mm和该方向物体尺度25%|2|21|
|反馈执行未连续到位，超时|8|0|
|预计算轨迹可达性拒绝|1|0|

筐内57例中，44例没有发生过掉落重试，13例是在已有一次掉落后重新抓取时被前伸搜索拒绝。它们不是57次“已经伸进去却没有到位”。

**筐内16，马里奥公仔**：夹爪前方可用伸入量13.26mm，物体轴向尺度54.16mm，最低有效量是13.54mm；更深处的环境间隙下降并出现相交。当前65个倾角候选、每候选50个深度的搜索未找到同时满足条件的方案。视频展示夹爪、物体和背筐的关系。记录没有为全部被排除候选保留阻挡物身份，因此不能把57例统称为筐板阻挡，更不能宣称穷尽了全部物理解。

**外部9，精华液瓶**：进入前伸后有实际执行，最终EE位置误差5.78mm（要求4mm），低目标高度误差1.91mm（要求1.5mm），没有形成连续到位窗口。这属于反馈跟踪/验收条件未同时满足，与几何搜索没有放行分开统计。

### 抬起与持物：接触成立仍不保证物体跟随

外部21个抬起失败中，19个失物、2个轨迹可达性拒绝；筐内33个中，31个失物、2个轨迹可达性拒绝。另有筐内1例保持阶段失物。

系统失物条件是目标相对夹爪的位移误差达到15mm并持续10帧，**不要求物体已经落到地面**。以最后一次抬起为准，筐内31个失物样本中，19个最大净抬升不足10mm，另7个在10–30mm之间；主体是夹爪开始上移，物体只略微跟随便滑脱。外部19个失物样本中，9个不足10mm、4个在10–30mm之间，也有已抬高后滑脱的样本。

取放模式允许双侧接触后的有限慢速预紧（0.03rad/s、执行器领先量0.012rad）；任一侧观测力达到8N时停止新增预紧。**8N不是实际力上限，也不是闭合验收要求。** 筐内14（柠檬）两侧接触力模长峰值约29.25N和28.58N，第二次最大净抬升仍仅9.74mm，随后相对位移触发失物。因此不能把主体问题简单归为“力不够，再夹紧就能解决”。现有记录能确认接触与持物丢失，但不足以逐例分离接触位置、物体旋转、摩擦和数值接触响应各自的贡献。

闭合超时另有外部11例、筐内3例，属于近期目标接触或有效对向接触未形成稳定窗口，不应混入“已经稳定抓住后掉落”。

### 搬运与恢复：需要区分起因和最终失败阶段

最终停在搬运的外部8例中，5例失物、3例路线拒绝；筐内12例中，10例失物、2例路线拒绝。放置姿态准备阶段还各有1例失物。失物后若尚有预算，抬起、保持、搬运和放置准备共用最多一次恢复重试。

**筐内14个最终恢复失败**中，12个源于搬运失物、1个源于放置准备失物、1个源于抬起失物。其中12个在触发恢复时目标已不在筐内安全范围，另外2个未找到安全退离路线。外部3个最终恢复失败均未找到安全退离路线。此外，已开始恢复的样本也可能在后续靠近、前伸、闭合或抬起失败，不能只用“最终搬运失物10例”代表搬运造成的全部损失。

**筐内6，曲奇面团球**：33.82s通过抬起，35.10s开始搬运；39.26s触发失物并进入恢复检查。搬运段两侧力模长峰值约25.28N、21.90N，随后目标从世界高度约0.785m降至0.490m；目标相对机身横向坐标约0.304m，筐的对应上界约0.125m，已离开筐内。现有恢复是筐内取物恢复，不能直接覆盖筐外落地重抓。这里属于**搬运中失物，加上恢复适用范围不足**，没有证明目标在筐外物理上无法再抓。

**外部77，奶油奶酪条**：44.48s搬运失物后退开并重新评估落点，46.50s因掉落后的姿态/位置不支持当前允许的抓取方式而结束。最终阶段记“靠近”，实际起因仍是持物搬运中掉落。

### 路线搜索：没有找到解不等于物理无解

搬运先比较现有preset路线，必要时继续搜索抬高、收拢、先转向再折叠，以及最多0.30rad的携物preset邻域调整；全程检查机械臂、夹爪和被抓物体包络。额外路线在本轮有实际完成取放的样本；例如筐内63、89、102、107、156以附近安全preset完成严格验收，最终空爪仍回原middle。

剩余搬运路线拒绝是外部15、56、125及筐内132、196。**筐内196（高尔夫球）**离线分项查询显示，名义目标姿态与房间几何冲突，背筐和干扰物单独查询通过；已搜索的附近preset也没有通过。需要更广的末端姿态/机身位置协同搜索，不能靠换一条到同一碰撞终点的路线解决，也没有证明所有姿态均不可行。

**筐内132（乐高积木）**则不同：实际起始关节约越过原始物理限位2.28×10⁻⁵rad，当前起点检查直接拒绝，后续路线未展开。这是起点数值容差与向内恢复能力的边界，不能解释为机械臂从该处物理无解。下面视频展示拒绝前的实际抬起，拒绝后没有运动可播放。[分项查询证据](../datasets/pick/analysis/pick_place_improve_20261108/current_residual_probe.json)。

## 验证边界与运行成本

当前对同seed配对的完整结果，外部新增成功29例、另9例原成功样本本轮未成功，净增加20例；筐内新增49例、另10例未成功，净增加39例。外部9例主要落在抬起、恢复和重新靠近；筐内10例均与失物或重试链有关。**整批收益明确，但个例稳定性仍有限；这不是追加预紧单独有效的对照实验。** 目标接触后的力学响应和转腕持物仍需要进一步的单因素验证。逐seed配对见[结果清单](../datasets/pick/analysis/pick_place_improve_20261108/paired_summary_v4.json)。

本轮四张RTX A6000，每卡100环境，外部两卡、筐内两卡并行。无相机采集与严格验收墙钟：外部3159s（52分39秒），筐内2360s（39分20秒）；外部单个长重试样本决定最后一批的收尾时间。运行过程显存约28–30GB，无OOM；两组控制日志与视频补图日志均无碰撞网格缺失错误。普通seed失败继续执行其余环境，碰撞网格缺失则整批作废。

GPU求解按环境与候选张量批量计算；深层替代搜索仅在常规路线不通过时调用。最深搜索的50行重复困难入口测量约14.4–33.7s，不代表每个阶段或每帧都花费该时间，也不能宣称所有100环境的规划都小于1秒。性能原始测量见[批量规划测量](../datasets/pick/analysis/pick_place_improve_20261108/final_fallback_benchmark.json)。

相关自动检查697项通过、18项跳过，覆盖GPU批量候选、携物包络、单次恢复预算、支撑身份、复位停车阈值、仅抓取兼容及坏碰撞网格整批作废；Ruff与diff空白检查通过。代码指纹84项在实验结束后复核一致。[代码指纹](../datasets/pick/analysis/pick_place_improve_20261108/full_v4_source_hashes.json)、[完整逐seed结果](../datasets/pick/analysis/pick_place_improve_20261108/full_v4_results.json)、[原始批次来源](../datasets/pick/analysis/pick_place_improve_20261108/full_v4_sources.json)。

## 本轮视频

以下10段均由本轮canonical实际状态恢复，**不重新执行控制或物理**。六视角拼接、10fps，按真实时间播放。源时间从控制记录开始计算，不包含场景采样与物理初始化；视频顶部显示源帧、时间和阶段。规划拒绝片段只展示拒绝前已实际发生的过程，不虚构被拒绝的轨迹。8段为失败案例，2段为成功落放复位案例。[视频完整解码、时长及源哈希验证](../datasets/pick/analysis/pick_place_improve_20261108/video_validation_v4.json)。

### 筐内14：柠檬，两次抬起均失物

**物体：柠檬（`extwin_lemon_003`）；seed 14；源记录25.00–43.38s，片段约18.38s。** 27.48s首次开始抬起，31.18s失物；退开重试后40.50s再次抬起，43.38s再次失物。片段包含两次尝试，第二次最高仅带起9.74mm。

<video controls preload="metadata" width="100%" poster="../datasets/pick/analysis/pick_place_improve_20261108/replay_basket/basket_14_lift_loss_poster.jpg" src="../datasets/pick/analysis/pick_place_improve_20261108/replay_basket/basket_14_lift_loss.mp4"></video>

[打开视频](../datasets/pick/analysis/pick_place_improve_20261108/replay_basket/basket_14_lift_loss.mp4)

### 筐内6：曲奇面团球，搬运掉出筐内恢复范围

**物体：曲奇面团球（`lightwheel_CookieDoughBall003`）；seed 6；源记录31.00–39.26s，片段约8.26s。** 33.82s进入保持，35.10s开始搬运，39.26s失物。视频结束于恢复范围检查失败，不能将其解读为已进行了一次筐外重抓。

<video controls preload="metadata" width="100%" poster="../datasets/pick/analysis/pick_place_improve_20261108/replay_basket/basket_6_carry_loss_poster.jpg" src="../datasets/pick/analysis/pick_place_improve_20261108/replay_basket/basket_6_carry_loss.mp4"></video>

[打开视频](../datasets/pick/analysis/pick_place_improve_20261108/replay_basket/basket_6_carry_loss.mp4)

### 筐内132：乐高积木，抬起后起点限位检查拒绝

**物体：乐高积木（`073-c_lego_duplo`）；seed 132；源记录26.00–38.06s，片段约12.06s。** 36.78s完成抬起，38.06s进入搬运规划后结束。当前实际起点略越原始物理限位，未执行搬运。

<video controls preload="metadata" width="100%" poster="../datasets/pick/analysis/pick_place_improve_20261108/replay_basket/basket_132_route_rejected_poster.jpg" src="../datasets/pick/analysis/pick_place_improve_20261108/replay_basket/basket_132_route_rejected.mp4"></video>

[打开视频](../datasets/pick/analysis/pick_place_improve_20261108/replay_basket/basket_132_route_rejected.mp4)

### 筐内16：马里奥公仔，可用伸入量不足

**物体：马里奥公仔（`gso_Nintendo_Mario_Action_Figure`）；seed 16；源记录13.00–21.66s，片段约8.66s。** 覆盖预抓取到前伸搜索结束；未执行轴向前伸便因可用伸入量不足结束，重点看目标附近的空间关系。

<video controls preload="metadata" width="100%" poster="../datasets/pick/analysis/pick_place_improve_20261108/replay_basket/basket_16_insertion_poster.jpg" src="../datasets/pick/analysis/pick_place_improve_20261108/replay_basket/basket_16_insertion.mp4"></video>

[打开视频](../datasets/pick/analysis/pick_place_improve_20261108/replay_basket/basket_16_insertion.mp4)

### 筐内52：草莓，落地、闭爪并回middle

**物体：草莓（`012_strawberry`）；seed 52；源记录45.00–66.04s，片段约21.04s。** 57.92s松爪，59.46s确认落稳后闭爪；继续完成机身清障和返回middle，66.04s成功。片段从放置姿态准备开始。

<video controls preload="metadata" width="100%" poster="../datasets/pick/analysis/pick_place_improve_20261108/replay_basket/basket_52_place_complete_poster.jpg" src="../datasets/pick/analysis/pick_place_improve_20261108/replay_basket/basket_52_place_complete.mp4"></video>

[打开视频](../datasets/pick/analysis/pick_place_improve_20261108/replay_basket/basket_52_place_complete.mp4)

### 外部53：鸡腿，第二次抬起后搬运失物

**物体：鸡腿（`lightwheel_ChickenDrumstick012`）；seed 53；源记录71.00–78.44s，片段约7.44s。** 此段只展示第二次尝试：71.86s完成抬起，73.14s开始搬运，78.44s再次失物。之前已经用过一次恢复预算，片段不包含第一次掉落。

<video controls preload="metadata" width="100%" poster="../datasets/pick/analysis/pick_place_improve_20261108/replay_external/external_53_carry_loss_poster.jpg" src="../datasets/pick/analysis/pick_place_improve_20261108/replay_external/external_53_carry_loss.mp4"></video>

[打开视频](../datasets/pick/analysis/pick_place_improve_20261108/replay_external/external_53_carry_loss.mp4)

### 外部77：奶油奶酪条，搬运掉落后没有允许的重抓姿态

**物体：奶油奶酪条（`lightwheel_CreamCheeseStick001`）；seed 77；源记录32.00–46.50s，片段约14.50s。** 34.58s开始搬运，44.48s失物后进入恢复，46.50s重新靠近规划因掉落姿态/位置没有允许的抓取方式而结束。

<video controls preload="metadata" width="100%" poster="../datasets/pick/analysis/pick_place_improve_20261108/replay_external/external_77_retry_rejected_poster.jpg" src="../datasets/pick/analysis/pick_place_improve_20261108/replay_external/external_77_retry_rejected.mp4"></video>

[打开视频](../datasets/pick/analysis/pick_place_improve_20261108/replay_external/external_77_retry_rejected.mp4)

### 外部15：糖盒，搬运路线搜索未通过

**物体：糖盒（`004_sugar_box`）；seed 15；源记录28.00–39.72s，片段约11.72s。** 38.44s完成抬起，39.72s进入搬运规划后结束。展示拒绝前的闭合、抬起和保持；本片段不包含未执行的候选轨迹。

<video controls preload="metadata" width="100%" poster="../datasets/pick/analysis/pick_place_improve_20261108/replay_external/external_15_route_rejected_poster.jpg" src="../datasets/pick/analysis/pick_place_improve_20261108/replay_external/external_15_route_rejected.mp4"></video>

[打开视频](../datasets/pick/analysis/pick_place_improve_20261108/replay_external/external_15_route_rejected.mp4)

### 外部153：记号笔，放入筐并完成后退复位

**物体：记号笔（`040_large_marker`）；seed 153；源记录64.00–85.90s，片段约21.90s。** 65.88s开始空爪闭合，67.34s进入复位前清障；76.18s转入返回middle，85.90s完成。片段覆盖松爪落稳、闭爪、按需后退和复位。

<video controls preload="metadata" width="100%" poster="../datasets/pick/analysis/pick_place_improve_20261108/replay_external/external_153_place_complete_poster.jpg" src="../datasets/pick/analysis/pick_place_improve_20261108/replay_external/external_153_place_complete.mp4"></video>

[打开视频](../datasets/pick/analysis/pick_place_improve_20261108/replay_external/external_153_place_complete.mp4)

### 外部9：精华液瓶，前伸反馈到位超时

**物体：精华液瓶（`gso_Perricone_MD_Vitamin_C_Ester_Serum`）；seed 9；源记录9.00–29.84s，片段约20.84s。** 10.28s进入前伸，29.84s超时；最终EE误差5.78mm，高度误差1.91mm。与前伸搜索拒绝的筐内16分开观察。

<video controls preload="metadata" width="100%" poster="../datasets/pick/analysis/pick_place_improve_20261108/replay_external/external_9_insertion_timeout_poster.jpg" src="../datasets/pick/analysis/pick_place_improve_20261108/replay_external/external_9_insertion_timeout.mp4"></video>

[打开视频](../datasets/pick/analysis/pick_place_improve_20261108/replay_external/external_9_insertion_timeout.mp4)
