# 推拉门 Debug 结果

## 本轮结论

本次拉门seed1700–1703使用正式debug入口，四卡六视角，trunk滤波开启，**流程4/4完成，严格4/4通过，无拒收项**。下方四个拉门视频已替换为肩部锚点轨迹、第二段展开middle的本轮版本；四个推门视频沿用此前已通过的记录，推门本次未重跑。报告仍恰好八个视频，不混称同一次启动的八条实验。

**本次拉门1000seed canonical已完成：严格752/1000（75.2%），2931秒（48分51秒），未达到80%硬门槛。** FSM流程完成945条，与上一版相同；比上一版799条净损失47条。按用户要求不amend/push、不重启远程或删除旧采集，结果出来后仅分析、没有再改控制。推门仍沿用此前871/1000、2166秒，本轮未重跑。[总文档](auto_open_gpu_batch_status_zh.md)与[台账](door_baseline_validation_progress_zh.md)已记录完整失败分布。

| 模式 | 批次 | 流程完成 | 严格通过 | 采集耗时，不含后续视频拼接 |
| --- | --- | ---: | ---: | ---: |
| 推门 | 20261103T022754 | 4/4 | 4/4 | 1408秒，23分28秒 |
| 拉门 | 20261103T073254 | 4/4 | 4/4 | 1204秒，20分04秒 |

本次拉门四条均无异常接触或穿透拒收。推门1703的视频对应此前基线，最终门角87.724°且已完整穿门；推门不受本次拉门专属分支修改影响，但未用旧视频冒充新的推门实验。

本次拉门debug独占四卡物理仿真；采集完成、严格4/4确认后才启动无相机canonical，CPU视频拼接与canonical并行。推门旧debug曾与其他debug并发，二者耗时不能直接作为速度消融。

## 本次修改边界

起点版本拉门穿门时，底盘尚在侧移/转向就把机械臂展开为middle，导致腕部/前臂扫到门框。投影10cm条件按用户定义约束的是假想居中、垂直门框的狗身，不能以修改这个条件或豁免撞框来掩盖问题。

按用户要求删除二次折臂的目标、等待条件及旧变量。进入THROUGH后，以实际站位和靠墙前肩建立连续预计算轨迹：第一段保持同一前肩到墙的法向距离，沿墙对中并同步转向，由肩部位置和yaw反算trunk；第二段沿门框中心线前进。第一段保持统一收臂完成时的实际关节姿态，第二段首个参考点才开始通过原JOINT接口限速转向middle。没有额外折臂、段间验收或等待，没有更改10cm投影放行、接触或终末验收。

先在临时区完成479项离线回归，再迁回；清理变量后58项CPU/CUDA针对性回归通过。逐帧核对本次四条记录：进入THROUGH之前，机身位置/姿态、关节状态、底盘命令、关节目标、EE逆映射输入与此前记录的最大差均为0；第一段关节目标与入口实际关节角完全相同且保持不变。证据`artifacts/door_baseline_validation/shoulder_debug_verification.json`。

| Seed | THROUGH入口帧 | 开始发布middle帧 | 第一段持续时间 | 异常接触 |
| --- | ---: | ---: | ---: | ---: |
| 1700 | 2915 | 2967 | 1.04秒 | 0 |
| 1701 | 2775 | 2800 | 0.50秒 | 0 |
| 1702 | 2854 | 2956 | 2.04秒 | 0 |
| 1703 | 2829 | 2906 | 1.54秒 | 0 |

门板逐矩形区50%显示的独立渲染修复已通过35项USD/随机流测试后迁回；本次debug启动时场景已构建，因此画面仍是旧外观，不把它冒充新填板的渲染实验。后续canonical包含该视觉初始化修复，但无相机且物理随机流/碰撞体不变。

## 进入穿门的实测

固定89°已由门框平面投影间隔≥10cm替代。投影包含门板厚度；机器狗按假想对准门框中心、垂直门框的姿态，使用初始化狗身碰撞包络（含机身、背筐、腿部，不含机械臂）。在线判定、规划预估及数据验收使用共用GPU几何。

下表读取原始逐帧Parquet。间隔取首个THROUGH行的上一行post-state，门角取首个THROUGH行的pre-state，二者是同一个判定时刻，不拿最终门角代替入口条件。

| Seed | 推门入口门角 | 推门投影间隔 | 拉门入口门角 | 拉门投影间隔 |
| --- | ---: | ---: | ---: | ---: |
| 1700 | 78.550° | 10.344cm | 150.000° | 29.991cm |
| 1701 | 81.834° | 10.624cm | 145.351° | 21.568cm |
| 1702 | 79.686° | 10.266cm | 116.192° | 24.912cm |
| 1703 | 79.642° | 10.315cm | 139.538° | 26.167cm |

拉门进入THROUGH前仍需完成收臂，门会在收臂期间继续转动，所以穿门入口角度不等于触发收臂的角度，也不是仍按89°等待。门角和投影间隔均通过原始记录核实，未修改旧数据或放宽其他验收。

本次479项完整开门离线回归通过，迁回并清理变量后58项针对性回归通过；独立渲染35项测试通过。补充的实心门回放default用途补写及40项测试仅在临时区，未混入当前版本。不以单测或四seed通过代替大批次结果。

## 大批次失败原因

| 首要拒收原因 | 数量 |
| --- | ---: |
| 异常环境接触 | 176 |
| 推板超速 | 30 |
| 机械臂目标短时往返 | 15 |
| 握把超时 | 9 |
| 靠近超时 | 7 |
| 其余（穿透、指令不连续/往返、规划等） | 11 |
| 合计 | 248 |

主要新增损失集中在THROUGH：首次异常23→69，其中68条都是腕部link06碰资产root_left门框，全部发生在第一段，距离middle首次发布还有2.76–3.54秒。关节目标保持不变，实际与执行目标误差中位约0.49度；不是提前展开middle或收臂未到位。另1条是第二段后腿碰门板。

68条缓存参考都满足前肩墙距不变，首段长度与实际发布时序精确一致；但接触时实际前肩比参考靠墙中位2.87cm，转角超前当帧参考中位5.89度。最低非零角速度0.2rad/s限制减速纠偏：碰框时67条仍处在同向最低档。保持关节角不变并不能阻止腕部随底盘转身扫向门框，当前实际跟踪与腕部扫掠余量没有可靠覆盖这一分支；没有据此直接断言完整名义腕部路径理论无解。

典型1705在2333帧碰到门框前内角，而middle在2480帧才发布；参考前肩距墙26.63cm，实际23.39cm。详细时序、接触点与参考重投影见`artifacts/door_baseline_validation/shoulder_failure_analysis.json`和`shoulder_tracking_analysis.json`。1000条物理随机参数与初始状态和上一批完全相同，没有证据归因于门板显示随机化。

四个debug都经过后续推板再穿门；68条失败则全部是首次拨门后直接穿门，入口仍需较大转角。该覆盖差异解释了为什么下方四个拉门视频全部通过，而大批次仍不达标。本次没有擅自追加控制修复或新实验。

## 六视角视频

本报告只保留八个视频：此前推门四条和本次新拉门四条。分辨率1440×720、50fps；推门帧数2194/2056/2319/2205，拉门3420/3254/3426/3350。视频编码未阻塞canonical实验。

### 推门1700

全流程完成，严格通过。

<video controls preload="metadata" width="960" src="../datasets/auto_open/debug/auto_open_debug_push_v1_seeds1700-1703_episodes4_six_camera_20261103T022754/six_camera_mosaics/seed1700_six_camera_mosaic.mp4"></video>

### 推门1701

全流程完成，严格通过。

<video controls preload="metadata" width="960" src="../datasets/auto_open/debug/auto_open_debug_push_v1_seeds1700-1703_episodes4_six_camera_20261103T022754/six_camera_mosaics/seed1701_six_camera_mosaic.mp4"></video>

### 推门1702

全流程完成，严格通过。

<video controls preload="metadata" width="960" src="../datasets/auto_open/debug/auto_open_debug_push_v1_seeds1700-1703_episodes4_six_camera_20261103T022754/six_camera_mosaics/seed1702_six_camera_mosaic.mp4"></video>

### 推门1703

全流程完成，严格通过；最终门角87.724°，无需达到旧89°。

<video controls preload="metadata" width="960" src="../datasets/auto_open/debug/auto_open_debug_push_v1_seeds1700-1703_episodes4_six_camera_20261103T022754/six_camera_mosaics/seed1703_six_camera_mosaic.mp4"></video>

### 拉门1700

全流程完成，严格通过。

<video controls preload="metadata" width="960" src="../datasets/auto_open/debug/auto_open_debug_pull_v1_seeds1700-1703_episodes4_six_camera_20261103T073254/six_camera_mosaics/seed1700_six_camera_mosaic.mp4"></video>

### 拉门1701

全流程完成，严格通过。

<video controls preload="metadata" width="960" src="../datasets/auto_open/debug/auto_open_debug_pull_v1_seeds1700-1703_episodes4_six_camera_20261103T073254/six_camera_mosaics/seed1701_six_camera_mosaic.mp4"></video>

### 拉门1702

全流程完成，严格通过。

<video controls preload="metadata" width="960" src="../datasets/auto_open/debug/auto_open_debug_pull_v1_seeds1700-1703_episodes4_six_camera_20261103T073254/six_camera_mosaics/seed1702_six_camera_mosaic.mp4"></video>

### 拉门1703

全流程完成，严格通过。

<video controls preload="metadata" width="960" src="../datasets/auto_open/debug/auto_open_debug_pull_v1_seeds1700-1703_episodes4_six_camera_20261103T073254/six_camera_mosaics/seed1703_six_camera_mosaic.mp4"></video>
