# 抓取与开门：灯光闪烁排查、修复和耗时评估

已确认 1702 的闪烁存在于视频压缩之前的原始画面，主要来自直射光每像素仅采样 1 次带来的渲染亮度噪声。最终修改为：**共享 AutoOpen 入口默认直射光采样数 16，仍只渲染 2 遍再取图。** 外部抓取、筐内抓取、开门的 debug 和正式补图均使用这一入口；显式命令行采样设置仍可覆盖默认值。

没有修改灯光强度、自动曝光、相机位置、抓取或开门控制逻辑。没有采用增加到 8 遍渲染的重方案。

## 先查原因，再确定方案

取背筐俯视原始 640×480 图中的固定地面区域 `(30,100)–(140,360)`，比较相邻帧的像素亮度。亮度按 0–255 标度计算；以下“平均跳变”指相邻帧区域平均亮度之差的绝对值再取平均，排除前 10 帧。

| 原流程单变量对照 | 平均亮度跳变 | 最大跳变 |
|---|---:|---:|
| 原设置：1 次采样，2 遍渲染 | 0.548 | 1.543 |
| 只提高采样：16 次，2 遍渲染 | 0.175 | 0.577 |
| 继续提高采样：64 次，2 遍渲染 | 0.152 | 0.509 |
| 候选：16 次采样，8 遍渲染 | 0.081 | 0.342 |
| 最终代码：默认 16 次，2 遍渲染 | 0.162 | 0.537 |

这些是在原来的物理执行流程中记录的编码前像素。最终设置相对原设置平均跳变减少约 **70.5%**；64 次相对 16 次收益有限。切换 TAA、关闭随机灯光选择也没有消除原流程中的变化，未采用这些候选。

还检查了场景中的 24 盏灯：没有时间动画；自动曝光本来就是关闭的。压缩前仍闪烁，因而编码不是主要原因。最初根据 250 帧周期推断关键帧问题不充分，后来已用原始像素和单变量实验纠正这一判断。

## 是否只影响抓取 debug

不是。按任务和取图方式分开检查了以下六种情况：

| 情况 | 样本和观察 |
|---|---|
| 外部抓取 debug | seed 1700，原视频固定物体俯视的地面区域，前 100 帧平均相邻亮度跳变约 0.618；也存在明显波动。另用同一运动记录比较两种采样设置；最终设置还执行了 100 帧真实流程取原始像素，平均相邻亮度跳变为 0.258。原视频指标来自压缩图像，不用它与新原始图像的差值宣称精确减幅。 |
| 筐内抓取 debug | seed 1702，100 帧原流程编码前像素，单变量复现并验证修复。 |
| 外部抓取补图 | seed 1700，双视角状态回放；固定同一物理位姿重复取图，腕部视角仍有渲染噪声，不能认定只有 debug 才有。 |
| 筐内抓取补图 | seed 1702，双视角状态回放；同位姿亮度波动约 0.03–0.05，远小于原筐内 debug 的波动。 |
| 开门 debug | seed 1700，实际执行及六视角取图；固定门面、全局视角未复现同等级闪烁，机载相机的移动会同时改变画面内容。 |
| 开门补图 | 从新录制的 100 帧物理片段恢复状态，运行正式双视角补图的取图路径；场景和 USD 一致性检查保留。同位姿重复取图的亮度波动约 0.026–0.045。 |

补图和移动相机的判断使用“同一位姿再次取图”的对照，避免把真实物体运动、视角变化造成的像素变化都当成灯光闪烁。这些是短片段光照与性能验证，不是重新验收全部任务成功率或全量数据。开门补图的短片段仅用于诊断，没有作为成功训练样本发布。

## 耗时评估

下表来自 RTX A6000、单 GPU、单环境的实测：同一条记录、同一组相机，逐组比较原设置和最终设置，排除各组预热帧。测量包括设置相机、渲染、取回图像，不包含启动、物理控制和视频编码。**这里的百分比是取图耗时变化，不是整次任务的耗时变化。**

| 链路 | 原设置 ms/帧 | 最终设置 ms/帧 | 变化 |
|---|---:|---:|---:|
| 外部抓取 debug（六视角） | 166.18 | 165.49 | -0.4% |
| 外部抓取补图（双视角） | 83.58 | 87.13 | +4.2% |
| 筐内抓取 debug（六视角） | 161.33 | 162.66 | +0.8% |
| 筐内抓取补图（双视角） | 83.83 | 87.65 | +4.5% |
| 开门 debug（六视角） | 133.02 | 142.63 | +7.2% |
| 开门补图（双视角） | 72.92 | 77.15 | +5.8% |

外部 debug 的小幅负值处于测量波动范围，不能解释为提高采样会加速。此表也不等于正式多环境批量补图的整批吞吐承诺。

候选“16 次采样、8 遍渲染”的筐内六视角取图约为 **458 ms/帧**，原设置约 **161 ms/帧**，约 2.84 倍；因此最终没有增加渲染遍数。最终方案只改变共享采样默认值，测得取图耗时增幅约 0–7%。无相机的 canonical 阶段没有增加逐帧取图工作。

## 1702 完整视频与像素对比

重绘原成功重试记录中的 `basket_top`，保留其他五个视角。没有重新推进物理仿真，没有改运动轨迹或帧数；恢复状态的最大误差为 `2.38e-7`，源控制记录 SHA-256 在重绘前后相同。

新旧视频均完整解码 2054 帧、1440×720、50 fps。按同一地面区域比较全片，平均相邻亮度跳变从 **0.325 降至 0.022**。视频重绘与原流程采样参数单变量实验是两项不同验证：前者同时使用状态回放，不能把全片降幅全部归因于提高采样数。

![原视频与重绘后背筐俯视的同一区域亮度](../artifacts/basket_camera_flicker/lighting_pixel_comparison.png)

图中每条曲线减去了各自该片段的平均亮度，展示前 200 帧的波动；没有对视频做亮度平滑处理。

[打开修复后的 1702 完整六视角视频](../artifacts/basket_camera_flicker/repaired/seed1702_six_camera_mosaic_lighting_fixed.mp4)

<video controls preload="metadata" width="960" src="../artifacts/basket_camera_flicker/repaired/seed1702_six_camera_mosaic_lighting_fixed.mp4"></video>

## 原始证据

- [原流程原始像素](../artifacts/basket_camera_flicker/live_observation/pixels.json)
- [最终代码原始像素](../artifacts/basket_camera_flicker/live_final/pixels.json)
- [外部抓取最终代码原始像素](../artifacts/basket_camera_flicker/live_external_final/pixels.json)
- [视频全帧像素对比](../artifacts/basket_camera_flicker/video_pixel_comparison.json)
- [重绘状态与源记录验证](../artifacts/basket_camera_flicker/repaired/verification.json)
- [场景灯光与时间动画检查](../artifacts/basket_camera_flicker/scene_lights.json)
- [性能汇总 JSON](../artifacts/basket_camera_flicker/performance_summary.json)
- [外部抓取 debug（六视角）对照数据](../artifacts/basket_camera_flicker/benchmark_external_six/results.json)
- [外部抓取补图（双视角）对照数据](../artifacts/basket_camera_flicker/benchmark_external_dual/results.json)
- [筐内抓取 debug（六视角）对照数据](../artifacts/basket_camera_flicker/benchmark_pick_six/results.json)
- [筐内抓取补图（双视角）对照数据](../artifacts/basket_camera_flicker/benchmark_pick_dual/results.json)
- [开门 debug（六视角）对照数据](../artifacts/basket_camera_flicker/door_six/benchmark.json)
- [开门补图（双视角）对照数据](../artifacts/basket_camera_flicker/door_dual/benchmark.json)
- [九种入口配置检查](../artifacts/basket_camera_flicker/configuration_tests.log)
- [最终 44 项入口配置与相机回归检查](../artifacts/basket_camera_flicker/final_checks.log)

修改留在工作区，未暂存。
