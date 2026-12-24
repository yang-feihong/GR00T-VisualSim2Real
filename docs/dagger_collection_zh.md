# 共用 DAgger 采集链路

推门 DAgger 使用 `BatchedTaskLoop.run_stages`，与其他正式采集流程共用运行时、初始化和低层控制接口。
当前 DAgger 入口只支持推门；拉门、抓取及放置任务返回不支持。
本地不部署 VLA，默认连接 `tcp://172.23.63.45:54322`。

推门状态判定、三阶段切换及细分阶段恢复见[推门专家接管方案](dagger_push_expert_takeover_design_zh.md)。

## 启动

在仓库根目录执行已有入口；宿主机运行时仍由入口转入 `doorman_train`：

```bash
AUTO_OPEN_MODE=dagger AUTO_OPEN_TASK=door DOOR_MOTION=push \
GPU_IDS=0,1 SEED_START=0 SEED_END=15 MAX_ENVS_PER_RANK=8 \
DAGGER_MODE=SYNC DAGGER_MODEL_SECONDS=10 \
bash gr00t/rl/scripts/run_auto_open.sh
```

当前入口使用 `AUTO_OPEN_TASK=door`、`DOOR_MOTION=push`。
默认使用 SYNC；切换 RTC 设置 `DAGGER_MODE=RTC`。

本地支持多 env 张量并行。每个物理步统一处理模型控制行、专家控制行和接管保持行；
阶段、计时、机会、轨迹游标和动作发布均按设备张量及行掩码处理。正式批量 FSM、规划器、物理步和记录器继续共用。

新模型时段默认在每 0.5 仿真秒的离散时刻开始，集中准备观测，后台将就绪观测统一组成原生 batch 发布。
模型时段始终归属于开始时的阶段；碰撞、预定模型仿真时段结束、实际执行到 complete 或服务错误结束对应行的旧时段，再按当前状态重新分流。模型响应的墙钟耗时不触发专家接管。
超过模型并发名额的行继续执行专家，后续离散时刻按轮转顺序尝试分配名额。

模型并发名额与仿真 env 数独立。默认 `DAGGER_MAX_MODEL_ENVS=0`，允许全部本地 env 使用模型；
也可设正整数限制每 rank 的并发数。服务端 `max_sessions=null` 表示无固定会话上限，
`dynamic_batch.max_size=4` 是服务端 GPU microbatch 大小，由服务端调度，不用于限制本地 env 数。
会话报文的编解码、相机 JPEG 和每 episode 元数据封装位于 I/O 边界；不逐 env 执行任务控制或规划。

配置项：

| 环境变量 | 默认 | 含义 |
| --- | --- | --- |
| `AUTO_OPEN_MODE` | `official` | `online` 为在线专家采集，`dagger` 为在线 DAgger，`debug` 为六相机调试 |
| `DAGGER_MODE` | `SYNC` | 参考库的 RTC 或 SYNC |
| `DAGGER_ADMISSION_SECONDS` | `0.5` | 新模型时段开始的离散时刻间隔，向上取整为物理步 |
| `DAGGER_MAX_MODEL_ENVS` | `0` | 每 rank 最大模型并发数；0 使用全部本地 env |
| `DAGGER_MODEL_SECONDS` | `10` | 每个大阶段模型执行时长的采样上限，包含等待推理的物理步；0 表示全程专家 |
| `DAGGER_MODEL_MIN_SECONDS` | 上限的一半 | 每阶段模型执行时长采样下限 |
| `DAGGER_START_MODE` | `random` | 每阶段以模型、专家或等概率随机方式开场 |
| `DAGGER_EXPERT_MIN_SECONDS` / `DAGGER_EXPERT_MAX_SECONDS` | `0` / `10` | 专家先行时长采样区间（仿真秒） |
| `DAGGER_KEEP_PROGRESS_DEG` / `DAGGER_ADJUST_PROGRESS_DEG` | `5` / `15` | 推门点保留和调整目标的有效可推角度 |
| `DAGGER_ENDPOINT` | `tcp://172.23.63.45:54322` | 已运行的 wholebody TCP v2 服务 |
| `DAGGER_INSTRUCTION` | 空字符串 | 通用 session 的固定语言入口；正式推门任务按首次调用的实时状态生成语言，不使用此固定值 |
| `DAGGER_IMAGE_HZ` | `4` | 模型相机时钟；沿用参考库校验规则 |
| `DAGGER_TARGET_REALTIME_FACTOR` | `1` | 模型阶段物理时钟的目标实时倍率 |
| `DAGGER_TIMEOUT_SECONDS` | `30` | 连接尝试及退出清理的时间参数；模型响应没有墙钟超时接管 |
| `MAX_STEPS` | 原任务默认值 | 模型和专家阶段共用的总物理步数上限 |

DAgger 入口为 `AUTO_OPEN_MODE=dagger`，默认每卡 8 env，执行时直接记录双相机图像，不执行事后补图。
数据写入任务数据根下的 `work/` 在线数据集，验收通过和未通过的轨迹均按共用数据格式保存。
manual 的 canonical、debug、补图、online 和 dagger 默认复用兼容的常驻场景。
DAgger 每批重新创建模型会话、调度器、动作与历史缓存和记录器；只有上一批会话释放和后台线程退出后才复用场景。清理异常则退出该 worker。
相机布局、环境池大小或其他初始化配置不兼容时，自动退出旧的空闲 worker 后重建；设置 `AUTO_OPEN_PERSISTENT_SCENE=0` 可显式关闭复用。
共用相机入口在启动 Kit 前检查 NVIDIA Vulkan/RTX，缺少 GLVND 的 NVIDIA EGL 描述文件时在缓存目录补齐；保留显式配置的驱动选择。无相机 canonical 不要求该渲染预检。
常驻服务、启动租约和代码交接通过文件修改标记的变化及本进程单调时钟判断心跳停滞，不将 NFS 服务器的文件时间与本机墙钟相减。心跳文件被移除仍立即触发停止。

## 时序来自参考库

源码来源和文件 SHA256 见
[`vla_reference/README.md`](../gr00t/rl/data_collection/vla_reference/README.md)。

- 物理/低层保持 50 Hz 的仿真时钟，两种模式都不等待网络完成再 step。
  每 rank 共用上传线程和 batch 轮询线程，上传、结果、时钟通道分别复用连接。
  模型侧自主 RTC 的结果按前驱顺序交给执行器，每个控制步最多安装一个结果。
- 模型相机默认 4 Hz，以 13/12 个物理步交替触发。
  图像时间戳和目标实时倍率由原版 `SimulationImageClock`、`SimulationClock` 管理。
- **RTC**：新相机帧驱动重规划，继续执行当前动作块；新结果安装时跳过
  `current_step - source_step` 个动作。首块从第 0 个动作开始；完全过期的块丢弃。
- **SYNC**：执行完整动作块，中途不替换；结束后等待严格更新的一次相机 tick，
  才提交下次推理，新块从第 0 个动作开始。动作块执行期间继续上传相机和遥测，
  使用 `infer=false` 缓存输入。向服务报告执行游标为“下一动作索引”，
  最后一个动作完成后游标等于块长度，符合服务端的 SYNC 推理门控。
- 无可执行动作时底盘归零、保留机械臂和夹爪目标。等待期间物理、接触和重力继续演化。
- SE2 动作使用参考库的轨迹速度拟合与反馈控制；末端动作使用服务给出的物理绝对
  height-invariant pose，经当前机器人 XY/yaw 转换后走既有执行层；关节动作走既有关节控制。

传输采用参考服务支持的 JSON framing：8 字节大端长度 + JSON，
不是 ZMQ。服务负责模型相关解码，本地不解释模型 delta/归一化参数。
物理状态使用 v2 的命名字段，特别避免把数据集中的 base_pose/base_twist 排列直接发送给服务。

服务升级到 `vla_wholebody_closed_loop` 的 `4206cae` 后，客户端先通过原端点
查询 `capabilities`，按参考 SDK 的 `direct_worker.port/token` 在同一主机直连 worker，
后续请求和 release 均携带 `route` 代次。该协商由网络线程共用，只执行一次。
worker 端口不可达时，仅在发送任何观测前保留原网关路径；模型切换、路由撤销或观测
投递不确定时不会自动重选 worker 或重发观测。旧服务没有该能力时继续使用原端点。
新增 `physical-target-columns-v1` 仅在二进制显式协商后启用，本地 JSON 客户端
继续接收标准逐帧 `targets`，无需改变 SYNC/RTC 或执行层。

## 接管与任务接口

推门按三个大阶段管理：开门到小缝、继续开门到可通行、穿门到整机越过出口。
每阶段最多一次连续模型控制。模型执行期间冻结所属阶段和原时限，不检查阶段进度。complete、时长到期、非预期碰撞共用一个结束出口：关闭旧时段、丢弃剩余动作，再以最新状态分流。同阶段模型机会已经使用，由专家继续；新阶段按正常开场规则重新采样，可能直接开启新的模型时段，也可能由专家先行。

模型控制时，专家任务阶段、路径游标及超时计数冻结；共用 EE 执行层、相机、记录和物理循环继续运行。
切回时关闭模型结果门、清理动作块，根据当前物理状态重新选择正式专家入口并规划。
第一帧专家 EE 目标续发上一帧实际下发的世界系目标，后续轨迹续接共享物理参考与已有控制偏置。
接近把手路线的续接采样并入原有狗臂时间轴，统一由 `APPROACH_HANDLE` 执行。

每个连续模型控制时段在首次发布观测时选择一次语言，逐环境独立判断：门锁仍锁住且机器狗未进入把手站位容许区域时为 `Approach the door handle`；门锁仍锁住且站位到位时为 `Open the door`；物理解锁后为 `Enter the room`。站位复用专家重入的 `handle_station`，解锁复用 `handle_unlocked`，不以冻结的专家阶段或调度阶段猜测。该时段内所属阶段和语言均固定；旧时段结束后，只要重新开始模型时段（包括连续两段都由模型执行），都重新选择。

若模型动作包含 `complete=true`，在实际执行到该动作并完成对应物理步后，下一控制步终止该环境的旧模型时段，关闭会话并按当前状态重新分流；不执行该动作之后的剩余块，也不再为它发布新推理请求。未执行到的后续 `complete` 不触发时段结束；缺省此维度视为 false。该信号只结束旧模型时段，不强制转专家，也不宣告任务成功，记录原因 `model_complete`，与任务几何完成的 `complete` 区分。

Python 侧可在 `args.dagger_hooks` 设置 `DaggerHooks`：

```python
from gr00t.rl.data_collection.dagger import DaggerHooks

args.dagger_hooks = DaggerHooks(
    instruction_batch=lambda rows, state: task_instructions(rows),
    should_takeover=lambda step, state: task_should_takeover(step, state),
    on_takeover=lambda fsm, planner, state, buffers: task_after_takeover(
        fsm, planner, state, buffers
    ),
)
```

也可以直接向共用 `run_stages(..., dagger=session)` 传入 session。
回调在仿真线程运行。显式语言回调在每个连续时段首次调用时接收尚未确定语言的选定行，返回共享字符串或逐行字符串列表，随后同样锁定。额外切回条件返回布尔标量或 `[num_envs]` 掩码。
默认推门恢复由 `PushTakeover` 批量完成；`on_takeover` 每批调用一次，通过 `state["dagger_takeover_rows"]` 获得本次接管行。
默认语言由任务状态选择，显式语言回调可覆盖；模型 complete 请求结束当前模型时段，blocked 保留原记录含义，任务完成仍由物理状态和整机几何判定。

网络/协议失败关闭对应会话并将该行切回专家，其余行继续原有控制；错误事件保留在日志中。
投递不确定的 observe 不重试，后续大阶段重新使用模型时创建新会话。
迟到的响应通过本地取消门丢弃，不能在专家接管后再次覆盖指令。

## 数据与验证

沿用既有 state/action/video 写入器，记录真实派发动作，
每个 rank 的控制来源另存于 `logs/rankN-control/dagger_control.jsonl`。
全局日志保存批量数组；落到各分片的 `meta/dagger_control.jsonl` 时，只保留该行有效帧及事件，
将来源还原为明确的 `"model"`／`"expert"`。`diagnostics.dagger.control_sources` 同样逐行导出并检查与 action 帧数对齐。
文件头含 seed、时序和端点；随后记录观测排队、实际发布的逐环境语言、动作块及过期跳过量、逐帧控制来源、接管事件。
`control.step` 对应本轮采集从 0 开始的 action 行号，
`waiting=true` 表示当前模型控制帧没有可执行动作。
全局每帧 `control.source` 是 `[num_envs]` 数组，0 为专家、1 为模型，并附 `source_encoding`；
每分片 `control.source` 为字符串。`objective_stage` 为 1/2/3，`stage_control` 记录阶段机会及计时，
`takeover` 记录每次模型切回专家。模型期间不产生影子专家标签。
训练时应据此区分模型轨迹和专家监督数据，不能把整个混合轨迹当作纯专家示范。
现有任务物理验收继续有效，链路可运行不等于模型任务成功。

无需 Isaac Sim 的测试：

```bash
python -m pytest gr00t/rl/tests/test_task_runtime.py \
  gr00t/rl/tests/test_dagger_collection.py gr00t/rl/tests/test_dagger_transport.py -q
```

### 本机验证记录（2026-11-10）

使用指定远端服务、现有 `doorman_train` 容器和真实 Isaac Sim：

| 入口与模式 | 模型控制帧 | 专家控制帧 | 接管点 | 观察到的调度 |
| --- | ---: | ---: | --- | --- |
| 推门 RTC | 500 | 100 | step 500 / 10 s | 40 块，39 块跳过过期前缀，首块从 0 开始 |
| 推门 SYNC | 150 | 25 | step 150 / 3 s | 3 块均从 0 开始，安装 step 1/65/127，源观测 step 0/63/125 |
| 筐内抓取放置 RTC | 25 | 15 | step 25 / 0.5 s | 2 块，第二块跳过 2 帧；完成既有初始化后进入共用链路 |

三轮入口均正常退出并写入 manifest、表格审计与双相机视频。
这些是限定总步数的链路短测，未运行到任务成功，按既有验收进入 quarantine。
控制帧数包含模型等待帧，不能解释为每帧都有新的模型动作。

证据目录（仓库相对路径）：

- RTC：`datasets/auto_open/work/dagger_push_seeds1700-1700_20261110T162106_3726666`
- SYNC：`datasets/auto_open/work/dagger_push_seeds1700-1700_20261110T163123_3737297`
- 抓取放置：`datasets/pick/work/dagger_pick_basket_seeds0-0_20261110T163805_3741853`

每轮 `logs/rank0-control/dagger_control.jsonl` 可复核实际模型结果与接管点。
回归验证为 109 项通过，覆盖共用运行时、新增 DAgger、TCP/异步取消、
门/抓取入口、批量工作流、相机采集模式和原始末端命令记录。
分片来源日志复制也有独立断言；上述早期短测在该复制步骤加入前启动，
其原始来源日志保留在 rank 控制目录。


### 服务更新适配复核（2026-11-10）

对比参考库 `592c467` → `4206cae`：物理 v2 JSON 字段和 SYNC/RTC 兼容，
增加了上述 worker 发现与直连适配。在线只读能力验证确认 SYNC、RTC 两种配置均由
`172.23.63.45:54322` 发现并成功查询 `172.23.63.45:54323` 的能力。
本次未提交推理、重跑仿真或修改服务的模型加载状态；前述三轮仿真记录是升级前验证。
本次相关回归 44 项通过，包含并发首次协商、旧服务兼容、端口不可达回退、
路由撤销、模型未就绪、观测不确定失败及原有 SYNC/RTC 与接管测试。


### 服务更新适配复核（2026-12-14）

对照指定 GitLab 的 `440e73c` 和在线 `tcp://172.23.63.45:54322` 适配：

- `observe` 携带 `request_id`、`rtc` 和实时 `execution_confirmation`。
  客户端要求服务声明 `runtime_rtc_parameters=true`。
- 复用参考库的 `PublishedClock`，按物理步推进，并通过独立后台 `clock` 通道发布。
  相机、状态、指令时间戳与公共执行时钟处于同一仿真时间域。
- 协商到公共时钟和最新输入准备能力时，RTC 使用 `preparation_only`、
  `model_owned_rtc` 和 `model_execution_confirmation`；远端选择最新已准备输入并组织准入。
  结果按协商时间域及紧邻前驱校验。未声明公共时钟的运行时 RTC 服务复用原版
  `RTCTiming`；请求、结果与实际采用时延均在仿真执行时间域计算。
- 实际采用反馈在共用执行层发布指令后记录，接收结果本身不作为采用确认。
  SYNC 持续传输相机和遥测；明确未提交的推理请求在后续新观测上重试，
  并继续遵守完整动作块确认条件。网络投递不确定的请求仍终止会话。
- 协商 20 ms 长轮询和扩展时间诊断；服务声明不支持长轮询时回退非阻塞轮询。
  JSON 物理状态、标准逐帧目标及 worker 自动发现继续沿用。

原始时钟及 RTC 计算代码的来源、提交和 SHA256 见 `vla_reference/README.md`。
模型接口适配之上，当前推门已接入三个大阶段的随机切换和任务相关恢复，详见推门接管方案。


本次验证：

- 56 项针对性回归通过，覆盖共用运行时、必填 RTC 契约、仿真时钟域、真实发布确认、
  前驱顺序、SYNC 持续上传/明确未提交后的重试、长轮询降级及取消迟到结果。
- 连接指定真实服务，分别通过本地 `DaggerSession` 连续安装 3 个 SYNC、RTC 动作块。
  SYNC 的三个源步为 0/63/125，均从动作索引 0 开始；RTC 为 0/13/25，
  首块从 0 开始，后两块分别跳过 10 步。worker 端口由能力协商得到，本次为 54324。
- 上述在线短测使用固定测试状态和双路测试图像验证接口与动作块调度，未启动 Isaac Sim，
  不作为模型任务成功或物理执行效果的证据。

在线短测日志：
[`SYNC`](../artifacts/dagger_interface_20261214/sync_control.jsonl)、
[`RTC`](../artifacts/dagger_interface_20261214/rtc_control.jsonl)。

```bash
python -m pytest gr00t/rl/tests/test_task_runtime.py \
  gr00t/rl/tests/test_dagger_protocol.py gr00t/rl/tests/test_dagger_collection.py \
  gr00t/rl/tests/test_dagger_transport.py -q
```

验证记录见 [推门 DAgger 验证](../artifacts/dagger_push_20261214/README.md)，包含 SYNC/RTC 远端模型物理仿真及当前验证范围。


### 多 env 张量并行（2026-12-14）

对照参考库 `b305fd60cb280f485ada7c5a2bbe44fe2f2361cb` 的 `WholebodyBatchClient` 和
`SessionMultiplexer`：采用 `op=batch`、`batch_op` 和 `requests`，行内保留独立 v2 会话。
整个 rank 共用连接及固定数量线程；不会为每个 env 创建网络线程或套接字。
JSON 报文按 16 MiB 上限自动拆帧，单行超限只影响该行。返回结果按会话身份验证，
单行错误只使该行切回专家；投递不确定的 observe 不重试。

SYNC/RTC 的结果轮询与执行时钟心跳持续运行，仿真暂停时保持相同步号和动作游标。
每次 batch poll 前批量刷新 execution clock 心跳，即使仿真时间未推进，也保持服务端时钟有效。
动作安装、过期前缀和执行确认沿用参考规则。

`TensorStageSchedule` 管理批量机会和名额，`TensorActionBank` 一次 gather 并调用正式批量控制接口，
`BatchModelIO` 负责网络边界。SE2 轨迹参考在收包时调用原版拟合；反馈控制按相同公式张量化，并与原版逐项对照测试。

多环境接口、50-env 本地/远端验证和四 env 正式仿真结果见
[批量验证报告](../artifacts/dagger_batch_20261214/README.md)。
这些验证分别检查网络协议、控制并行和短程仿真，完整推门成功率仍需长程多场景验证。

### RTC 固定延迟联调

RTC 仿真接口验证采用固定 200 ms 延迟：50 Hz 下前 10 行为强引导，
执行预测索引 `[10,20)`。到达换块时刻后，真实推理未完成则暂停整个测试批次，
保持 PublishedClock、执行游标和记录帧不变，收齐结果后继续。
首块作为无前驱启动块从索引 0 执行。

专用验证脚本通过既有 runtime-owned RTC 参数指定 `delay_steps=10/execution_horizon=20`，
不使用墙钟耗时推算仿真已经执行的步数。远端 50 env 已全部连续接到第 4 块。
这一修改目前用于网络与动作执行联调；生产采集默认 SYNC，生产 RTC 调度未在此次调整。
脚本、实际请求参数和结果见[固定延迟验证](../artifacts/dagger_batch_20261214/README.md)。

### 持续实验工作目录（172.23.64.130）

本套 DAgger 的本次及后续任务统一复用共享盘目录
`/mnt/data-b2/yangfeihong/dagger_vlnverse_sync_20261214/`，实验结束后保留。
在其中按实验建立子目录，代码、运行时、缓存、日志和采集输出均放入此根目录。
场景源数据只读使用 `/mnt/data-b2/vlnverse_scenes/`；远程原生存储不放大文件。
具体目录约定保存在该根目录的 `README.md`。

### DAgger 在线采集

DAgger 统一使用 `AUTO_OPEN_MODE=dagger`，执行过程中直接记录双相机图像。实验记录保存在上述持久实验工作目录的 `reports/` 下。


### 在线采集入口

`AUTO_OPEN_MODE=online` 使用实时执行与双相机记录流程，由专家决策；
`AUTO_OPEN_MODE=dagger` 使用相同的在线记录流程，启用推门 DAgger，SYNC 为默认调度，RTC 可配置。
`debug` 继续使用原六相机流程。online 和 dagger 均不执行事后补图。

共享 VLNVerse 场景选择按 `seed // 16` 分组，开门和抓取共用，任务随机流仍使用各自 seed。
默认普通采集每卡 48 env，两卡共 96；online 和 dagger 默认每卡 8 env。
本次 seed 0–15 同属一个场景，两卡各 8 env 同时执行。
旧数据及已分配队列保持原始 seed/场景记录，新配置不重解释历史数据。

在线双相机记录复用补图的 `render_images_batch`：每个控制帧一次批量读取活跃环境，episode writer 只负责本行的像素变换、编码和元数据记录。该路径同时用于 online 专家和 DAgger 采集。

等待模型结果期间保持模型所有权，不因首帧预热、网络等待或推理较慢而切回专家。TCP 连接超时在发送请求前重试；请求已发送后在原连接等待响应，不重发投递不确定的观察。人工停止通过关闭连接打断等待。预定模型时段仍使用原有仿真步计时。

online、DAgger 与补图统一使用 `isaaclab_app.py` 的共享 RTX 配置：原有六项特性开启、直接光和反射各2 SPP，DLSS 使用 balanced 模式并启用 AI 去噪，关闭帧生成。相机标定、鱼眼模型和视野圆继续沿用 episode 配置。数据来源记录实际生效的画质设置，设置漂移则报错。启动预检还要求 NGX 驱动库可加载，避免只有基础 RTX 可用却静默失去去噪。

批次退出时，相机／模型资源清理异常会延后到原有终态发布队列完成之后处理。人工中止仍保存实际已完成的帧并记录 `aborted`，清理错误保留在批次 `summary.json`；非中止批次在保存后报告清理失败，常驻服务不会接收下一批。

## 启动耗时诊断（2026-12-18）

固定入口默认开启 `AUTO_OPEN_STARTUP_TIMING=1`，online、canonical均生效。沿用原启动命令即可记录；在相同命令前设置 `AUTO_OPEN_STARTUP_TIMING=0` 可统一关闭新增阶段计时、后台采样和决策启动耗时报告。关闭时装饰器直接返回原函数，不启动诊断线程、不写诊断文件；物理初始化验收等原有业务记录继续保留。

每个进程保存到数据根目录的 `logs/rank<R>.wave<W>.startup.pid<PID>.jsonl`，正常结束诊断后另写同名 `.summary.json`。主机、rank、GPU、wave、PID、公共入口耗时、rank进程启动耗时均有独立字段；并记录入口、源码指纹计算起止、supervisor、rank启动时间戳，可定位进程启动之前的准备开销；重试和不同批次不会覆盖同一文件。日志随实验目录一起拉回。无监督进程入口则落到该进程的output目录。

阶段覆盖：Python入口依赖导入、Arrow/视频库预加载、Kit启动、环境配置、Isaac Lab环境/物理启动、场景装配与USD生成、房间网格和碰撞加速结构、相机创建及首次渲染、低层策略checkpoint加载、reset和物理稳定、逐环境controller初始化、逐环境数据采集器和资产快照、门缝截面及开门目标、站位表读取验证、红区包络、FSM/规划器初始化、首次靠近规划、DAgger初始化、模型协议协商和网络调用。普通运行到第40个控制步结束诊断；DAgger还等待首个模型动作块，避免模型控制较晚启动时漏记首次连接/响应。若更早结束或异常退出，保留已有记录。

`phase_begin`在工作开始前落盘，`phase_end`包含墙钟与进程CPU耗时。每15秒输出heartbeat：尚未结束的阶段及持续时间、主线程的文件/函数/行号栈、进程CPU时间、RSS/峰值RSS、线程数、Linux进程I/O累计计数。不会输出局部变量、图像或网络请求内容。若原生代码持有GIL导致采样线程不能调度，heartbeat可能暂停，但最后的阶段开始记录仍在文件中。

先看summary按耗时排序的阶段，再沿`span_id/parent_id`定位子阶段。耗时为**包含子阶段的墙钟时间**，不能把父子阶段简单相加。CPU时间也是整个进程的累计时间，包含后台线程；I/O计数应比较相邻采样的增量。不额外调用CUDA同步，异步GPU工作的等待可能记入后面的自然同步点；本记录用于定位启动阻塞范围，不是精确GPU内核性能分析器。

进程崩溃、卡死被终止而没有summary时，在仓库根目录汇总已写出的JSONL（允许末行不完整）：

```bash
python -m gr00t.rl.startup_timing /path/to/logs/rank0.wave1.startup.pid123.jsonl > /tmp/startup-summary.json
```

`unfinished`列出没有结束记录的阶段。正常诊断窗口关闭时仍有后台任务，也可能出现在该列表中，应结合`terminal.status`区分窗口结束和进程中断。诊断写盘失败会报告警告并关闭诊断，不改变任务结果。

细化记录还包括以下内容：

- Kit 的配置解析、SimulationApp 创建、扩展加载和渲染设置分别计时。原生 Isaac Lab 启动进一步拆成 simulation context 构造、stage/物理/渲染设置、Fabric 加载、reset、initialize_physics、play、forward、render、scene 构造/克隆/更新、articulation 和接触传感器初始化。SDK 方法计时只在对应启动调用期间临时安装，并在正常或异常返回时恢复；版本缺少某方法会记录 `sdk_timing_method_missing`。
- 场景记录逐资产 USD 引用、门生成、机器人 articulation、地形、起始回调排空、碰撞修正/过滤、物理复用，以及房间数、唯一资产数、复用数量。网格记录 USD 打开、表面提取、投影、实际内存命中/依赖失效重建/等待其他线程生成，以及磁盘缓存锁等待、读取解压、生成和压缩写入。BVH 记录构建、缓存重建时的驻留量/预算/累计构建及淘汰数、淘汰、原本已有的 CUDA 同步和 allocator 缓存释放；这些计时不增加 CUDA 同步。
- 相机首帧逐次记录姿态同步 render（最多 8 次）、参数读回、postprocess 排空、32 次 temporal history render、RGB 读回和空数据重试；成功后记录实际次数、相机数与环境数，可分辨一次 render 很慢还是多次重试累计。
- 首次规划拆开场景快照、目标采样、request 建立、被动地图构建、各批次优化、原始几何验收和 EE reference；优化批次记录环境数量、迭代预算、是否恢复分支，验收批次记录候选数量。低层策略拆开 checkpoint 反序列化/设备加载、元数据读取、网络构造、迁移设备、权重安装；站位表拆开 bundle 验证与 NPZ 读取解压。
- 网络记录操作类型，分别计时 JSON 序列化、通道锁等待、TCP 连接、发送、等待回复头、接收正文、JSON 解码，并记录收发字节数。不会记录请求/回复正文。等待回复头包含网络及远端服务等待；仅凭客户端计时不能进一步区分服务端排队、模型加载、推理等内部耗时，需要结合服务端日志。

每个阶段起止都采集主机资源快照，summary 的 `resource_delta` 给出该阶段内进程 CPU、磁盘/系统 I/O、主次缺页、上下文切换、内存等变化。资源是进程范围，包含并行线程与诊断自身开销，不能解释为单个函数独占消耗；RSS 是即时值，峰值 RSS 是进程历史峰值。heartbeat 同时保存所有可见 Python 线程的名字、文件、函数及行号栈，以检查占用网络/预处理工作的后台线程。

summary 的 `aggregates` 按阶段名和网络操作分别汇总调用次数、累计包含子阶段耗时、最小/最大值、P50/P95、错误次数与 `total_self_wall_s`。`self_wall_s` 扣除同线程直接子阶段时间区间的并集，帮助找尚未拆开的耗时；它仍包含等待和未埋点工作，不能当作函数纯计算时间。不同线程及递归调用可能重叠，所有累计项也不能直接相加作为启动总耗时。原始 JSONL 保留每次调用和父子关系，用于核对汇总与重试过程。

### Online启动首帧共享采集

Online环境的reset只标记相机需要同步，不立即渲染或Camera.update；相机在站稳后的首次真实取图时执行原有阻塞姿态核对、后处理、时序历史及非空读回保证。第0个控制步声明全部活动env及dual相机的共享采集范围；首次模型取图会采集完整范围，随后第0帧记录直接复用对应图像。若本步没有模型取图，则由记录触发同一次采集。共享结果在物理步进前及退出控制循环时释放，后续状态不复用旧图。每rank8env且相机池8时，这将原先两次reset同步、模型首观测和第0帧记录的四次独立同步采集合并为一次批量采集；较小相机池仍按原有槽位分组安全读取。

启动诊断记录`camera.reset_sync_deferred`、`camera.shared_capture_created`与`camera.shared_capture_reused`，结合实际`camera.render_frame`和`camera.pose_sync_render`计数判断是否执行了底层渲染。外层`camera.render_batch`仍会记录各消费者请求，不能将缓存请求次数当作原生渲染次数。此处保留非online调用者原有reset同步行为；实际启动收益需以新运行计时为准。

### render内部诊断

`AUTO_OPEN_STARTUP_TIMING=1`时默认同时启用`AUTO_OPEN_RENDER_DIAGNOSTICS=1`；总开关置0会关闭所有新增诊断。仅关闭渲染深度诊断可设置`AUTO_OPEN_RENDER_DIAGNOSTICS=0`，启动阶段计时继续保留。容器入口透传该开关。

每次启动窗口内的`camera.render_frame`分别记录`render.forward`、`render.set_setting`（包含设置路径和值）、`render.set_render_mode`、`render.kit_app_update`及`render.cuda.set_device`；原SDK方法不改写，临时包装器在成功或异常退出时恢复。原生profiler设置本身也单独计时为`render.native_profile_setup`。

同日志目录生成带PID/单调时钟唯一标识的`.render-*.native.jsonl`及`.render-*.cpu.json.gz`。CPU文件使用当前Kit自带的`carb.profiler-cpu.plugin`压缩Chrome Trace格式，保留原生多线程任务作用域、嵌套关系和源码信息；`auto_open.app_update.N`作用域与JSONL的update_index、unix_ns、monotonic_ns对齐。采集覆盖同步、后处理及历史帧，使同步慢帧事件能随后续自然更新排空；不额外调用render或强制GPU同步。JSONL每5秒采样全部Linux原生线程的CPU ticks、调度状态、wchan和schedstat，另记录更新前后边界及可用Hydra GPU profiler结果（GPU结果可能延迟或为空，保留原始结果，不视作该帧没有GPU工作）。原生文件占用、接口不可用或恢复失败均明确记录；已有外部CPU文件采集不会被覆盖。原生profiler会带来测量开销，因此不能将开启/关闭诊断的耗时直接当作完全同条件性能比较。

不使用阻塞的`IProfileMonitor.get_last_profile_events()`读取首帧；它在没有已发布完整profiler帧时可能等待。CPU明细通过原生文件留存。新增记录只能覆盖SDK/引擎公开的作用域，未埋点的驱动内部工作仍可能无法直接命名；此时保留时间线和线程证据，不猜测原因。

Online初始化时，`_initial_camera_capture_pending`还会在reset和物理step作用域临时关闭SDK的RTX传感器渲染需求，跳过reset的纹理等待渲染及站稳过程的自动渲染，保持接触解算和惰性传感器更新。它不将render函数改为空操作，避免纹理等待循环无法前进。首次正式图像同步成功后清除此标志，恢复通常的物理步渲染策略；GUI运行保持原行为。SDK物理启动自身必需的Kit更新不属于重复的相机取图。

初始化期间runner的`step_once`不读取附带RGB，也不触发预览/截图；站稳流程只消费动作和物理状态。`_initial_camera_capture_pending`统一控制这些旁路，首次正式取图成功后恢复原行为，避免站稳阶段的配置切换触发额外同步采集。

深度诊断启动时将CPU加入Kit原生profiler后端列表，保留已有NVTX或显式其他后端，同时启用GPU profiler。只在诊断总开关和render子开关均开启时添加这些Kit参数，避免仅加载CPU插件但原生任务仍只路由到NVTX、文件拿不到实际任务事件的情况。实际启用后端另写`render_profiler_launch`。


### 普通与 DAgger 共用落盘验收（2026-12-24）

物理采集及补图统一使用 `data_collection.door_acceptance.evaluate_door_episode`，不再选择独立 DAgger 验收。成功结果、接触穿透、底盘异常指令、把手至少20°及解锁、整机通过、最后至少50帧实际稳定和审计规则作用于整条轨迹；机械臂目标跳变只检查实际专家执行段。每帧必须带 `model`／`expert` 来源，普通采集标为全 expert，补图保留原来源。专家每一步按 FSM 映射到接近、操作把手、通行中的一类，允许模型接管后重入阶段，不要求固定的进入次数或完整三阶段顺序。

专家停车、接近时夹爪关闭、操作把手时底盘停止且不 reset、抓取闭合后不重开、压把手和开门时闭合保持、通行期间不重复 reset，以及异常环境接触，仅检查专家控制帧。每次从 model 切回 expert 后的前1秒（50控制帧）只豁免异常环境接触；初始专家不豁免，穿透检查始终生效。最终稳定检查始终生效。

不再以固定两次夹爪开合、20 mm缝隙后的松手时机、固定阶段进入次数及第5关节切换阈值、通行前第6关节角度、双指非零接触证据、终态门开度或独立 middle 快照复核拒绝轨迹。运行时的成功条件和专家执行流程不因此改变。

历史普通数据可缺省控制来源；验收按纯expert解释且不改写原文件。新采集写入`control_source_annotation_version=1`，新非DAgger轨迹逐帧记录expert。新数据或任何DAgger数据缺失来源仍拒绝；补图只对历史纯专家来源补齐expert，不替新数据补造来源。

专家控制权接管与实际专家指令执行分别识别：有`ee_handoff`事件的交接保持帧排除在专家专属规则之外，控制来源仍保留原始model/expert标记。接管后夹爪由继承目标严格按共享命令限速连续闭合到0时，接近阶段允许该闭合过程；不允许停在非0、重新打开或闭合后重开。该识别不豁免穿透、底盘指令异常或最终稳定检查，也不增加统一时间宽限。

机械臂目标的短时跳变返回检查仅作用于连续的实际专家执行段：基准帧、跳变帧与返回见证都在同段，模型或交接保持帧不能拼接进窗口。普通纯专家数据仍检查全部专家段；底盘指令跳变继续检查全轨迹。
