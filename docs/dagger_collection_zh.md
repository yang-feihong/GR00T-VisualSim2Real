# 共用 DAgger 采集链路

推门 DAgger 使用 `BatchedTaskLoop.run_stages`，与其他正式采集流程共用运行时、初始化和低层控制接口。
当前 DAgger 入口只支持推门；拉门、抓取及放置任务返回不支持。
本地不部署 VLA，默认连接 `tcp://172.23.63.45:54322`。

推门状态判定、三阶段切换及细分阶段恢复见[推门专家接管方案](dagger_push_expert_takeover_design_zh.md)。

## 启动

在仓库根目录执行已有入口；宿主机运行时仍由入口转入 `doorman_train`：

```bash
AUTO_OPEN_MODE=online DAGGER_ENABLED=1 AUTO_OPEN_TASK=door DOOR_MOTION=push \
GPU_IDS=0,1 SEED_START=0 SEED_END=15 MAX_ENVS_PER_RANK=8 \
DAGGER_MODE=SYNC DAGGER_MODEL_SECONDS=10 \
bash gr00t/rl/scripts/run_auto_open.sh
```

当前入口使用 `AUTO_OPEN_TASK=door`、`DOOR_MOTION=push`。
默认使用 SYNC；切换 RTC 设置 `DAGGER_MODE=RTC`。

本地支持多 env 张量并行。每个物理步统一处理模型控制行、专家控制行和接管保持行；
阶段、计时、机会、轨迹游标和动作发布均按设备张量及行掩码处理。正式批量 FSM、规划器、物理步和记录器继续共用。

新模型时段默认在每 0.5 仿真秒的离散时刻开始，集中准备观测，后台将就绪观测统一组成原生 batch 发布。
模型自主跨阶段继续推理；碰撞、超时或服务错误立即结束对应行的模型时段。
超过模型并发名额的行继续执行专家，后续离散时刻按轮转顺序尝试分配名额。

模型并发名额与仿真 env 数独立。默认 `DAGGER_MAX_MODEL_ENVS=0`，允许全部本地 env 使用模型；
也可设正整数限制每 rank 的并发数。服务端 `max_sessions=null` 表示无固定会话上限，
`dynamic_batch.max_size=4` 是服务端 GPU microbatch 大小，由服务端调度，不用于限制本地 env 数。
会话报文的编解码、相机 JPEG 和每 episode 元数据封装位于 I/O 边界；不逐 env 执行任务控制或规划。

配置项：

| 环境变量 | 默认 | 含义 |
| --- | --- | --- |
| `AUTO_OPEN_MODE` | `official` | `online` 为在线双相机采集，`debug` 为六相机调试 |
| `DAGGER_ENABLED` | `0` | online 默认专家执行；设为 1 启用推门 DAgger |
| `DAGGER_MODE` | `SYNC` | 参考库的 RTC 或 SYNC |
| `DAGGER_ADMISSION_SECONDS` | `0.5` | 新模型时段开始的离散时刻间隔，向上取整为物理步 |
| `DAGGER_MAX_MODEL_ENVS` | `0` | 每 rank 最大模型并发数；0 使用全部本地 env |
| `DAGGER_MODEL_SECONDS` | `10` | 每个大阶段模型执行时长的采样上限，包含等待推理的物理步；0 表示全程专家 |
| `DAGGER_MODEL_MIN_SECONDS` | 上限的一半 | 每阶段模型执行时长采样下限 |
| `DAGGER_START_MODE` | `random` | 每阶段以模型、专家或等概率随机方式开场 |
| `DAGGER_EXPERT_MIN_SECONDS` / `DAGGER_EXPERT_MAX_SECONDS` | `0` / `3` | 专家先行时长采样区间 |
| `DAGGER_KEEP_PROGRESS_DEG` / `DAGGER_ADJUST_PROGRESS_DEG` | `5` / `15` | 推门点保留和调整目标的有效可推角度 |
| `DAGGER_ENDPOINT` | `tcp://172.23.63.45:54322` | 已运行的 wholebody TCP v2 服务 |
| `DAGGER_INSTRUCTION` | 空字符串 | 语言入口，通用层不生成任务语言 |
| `DAGGER_IMAGE_HZ` | `4` | 模型相机时钟；沿用参考库校验规则 |
| `DAGGER_TARGET_REALTIME_FACTOR` | `1` | 模型阶段物理时钟的目标实时倍率 |
| `DAGGER_TIMEOUT_SECONDS` | `30` | 网络请求及无有效动作时等待新模型结果的超时 |
| `MAX_STEPS` | 原任务默认值 | 模型和专家阶段共用的总物理步数上限 |

入口沿用正式 canonical → 成功 seed 补图 → release 两阶段流程。canonical 保留模型输入所需的在线双相机，不录视频；补图读取已记录状态，不重新执行控制或物理。
轨迹写入任务数据根下的 `canonical/`，成功样本补图后写入 `releases/`；未完成任务的原始记录保留在 canonical 的 quarantine 中。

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
每阶段最多一次连续模型控制。模型自主跨阶段时保持推理，使用新阶段机会并重新计时；
超时或非预期碰撞后切回专家，专家完成本阶段。新阶段可以直接交模型，或先由专家随机执行一段。

模型控制时，专家任务阶段、路径游标及超时计数冻结；共用 EE 执行层、相机、记录和物理循环继续运行。
切回时关闭模型结果门、清理动作块，根据当前物理状态重新选择正式专家入口并规划。
第一帧专家 EE 目标续发上一帧实际下发的世界系目标，后续轨迹续接共享物理参考与已有控制偏置。
接近把手路线的续接采样并入原有狗臂时间轴，统一由 `APPROACH_HANDLE` 执行。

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
回调在仿真线程运行。语言回调接收选定行，返回共享字符串或逐行字符串列表。额外切回条件返回布尔标量或 `[num_envs]` 掩码。
默认推门恢复由 `PushTakeover` 批量完成；`on_takeover` 每批调用一次，通过 `state["dagger_takeover_rows"]` 获得本次接管行。
语言由任务入口或回调提供。模型 complete/blocked 信号保留原含义，任务进度由门角和整机几何判定。

网络/协议失败关闭对应会话并将该行切回专家，其余行继续原有控制；错误事件保留在日志中。
投递不确定的 observe 不重试，后续大阶段重新使用模型时创建新会话。
迟到的响应通过本地取消门丢弃，不能在专家接管后再次覆盖指令。

## 数据与验证

沿用既有 state/action/video 写入器，记录真实派发动作，
每个 rank 的控制来源另存于 `logs/rankN-control/dagger_control.jsonl`。
全局日志保存批量数组；落到各分片的 `meta/dagger_control.jsonl` 时，只保留该行有效帧及事件，
将来源还原为明确的 `"model"`／`"expert"`。`diagnostics.dagger.control_sources` 同样逐行导出并检查与 action 帧数对齐。
文件头含 seed、时序和端点；随后记录观测排队、动作块及过期跳过量、逐帧控制来源、接管事件。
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

### DAgger 正式两阶段采集

`AUTO_OPEN_MODE=dagger` 复用正式 canonical → 成功 seed 补图 → release 流程。canonical 的双相机只用于模型输入，不录视频；补图从记录状态渲染，继承 DAgger 来源及验收，不重新执行模型或专家。实验记录保存在上述持久实验工作目录的 `reports/` 下。


### 在线采集入口

`AUTO_OPEN_MODE=online` 使用现有实时执行与双相机记录流程，默认专家决策；
设置 `DAGGER_ENABLED=1` 启用推门 DAgger，SYNC 为默认调度，RTC 可配置。
`debug` 继续使用原六相机流程。online 不执行事后补图。

共享 VLNVerse 场景选择按 `seed // 16` 分组，开门和抓取共用，任务随机流仍使用各自 seed。
默认普通采集每卡 48 env，两卡共 96；online 默认每卡 8 env。
本次 seed 0–15 同属一个场景，两卡各 8 env 同时执行。
旧数据及已分配队列保持原始 seed/场景记录，新配置不重解释历史数据。

在线双相机记录复用补图的 `render_images_batch`：每个控制帧一次批量读取活跃环境，episode writer 只负责本行的像素变换、编码和元数据记录。该路径同时用于 online 专家和 DAgger 采集。
