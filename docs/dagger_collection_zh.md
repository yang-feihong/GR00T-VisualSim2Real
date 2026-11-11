# 共用 DAgger 采集链路

推门、拉门、外部抓取和篮筐抓取共用 `BatchedTaskLoop.run_stages` 的控制权切换。
使用既有任务初始化和既有低层策略，只把高层指令的来源从模型切到专家。
本地不部署 VLA，默认连接 `tcp://172.23.63.45:54322`。

## 启动

在仓库根目录执行已有入口；宿主机运行时仍由入口转入 `doorman_train`：

```bash
AUTO_OPEN_MODE=dagger AUTO_OPEN_TASK=door DOOR_MOTION=push \
GPU_IDS=0 SEED_START=1700 SEED_END=1700 \
DAGGER_MODE=RTC DAGGER_MODEL_SECONDS=10 \
bash gr00t/rl/scripts/run_auto_open.sh
```

拉门设置 `DOOR_MOTION=pull`；抓取放置设置
`AUTO_OPEN_TASK=pick_external` 或 `pick_basket`、`PICK_OPERATION=pick_place`，
场景与物体配置继续使用原入口的环境变量。
切换同步执行只需设置 `DAGGER_MODE=SYNC`。

当前远端服务的 worker 只允许一个机器人 session 占用，因此一轮仅接受一个 seed；
多轮应串行启动，不能让多个进程同时占用这个端口。
不启用 DAgger 时，已有批量专家采集方式不变。

配置项：

| 环境变量 | 默认 | 含义 |
| --- | --- | --- |
| `DAGGER_MODE` | `RTC` | 参考库的 RTC 或 SYNC |
| `DAGGER_MODEL_SECONDS` | `10` | 模型阶段的仿真秒数，包含等待推理的物理步；0 表示直接专家 |
| `DAGGER_ENDPOINT` | `tcp://172.23.63.45:54322` | 已运行的 wholebody TCP v2 服务 |
| `DAGGER_INSTRUCTION` | 空字符串 | 语言入口，通用层不生成任务语言 |
| `DAGGER_IMAGE_HZ` | `4` | 模型相机时钟；沿用参考库校验规则 |
| `DAGGER_TARGET_REALTIME_FACTOR` | `1` | 模型阶段物理时钟的目标实时倍率 |
| `DAGGER_TIMEOUT_SECONDS` | `30` | 网络请求及模型结果过期时间 |
| `MAX_STEPS` | 原任务默认值 | 模型和专家阶段共用的总物理步数上限 |

入口直接开启双相机采集，不经过 canonical 后再 replay 的两阶段流程。
结果写入 `datasets/auto_open/work/dagger_*` 或 `datasets/pick/work/dagger_*`，
不会自动发布为 official release。

## 时序来自参考库

源码来源和文件 SHA256 见
[`vla_reference/README.md`](../gr00t/rl/data_collection/vla_reference/README.md)。

- 物理/低层保持 50 Hz 的仿真时钟，两种模式都不等待网络完成再 step。
  双线程分别上传观测和轮询结果，待发观测与待安装结果均采用 latest-only。
- 模型相机默认 4 Hz，以 13/12 个物理步交替触发。
  图像时间戳和目标实时倍率由原版 `SimulationImageClock`、`SimulationClock` 管理。
- **RTC**：新相机帧驱动重规划，继续执行当前动作块；新结果安装时跳过
  `current_step - source_step` 个动作。首块从第 0 个动作开始；完全过期的块丢弃。
- **SYNC**：执行完整动作块，中途不替换；结束后等待严格更新的一次相机 tick，
  才提交下次推理，新块从第 0 个动作开始。向服务报告执行游标为“下一动作索引”，
  最后一个动作完成后游标等于块长度，符合服务端的 SYNC 推理门控。
- 无可执行动作时底盘归零、保留机械臂和夹爪目标。等待期间物理、接触和重力继续演化。
- SE2 动作使用参考库的轨迹速度拟合与反馈控制；末端动作使用服务给出的物理绝对
  height-invariant pose，经当前机器人 XY/yaw 转换后走既有执行层；关节动作走既有关节控制。

传输采用参考服务支持的 JSON framing：8 字节大端长度 + JSON，
不是 ZMQ。服务负责模型相关解码，本地不解释模型 delta/归一化参数。
物理状态使用 v2 的命名字段，特别避免把数据集中的 base_pose/base_twist 排列直接发送给服务。

服务升级到 `vla_wholebody_closed_loop` 的 `4206cae` 后，客户端先通过原端点
查询 `capabilities`，按参考 SDK 的 `direct_worker.port/token` 在同一主机直连 worker，
后续请求和 release 均携带 `route` 代次。该协商由上传/轮询两线程共用，只执行一次。
worker 端口不可达时，仅在发送任何观测前保留原网关路径；模型切换、路由撤销或观测
投递不确定时不会自动重选 worker 或重发观测。旧服务没有该能力时继续使用原端点。
新增 `physical-target-columns-v1` 仅在二进制显式协商后启用，本地 JSON 客户端
继续接收标准逐帧 `targets`，无需改变 SYNC/RTC 或执行层。

## 接管与任务接口

模型阶段不调用专家的 `prepare/command/advance/plan_events`，阶段、路径游标和专家超时计数
保持冻结；相机、数据记录和低层物理循环继续运行。到配置时间后先取消模型 session、
清除动作块，再在同一物理世界调用专家，不 reset 机器人、门或物体。
默认从冻结的专家阶段接续；这不保证任意模型扰动后专家仍能完成任务。

Python 侧可在 `args.dagger_hooks` 设置 `DaggerHooks`：

```python
from gr00t.rl.data_collection.dagger import DaggerHooks

args.dagger_hooks = DaggerHooks(
    instruction=lambda row, state: task_instruction(row),
    should_takeover=lambda step, state: task_should_takeover(step, state),
    on_takeover=lambda fsm, planner, state, buffers: task_resume_expert(
        fsm, planner, state, buffers
    ),
)
```

也可以直接向共用 `run_stages(..., dagger=session)` 传入 session。
这里的回调在仿真线程运行；`on_takeover` 应根据当前物理状态选择专家阶段或重规划路径。
通用实现不包含卡住判定、阶段恢复规则、语言生成和模型 complete/blocked 信号的任务判定。
当前切换为整个 rank 一次性从模型转专家；不提供自动切回模型的任务策略。

网络/协议失败终止本轮并清理 session，不把失败当作专家成功，也不重试可能已送达的 observe。
迟到的响应通过本地取消门丢弃，不能在专家接管后再次覆盖指令。

## 数据与验证

沿用既有 state/action/video 写入器，记录真实派发动作，
每个 rank 的控制来源另存于 `logs/rankN-control/dagger_control.jsonl`。
该文件也复制到对应分片的 `meta/dagger_control.jsonl`，分片独立保留时仍带有来源标注。
文件头含 seed、时序和端点；随后记录观测排队、动作块及过期跳过量、逐帧控制来源、接管事件。
`control.step` 对应本轮采集从 0 开始的 action 行号，
`waiting=true` 表示当前模型控制帧没有可执行动作。
专家片段从 `takeover.step` 开始；模型期间不产生影子专家标签。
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
