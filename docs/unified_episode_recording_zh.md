# 抓取与开门的统一实验记录

数据集元数据版本为 `b2_z1_manipulation_v2`，episode 版本为 `manipulation_episode_v1`；版本号在共享 `schema.py` 唯一定义，历史 v1 数据只作兼容读取。

新实验通过 `gr00t.rl.data_collection.dataset.DatasetWriter.write_episode(EpisodeData)` 保存；底层 episode 文件只由 `data_collection/episode.py` 的 `EpisodeWriter` 写出。任务适配器只构造数据，验收策略只计算原因与指标，不定义第二套保存格式。开门验收位于 `door_acceptance.py`，抓取数据构造及验收位于 `pick/dataset.py`。

## 文件与数据含义

每个 seed 的 shard 结构相同：

记录以可复现所需输入为准：大数值输入按内容哈希写入数据集共享的 `assets/` 二进制文件，资产快照只保存一次。每例保留输入引用、随机化、初始状态及实际状态/命令轨迹；manifest、训练索引和验收报告不重复内联 mesh 数组。开门在初始化捕获资产时就使用相同存储，避免再次遍历海量数值生成 JSON。抓取通过同一个共享写出器处理场景输入。

`EpisodeReader.provenance()` 按需校验并还原完整输入；普通 manifest/统计读取不展开几何数据。搬迁数据集应连同 `assets/` 一起搬迁；正式回放自动复制依赖，canonical 指纹包含引用资产。历史内联 JSON 和 JSON-pointer 引用继续支持读取。

```text
shards/episode-seedN/
  episodes/episode_000000/
    manifest.json       # manipulation_episode_v1；最后发布 complete
    execution.npz       # 所有实验的 observation_state[N,58]、action[N,25]
    planning.json        # 按时间追加的规划决策，含失败与重试
    events.json          # 阶段进入、规划与任务事件
    diagnostics.json    # 验收、初始化、运行及几何诊断
    arrays.npz          # 规划/诊断引用的具名数值数组，无 pickle
    camera_timing.json  # 有图像时记录实际时钟
  raw_audit/...         # 接受实验的物理状态与实际下发命令
  raw_contacts/...      # 物理子步接触聚合
  data/...             # 仅通过验收的数据进入 LeRobot 训练投影
  quarantine/...       # 未通过验收时的审计、接触、视频；同样的字段定义
  meta/...             # 共享数据集索引、训练特征、验收和溯源投影
```

场景输入配置单独命名为 `scene.json`，与 episode manifest 区分；历史 `episode.json` 仅兼容读取。初始化的候选场景、逐次验收历史、观察状态及碰撞模型统一进入 diagnostics，不再另写阶段专用 JSON/PT。

初始化拒绝也使用同一接口，帧数为 0；空表不代表产生过物理帧。未通过验收仍保留 execution、规划与诊断，不能只检查是否存在训练 parquet 来判断是否有可分析数据。

`task.kind` 区分 `object_pick` 和 `door_open`，`variant` 描述 external/basket/push/pull，`operation` 描述具体操作。任务与 `task_stage`、实际下发动作分开。达到配置的中间终止阶段只意味着 `terminal_success`，完整任务的 `task_success` 为 null，不冒充完整任务成功。验收结果独立于控制器报告。

manifest 提供稳定的 episode ID、seed、文件索引、任务、结果、时间/单位约定、按实际执行划分的阶段实例及数据可用性。重新写出同一个 episode 保留 ID。写入失败时 manifest 停留在 writing，读者不得加载半成品。

## 通用规划接口

所有阶段使用 `data_collection/planning.py`，不按阶段定义不同的记录类或写出函数：

- `PlanningJournal.decision`：规划触发帧、所属阶段、输入状态和事件名称。
- `record_search`：候选参数、具名检查、检查是否实际执行、评分、候选原始 ID、选中索引及选择策略。
- `record_trajectory`：选中名义轨迹的具名通道、有效长度、是否获准发布。

候选维度统一为 `[batch, candidate, ...]`；筛选轮次使用相同结构，后续子集用 `candidate_ids` 关联原始候选。`selected_index=-1` 表示没有选中项。尚未检查的候选必须通过 evaluated 掩码与已失败候选区分。参数和指标名称应标明单位与坐标系，例如 `position_world_m`、`orientation_world_wxyz`。实际控制轨迹属于 execution/audit，不能与预规划轨迹混淆。

共享 `StagePlanningEvents.execute_plan` 包围阶段入口规划，保存输入和该次新增诊断。GPU 在线阶段只复制记录快照，结束后才转到 CPU，不将记录送回规划计算。按次保存，不用阶段名覆盖早先重试。轨迹按有效长度裁掉 padding。阶段没有记录时标记 not_recorded，不推断为没有做过规划。

当前接入：接近站位采样及路由筛选、抓取预抓姿态与路线筛选、凝视粗筛/密集检查、抬升路线、门把手 pitch 筛选、门缝站位/插入、门板圆弧、收臂、放置撤离及复位退让采样；其他阶段的输入、选中路径及现有诊断通过同一规划边界保存。确定性阶段无需虚构候选。

## 时间、形状及读取

观测属于控制区间开始，action 作用于该区间，post 状态属于区间结束；物理接触使用明确区间边界。sim_time_ns 单调，frame_index 从 0 连续计数。世界坐标为仿真世界 Z 向上，长度米、角度弧度；四元数约定在字段名及 manifest 中明确。root_state 的原始排列保留 wxyz，独立 pose 字段使用 xyzw。

审计表的任意多维数值通道采用同一个 Arrow 写出器，原始尾维保存在 tensor_shapes 元数据中。`EpisodeReader.table/records/execution` 是统一读取入口，恢复包括零个干扰物在内的原始数组形状。规划和诊断数组保留数值 dtype；JSON 非有限数使用显式 nonfinite 标记，不产生非法 JSON。

历史 PT、metadata 和独立规划 NPZ 不会被补写成并不存在的历史记录。旧数据的读取兼容留在消费者；新实验不再写 control_record.pt、metadata.json 或各阶段独立规划 NPZ。网页同时识别历史格式与统一 manifest，旧链接保持可用。

本次不重跑机器人实验，也不修改已经完成的历史实验。回归检查使用 CPU、合成状态和已有记录。
