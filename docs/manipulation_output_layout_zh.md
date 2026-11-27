# 抓取与开门的统一输出目录

唯一默认定义为 `gr00t/rl/data_collection/output_layout.py`。正式入口 `scripts/run_auto_open.sh`、Python 执行入口和 `batch_workflow` 批量调度器均调用它，不再要求执行者自行拼接输出路径。

```text
<代码仓库>/datasets/
  auto_open/                         # 开门任务
  pick/                              # 外部／筐内抓取和取放任务
    canonical/<批次名>/              # 无相机闭环原始记录
    debug/<批次名>/                  # 已完成的调试记录
    work/<批次名>/                   # 工作流中间产物、重放、DAgger
    releases/<批次名>/               # 验收后的正式相机数据

<任一批次根目录>/
  shards/episode-seed<N>/            # 共享 episode、状态、规划、资产引用
  logs/rank<N>-control/              # 各 worker 控制日志和逐 seed 诊断
```

四种阶段目录同时适用于 `auto_open` 和 `pick`。批次名含任务身份、seed 范围、场景／开门方向、阶段及北京时间（精确到微秒）。不连续 seed 选择加入其集合的稳定摘要，完整 seed 仍由调度记录保存；不把不同选择混为同一范围。目录解析不依赖运行时工作目录，不创建文件或启动仿真。

Python 执行入口省略 `--output_dir`、批量调度器省略 `--root` 时，使用上述默认值。多卡只由父调度器解析一次目录，然后将同一个显式根目录传给所有 rank。已有的显式路径参数继续有效，内部仍固定为 `shards/` 和 `logs/`。

正式 Shell 入口的 canonical、debug、工作目录和 release 路径也由此模块生成；debug 和相机 release 仍先写工作目录，通过现有验收后发布。历史输出目录不搬迁，恢复流程和网页保留旧目录兼容。

新增实验脚本需要查询路径时，直接调用共享接口，不在实验管理脚本中另造 `output`、`push_data` 等默认值：

```bash
python -m gr00t.rl.data_collection.output_layout \
  --task door --scene vlnverse --motion pull --phase canonical --seeds 0 1 2
```

Python 调用使用 `default_output_root(task=..., scene=..., motion=..., seeds=..., phase=...)`。正式入口启动每个阶段时会打印最终路径。冻结源码的实验应在父调度器中解析输出路径后，通过已有显式参数传给冻结 worker，避免向只读源码目录写数据。

网页和权限维护共用同一个目录发现模块，自动扫描仓库数据目录及维护的实验根目录。只要 episode 完成并有合法 manifest，就能在下一次目录刷新中出现；未写完的记录等待后续刷新，0 帧失败记录展示状态而不提供回放。
