# 持物初始化交付：选定v3

按“交付目前成功率最高、同时保留多样性的一版”的要求，交付 **v3**。当前新版验证没有完成，不作为领取该版本的前置条件。本页是交付结论；全库验证目标尚未完成，不据此标成验收通过。

[源码与结果压缩包](/mnt/data/held_init_trial_20261208/releases/held_init_v3_best_full_library_20261209.tar.gz) · [版本说明](/mnt/data/held_init_trial_20261208/releases/held_init_v3_best_full_library_20261209/README_zh.md) · [23页嵌入多样性图集](/mnt/data/held_init_trial_20261208/releases/held_init_v3_best_full_library_20261209/full_diversity_gallery_zh.md)

| 项目 | 实测结果与范围 |
|---|---|
| 物体与首次请求 | 182物体，5460请求，完整全库记录 |
| 首次撤辅持稳 | 4727/5460，86.58% |
| 最多两次重新递入后累计持稳 | 5157/5460，94.45%；首次分母不变 |
| 两次后仍失败 | 303/5460，完整保留 |
| 多样性证据 | 182物体逐项记录、726个选定原尺寸实际末态，图像已嵌入 |
| 多样性限制 | 6个物体没有原尺寸首次成功末态；不能称每个物体都已合格 |

这里的成功是末50帧撤除辅助后、现有碰撞代理上的持续持稳，不等于整段递入过程或真实材料接触全部通过。已知过程嵌入、代理填平凹部等限制保留在包内证据中；没有修复资产，也没有删去困难物体。对称方向和纹理换面不虚计为抓法。

包内6份历史追踪Python源码逐一匹配v3记录哈希，压缩包内源码与独立目录再次逐一核对一致。它是沿用本地框架、依赖和资产的源码覆盖包，**不是完整历史仓库快照**。当前Git工作区仍是后续开发状态，未自动切回v3；使用该版本应以包内source/与版本说明为准。

压缩包SHA256：`4b89d62327b89a6969085688b4d741e73bbd1268239eef767aefffac93bd1b83`。

[包内容核对记录](/mnt/data/held_init_trial_20261208/full_library_20261208/v7_actor_stage_all/delivery_closeout_verification.json) · [6份源码的具体哈希与来源](/mnt/data/held_init_trial_20261208/releases/held_init_v3_best_full_library_20261209/SOURCE_MANIFEST.json)

## 当前未完成工作单列

截至 2026-12-09T16:32:09+08:00，后续v7已核验4736/5460次首次请求；原尺寸4004次已经齐全，182物体原尺寸代表末态/无成功记录均已查看。剩余尺寸变体、恢复请求和过程审阅尚未齐全。v7存在已确认的扶持点累计漂移控制缺口和零成功物体；这些结果不混入v3的成功率和多样性证据。

当前后台仍在执行原计划的全库验证；有界重递调度器等待首次请求及审计完整后才会启动，最多两次。该后台状态不改变本页的v3交付选择，也不代表v7批准。没有新增控制方案或逐物体抓法规则。

[持续更新的当前验证报告](held_initialization_all182_visual_report_20261209_zh.md) · [未完成条件清单](/mnt/data/held_init_trial_20261208/full_library_20261208/v7_actor_stage_all/requirements_ledger.json)
