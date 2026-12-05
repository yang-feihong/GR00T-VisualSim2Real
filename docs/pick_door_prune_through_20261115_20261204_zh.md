# 11月15日及以前实验记录清理

执行日期：2026年12月4日。按用户要求，不再保留11月15日及以前的抓取与开门实验批次，包括实验数据、冻结版本、报告、日志、诊断和迁移暂存副本。

沿用此前逐日统计的批次口径：目录名称中的日期代表整批实验。例如11月14日批次内部后续补跑记录随整批删除。无日期的已确认实验记录，使用记录目录或文件的最后修改日期；日期依据逐项保存在计划中。

未删除代码仓库、Git历史、维护中的场景/门/抓取物资产、部署镜像归档。11月16日及之后的实验批次保留。仓库中的受版本管理文档不属于本次数据目录删除范围。

| 数据盘 | 删除文件可回收占用 GiB | 实测可用空间净增 GiB |
|---|---:|---:|
| /mnt/data2 | 419.17 | 419.40 |
| /mnt/data1 | 243.18 | 245.26 |

共删除523处目录或文件，失败0处。净增与文件块估计的差异包含目录块释放及其他进程持续写入。没有保留被删除实验内容的归档副本，仅保存删除清单便于核对。

- [逐项删除清单与日期依据](/mnt/data2/yangfeihong/collection_maintenance_records/prune_experiments_through_20261115/plan.json)。
- [实际删除日志](/mnt/data2/yangfeihong/collection_maintenance_records/prune_experiments_through_20261115/journal.jsonl)。
- [执行结果和磁盘快照](/mnt/data2/yangfeihong/collection_maintenance_records/prune_experiments_through_20261115/result.json)。

先暂停data1到data2的迁移，删除两盘及已复制部分的旧批次，再恢复迁移剩余数据。
