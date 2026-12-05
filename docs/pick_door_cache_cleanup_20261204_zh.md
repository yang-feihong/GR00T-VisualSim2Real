# 抓取与开门采集缓存清理记录

> 后续更新：11月15日及以前的实验批次现已按用户要求删除；此页数字为当时快照。详见[旧批次清理记录](pick_door_prune_through_20261115_20261204_zh.md)。

完成时间：2026-12-04 15:20。范围是此前盘点识别的全部抓取、取放、开门采集相关目录，同时覆盖data1和data2，不限于11月14日、17日、21日、26日。

统一标准：保留实现过程必要的源码版本、实验报告、计划与清单、轨迹结果、诊断快照、最终交付和资产；删除已确认可重建的仿真派生缓存、几何查询缓存、纹理与编译缓存、包下载和测试缓存。未将“目录名叫cache”直接视为整目录可删。

## 回收结果

| 数据盘 | 已删除缓存文件占用 GiB | 清理前后可用空间净增 GiB | 清理后可用 GiB |
|---|---:|---:|---:|
| /mnt/data1 | 156.13 | 156.15 | 163.58 |
| /mnt/data2 | 316.51 | 315.01 | 1055.35 |

清理389处目录，涉及69637个文件，删除失败0。按设备和inode去重，可回收文件块合计472.65 GiB，无所选目录之外的硬链接持有这些文件。目录本身占用不计入该文件块数。任务持续写入会使磁盘可用空间净增小于删除量。

## 主要清理项

| 范围 | 已删除文件占用 GiB |
|---|---:|
| `insert_grasp_joint_20261114` | 173.84 |
| `data1全部任务目录` | 156.13 |
| `handle_escape_survey_20261117` | 83.15 |
| `structured_support_semantics_all262_uniform50cm_20261126` | 48.97 |
| `vlnverse_pushpull200_gpu01_20261124T114847` | 4.74 |
| `pick_shared_attempt_20261115` | 2.11 |
| `pick_only_regression100_20261204T110300` | 2.04 |
| `pick_place_same50_20261124T130322` | 0.71 |
| `pick_only_regression100_20261204T111226` | 0.38 |
| `pick_memory_cause_20261124T103742` | 0.28 |

data1 包括包目录下kit派生缓存、Omniverse客户端和纹理缓存，以及数据集和历史快照内的可重建几何缓存。保留缓存根目录中Dockerfile、日志和未确认用途的其他内容。data2覆盖所有已识别的实验目录，包括历史版本内部的缓存。

## 11月26日交付核对

运行用语义索引已经发布到 `/mnt/data2/yangfeihong/vlnverse_scenes/<场景>/support_semantics`，262个场景均存在。它们与11月26日原始索引已有差异，发布记录包含后续几何更新。资产区未发现这262份PDF副本。

因此没有删除整个 `structured_support_semantics_all262_uniform50cm_20261126`：仅删除48.97 GiB的batch_cache，保留约19.80 GiB的results、生成脚本、报告、规则、清单和验证记录。清理后按既有交付指纹核验1356个清单文件、262份最终PDF，全部SHA256匹配；已发布262场景索引仍齐全。实验目录中的PDF目前仍是报告链接指向的交付文件，不能当作已有独立副本的处理垃圾。

## 保留项与运行影响

执行前检查了宿主进程的打开文件、工作目录和内存映射，以及活跃容器明确挂载的缓存路径；选中目标未发现正在使用。没有停止进程或容器，没有修改采集代码。

碰撞查看器的cache目录正在挂载使用，且混有脚本和分析记录，整体保留。少量cache目录含诊断参考文件或用途未确认内容，保留这些内容，只删除其中明确的编译缓存；资产下载记录和torch目录也未按临时缓存处理。各版本的simulation_provenance.json、轨迹Parquet和诊断PT快照均保留。

本次没有修复远程监控脚本的超时清理问题；监控下载临时文件后续仍可能增长。

## 持久化追溯记录

完整记录已保存到数据区 [/mnt/data2/yangfeihong/collection_maintenance_records/cache_cleanup_20261204](/mnt/data2/yangfeihong/collection_maintenance_records/cache_cleanup_20261204)，不依赖/tmp长期保留：

- [清理前389处目录测量、硬链接去重与回收估计](/mnt/data2/yangfeihong/collection_maintenance_records/cache_cleanup_20261204/measured_plan.json)。
- [逐项删除日志](/mnt/data2/yangfeihong/collection_maintenance_records/cache_cleanup_20261204/deletion_journal.jsonl)。
- [保留项和执行计划](/mnt/data2/yangfeihong/collection_maintenance_records/cache_cleanup_20261204/plan.json)。
- [删除结果与磁盘前后快照](/mnt/data2/yangfeihong/collection_maintenance_records/cache_cleanup_20261204/result.json)。
- [交付物完整性核验](/mnt/data2/yangfeihong/collection_maintenance_records/cache_cleanup_20261204/delivery_verification.json)。
- [缓存候选盘点](/mnt/data2/yangfeihong/collection_maintenance_records/cache_cleanup_20261204/candidates.json)。

这些记录只包含清理与核验信息，不包含被删除的缓存内容。
