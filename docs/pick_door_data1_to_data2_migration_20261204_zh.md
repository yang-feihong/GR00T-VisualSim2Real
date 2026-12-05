# 抓取与开门采集数据迁移到data2

完成日期：2026年12月4日。先按要求删除11月15日及以前的实验批次，再将data1上剩余的相关采集数据、实验产物、运行记录和部署归档迁入 `/mnt/data2/yangfeihong/collection_data`。共迁移约 **111.48 GiB**。

源代码、两个Git仓库、源码内的机器人模型与材质依赖保留在data1，其他任务未迁移。维护中的场景、抓取物体和门资产原本就在data2，未改动。

## 新数据位置

| 内容 | data2路径 | 迁移文件与目录占用 GiB |
|---|---|---:|
| datasets | `/mnt/data2/yangfeihong/collection_data/datasets` | 30.581 |
| artifacts | `/mnt/data2/yangfeihong/collection_data/artifacts` | 0.171 |
| experiments | `/mnt/data2/yangfeihong/collection_data/experiments` | 0.000 |
| operations_runtime | `/mnt/data2/yangfeihong/collection_data/operations_runtime` | 0.000 |
| cache | `/mnt/data2/yangfeihong/collection_data/runtime/collision_viewer` | 12.990 |
| cache | `/mnt/data2/yangfeihong/collection_data/runtime/collector` | 0.438 |
| doorman_train | `/mnt/data2/yangfeihong/collection_data/deployment/doorman_train` | 67.144 |
| vlnverse_selected_1187_doors_260scenes_songti.pdf | `/mnt/data2/yangfeihong/collection_data/reports/vlnverse_selected_1187_doors_260scenes_songti.pdf` | 0.160 |

原位置无数据副本或软链接。内层仓库的datasets和artifacts仅保留两个空目录，供容器嵌套挂载使用；容器内逻辑路径仍为 `/workspace/GR00T-VisualSim2Real/datasets` 和artifacts，实际数据位于data2。其他原目录和门资产台账PDF原文件已移除。

## 后续写入与访问

本机默认采集路径已配置为 `/mnt/data2/yangfeihong/collection_data/datasets/{auto_open,pick}`，筐内和外部抓取的几何缓存也复用同一根目录。内层仓库本机配置 `.collection-storage.json` 被Git本地排除规则忽略；可通过 `GR00T_DATASETS_ROOT` 覆盖默认数据集目录。未配置的其他工作区保持原有默认行为。

开发容器run.sh和查看器Compose已更新为data2挂载；容器数据根可通过 `COLLECTION_DATA_ROOT` 配置。查看器已重新部署，沿用容器内逻辑路径以保持未删除记录的访问ID。更新了6份现有文档中的34个有效链接，指向迁移后的文件。

## 核验

- rsync传输校验及7组完整目录差异复核通过，检查大小、时间、权限、ACL、扩展属性、软链接和硬链接；无差异后才删除源文件。
- 门资产台账PDF迁移前后SHA256一致。
- 默认输出与采集契约相关24项测试通过；Shell语法与Compose配置检查通过。
- 删除源文件后再次验证：查看器健康接口200、迁入案例详情接口200，案例ID为bf28b2dc03c03500ff0a。
- 查看器目录接口共404个运行目录、23793条记录；本次迁入的82个目录、5187条记录可见。两个查看器服务均健康。
- 未重启或改动远程采集。

当前可用空间约为data1 520 GiB、data2 1342 GiB；其他任务和监控持续写入会改变数字。

## 持久化记录

- [迁移映射](/mnt/data2/yangfeihong/collection_maintenance_records/data1_to_data2_20261204/plan.json)。
- [目录复核结果](/mnt/data2/yangfeihong/collection_maintenance_records/data1_to_data2_20261204/verified.json)。
- [原位置移除日志](/mnt/data2/yangfeihong/collection_maintenance_records/data1_to_data2_20261204/source_removal_journal.jsonl)。
- [迁移结果与磁盘快照](/mnt/data2/yangfeihong/collection_maintenance_records/data1_to_data2_20261204/result.json)。
- [最终验证](/mnt/data2/yangfeihong/collection_maintenance_records/data1_to_data2_20261204/validation.json)。

相关记录：[旧批次删除](pick_door_prune_through_20261115_20261204_zh.md) · [清理迁移后的data2逐日占用](pick_door_data2_disk_usage_current_20261204_zh.md)。
