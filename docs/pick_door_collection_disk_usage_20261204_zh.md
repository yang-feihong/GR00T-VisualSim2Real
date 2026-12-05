# 抓取与开门采集磁盘占用盘点

> 后续更新：11月15日及以前的实验批次现已按用户要求删除；此页数字为当时快照。详见[旧批次清理记录](pick_door_prune_through_20261115_20261204_zh.md)。

> 后续更新：本页是清理前的占用快照。现已统一清理389处任务缓存，回收约472.65 GiB；详见[清理记录](pick_door_cache_cleanup_20261204_zh.md)。下方原始统计保留用于追溯。

统计时间：2026年12月4日14:49左右。只盘点本地抓取、取放、开门采集相关目录及其运行依赖，不分析其他任务。当前任务数据持续写入，数字为扫描时快照。

本任务相关目录按硬链接去重后，data1 占 **525.55 GiB**，data2 占 **2212.01 GiB（2.16 TiB）**。最明确的异常是 data2 监控程序遗留约 **713.57 GiB 临时下载文件**，并且仍在产生。其余大头包括正式采集数据、历史实验、多版本缓存和场景资产。本次没有删除文件、停止监控或修改运行代码。

## 磁盘现状与统计口径

| 数据盘 | 总容量 | 已用 | 普通用户可用 | 使用率 |
|---|---:|---:|---:|---:|
| /mnt/data1 | 6.93 TiB | 6.57 TiB | 7.43 GiB | 100% |
| /mnt/data2 | 6.93 TiB | 6.56 TiB | 25.97 GiB | 100% |

本任务占用只解释两块盘的一部分，其余内容按要求未展开。统计使用文件实际分配的磁盘块，按设备号和 inode 去重，不跟随符号链接、不跨文件系统，读取错误为0。目录内硬链接不会重复计费；跨统计组共享的硬链接块为 **0.208 GiB**，已在总计中去重，未发现已扫描硬链接文件还存在未覆盖的链接。因此表内单目录数值不能直接相加作去重总计。删除一个父目录和其中子目录也不能累计释放量。

Docker 引擎本身位于系统盘 `/var/lib/docker`，不计入这两个数据盘；下文的镜像导出文件和解包副本确实存放在 data1。

## data1 主要占用

以下相对路径均以 `/mnt/data1/yangfeihong/docker/doorman_docker_package/` 为根。

| 目录 | 占用 GiB | 内容和判断 |
|---|---:|---|
| GR00T-VisualSim2Real/datasets/auto_open | 238.88 | 开门采集数据；其中 canonical 227.14 GiB，不能按临时文件清理 |
| cache | 143.72 | 仿真运行缓存；kit/DerivedDataCache 96.74 GiB，kit/Kit 14.41 GiB，home/ov 27.55 GiB |
| doorman_train | 67.14 | 镜像部署导出物：解包 rootfs 44.44 GiB，以及压缩包约22.70 GiB；不是采集结果 |
| GR00T-VisualSim2Real/artifacts | 33.94 | 实验产物，需按具体用途复核后清理 |
| operations | 12.99 | 工具及其运行产物 |
| GR00T-VisualSim2Real/.git | 10.99 | Git 对象和历史，不能当作采集缓存删除 |
| GR00T-VisualSim2Real/datasets/pick | 10.80 | 抓取数据；canonical 9.05 GiB，.cache 1.74 GiB |
| experiments | 4.65 | 本地开门实验 |

另有 `/mnt/data1/yangfeihong/operations_runtime` 0.62 GiB。data1 主要是 **249.67 GiB 采集数据 + 143.72 GiB 仿真缓存 + 67.14 GiB 镜像导出物**，这三项共460.53 GiB。

## data2 主要占用

以下相对路径以 `/mnt/data2/yangfeihong/` 为根。

| 目录 | 占用 GiB | 内容和判断 |
|---|---:|---|
| auto_open_sandboxes | 1622.11 | 抓取和开门历史实验、源码快照、缓存、分析中间数据，以及异常监控临时文件 |
| vlnverse_scenes | 489.69 | 场景、门和抓取物资产；door_assets 158.50 GiB，pick_assets 22.91 GiB，其余场景约308.28 GiB |
| auto_open_experiment_archive | 57.50 | 两组11月13日 seed0–199 canonical 历史实验，需保留结果或确认备份 |
| dependency_upload_20261119 | 15.71 | 依赖打包和上传产物 |
| auto_open_experiments | 6.52 | 开门实验；含与其他组共享的硬链接，不能直接与上表累计 |

`auto_open_sandboxes` 中的大目录如下；这些行是其子目录，不能再与父目录累计。

| 实验目录 | 占用 GiB | 主要内容 |
|---|---:|---|
| vlnverse_official8_20261129 | 718.28 | 约713.57 GiB 为遗留监控下载临时文件，真正实验和其他文件只占很小部分 |
| insert_grasp_joint_20261114 | 427.20 | 多版本实验、缓存归档、分析中间数据，详见下文 |
| handle_escape_survey_20261117 | 94.23 | remaining_forms650 子目录67.34 GiB，其中 push_gpu0_data 65.46 GiB |
| structured_support_semantics_all262_uniform50cm_20261126 | 68.82 | 全262场景语义区域批处理产物 |
| approach_coupled_20261113 | 58.61 | 历史靠近实验 |
| doorman_regression_reaudit_20261121T212454 | 54.03 | 历史开门复核实验 |
| pick_local200_20261120T115539 | 15.70 | 历史抓取实验 |
| pick_only_regression100_20261204T110447 | 13.21 | 当日抓取初始化与回归诊断 |
| pick_only_regression100_20261124T115835 | 10.52 | 11月24日抓取回归实验 |
| pick_place_local200_20261123T225900 | 10.28 | 历史取放实验 |
| pick_canonical200_wholebody4_20261119T120053 | 8.58 | 历史抓取实验 |

### 异常监控临时文件为什么会堆积

路径：`/mnt/data2/yangfeihong/auto_open_sandboxes/vlnverse_official8_20261129/monitor_snapshot.*.tmp`。

单独抽样统计时共 **1192个文件、766195351552字节实际占用，即713.57 GiB**。最早残留从12月1日开始，12月4日仍有新文件。文件以下载进程编号命名，每份约数百 MiB，属于远程采集监控 JSON 下载副本，不是轨迹或视频。

代码链路：

1. [monitor_local.py 第5行](/mnt/data2/yangfeihong/auto_open_sandboxes/vlnverse_official8_20261129/monitor_local.py:5) 每轮启动更新脚本，设置90秒总超时，之后等待60秒继续。
2. [update_local.py 第6至12行](/mnt/data2/yangfeihong/auto_open_sandboxes/vlnverse_official8_20261129/update_local.py:6) 将 scp 下载写入不同的 `.tmp` 文件。scp 自身没有传输总超时，下载后才解析和替换正式快照，最后由 Python 的 finally 删除临时文件。
3. 外层超时会直接杀死更新 Python 进程，使 finally 来不及清理；其 scp 子进程还可能继续下载。现场观测到仍在写入临时文件的 scp，以及持续运行的监控 PID 1387161。

所以单纯删旧文件不能阻止复发。应先修正监控下载的超时和子进程清理，再清理已经退出的下载进程遗留文件。监控问题可在本地处理，但本次仅盘点，未执行修改。

### 427 GiB 历史实验目录里是什么

`insert_grasp_joint_20261114` 不是一份小型源码快照，包含多代完整运行产物：

| 子目录 | 占用 GiB |
|---|---:|
| versions | 240.69 |
| host_cache_archive_20261115 | 71.16 |
| analysis | 28.76 |
| closedloop400_full_20261116T171258 | 24.89 |
| closedloop400_full_20261116T165035 | 23.89 |
| closedloop400_full_20261116T164247 | 18.69 |

其中缓存归档几乎全部是 `pick_six_items_cache`；上述三轮 closedloop 的 cache 分别约23.12、23.12、17.93 GiB。`analysis/batch400_push_0_states` 单独约20.06 GiB。历史多版本、完整缓存和状态分析文件长期积累，是这一目录达到427 GiB的主要原因；不能把整个 versions 直接解释成代码文件，也不能据目录名认定全部可删。

## 清理优先级

1. **最高优先：异常监控下载残留约714 GiB。** 内容已确认为重复监控临时文件。先解决持续产生问题、区分仍在写入的文件，再回收失效下载残留。这批文件的空间不是被其他实验的硬链接占住。
2. **复核仿真缓存和历史实验缓存。** data1 的143.72 GiB缓存、data2上述71.16 GiB归档缓存和多轮运行缓存是重点。缓存可重建不等于能在任务使用中直接删除，应先核对挂载和活跃进程。
3. **复核 data1 的67.14 GiB镜像导出与解包副本。** 确认仍保留可部署的镜像和依赖，再判断哪些副本不必长期同时保存。
4. **历史实验按批归档。** 优先复核427.20、94.23、68.82、58.61、54.03 GiB这些目录，保留正式数据、实验报告和必要复现信息，再确定中间结果的处置范围。

正式 canonical 数据、场景资产、门资产、抓取物体资产和Git历史，不列入直接清理项。上述清理建议不是已经释放的空间，各项涉及父子目录或缓存子集时不能相加。

## 原始明细

- [逐组占用 TSV](/tmp/pick_door_disk_audit_20261204/groups.tsv)：所有扫描组的目录占用和仅该组持有的空间。
- [完整去重统计 JSON](/tmp/pick_door_disk_audit_20261204/inventory.json)：扫描根、实际字节、硬链接、最大文件、符号链接样本和错误清单。
- [监控临时文件统计](/tmp/pick_door_disk_audit_20261204/monitor_tmp_sizes.json)。

原始明细放在工作区外的 `/tmp`；本报告进入 docs，未生成图片或其他大型文件。
