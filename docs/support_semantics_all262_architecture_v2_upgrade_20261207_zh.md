# 262场景六类支撑语义统一升级与外部盘同步

> 窗台识别口径及结果已被[后续窗内侧定位修复](window_sill_interior_all262_fix_20261207_zh.md)替代。本文保留版本统一过程的历史记录；当前窗台结果以新报告和新发布资产为准。

日期：2026-12-07。

## 已完成

先在本地完成262/262场景离线发布和独立验收，再同步外部NFS数据盘。两边均为 `structured_support_semantics_architecture_v2`；旧的260个pilot_v1和2个architecture_v2混用状态已消除。采集读取端不再运行时生成另外三类区域。

| 项目 | 本地 | 外部盘 |
|---|---|---|
| 根目录 | `/mnt/data2/yangfeihong/vlnverse_scenes` | `/mnt/data-b2/vlnverse_scenes` |
| 正式资产位置 | 每场景的 `support_semantics/` | 每场景的 `support_semantics/` |
| 统一发布场景数 | 262/262 | 262/262 |
| 六类声明与版本 | 全部通过 | 与本地逐文件一致 |
| 发布标识 | `support_semantics_upgrade_20261207` | 相同 |

外部目录已确认是真实NFS挂载：`172.23.64.33:/mnt/Default/b2-data`，没有误写到未挂载的本地目录。

## 发布内容

| 采样类别 | 关系名 | 有非空区域的场景数 | 区域数 |
|---|---|---:|---:|
| 家具上 | `on` | 262 | 4416 |
| 家具旁 | `beside_floor` | 260 | 5251 |
| 窗台 | `windowsill_on` | 214 | 755 |
| 墙边 | `beside_wall_floor` | 260 | 9924 |
| 墙角 | `corner_floor` | 260 | 4379 |
| 门旁 | `beside_door_floor` | 255 | 2128 |

总计 **26,853个语义区域**。六类统一声明不等于每个场景都必须有六类非空区域；没有合格物理支撑面或可靠房间关联的类别不补造区域。

原有家具上、家具旁、门旁三类共 **11,795个区域**的ID和采样格逐一验证保留。窗台、墙边、墙角使用同一份离线算法重新生成，沿用50厘米邻近规则和既有房间绑定。存在的房间关联或无支撑问题保存在各场景 `architecture_issues.json`，未转为跨房间或无语义地面回退。

本次复用与当前USD指纹一致的物理支撑缓存，未修改场景USD、碰撞体或门资产。外部每个场景的USD也在写入前核对了与本地相同的SHA256，避免把新版语义附到另一版本场景上。

## 0202与0003

| 场景 | 家具上 | 家具旁 | 门旁 | 窗台 | 墙边 | 墙角 |
|---|---:|---:|---:|---:|---:|---:|
| kujiale_0202 | 16 | 21 | 11 | 1 | 47 | 22 |
| kujiale_0003 | 25 | 25 | 17 | 10 | 61 | 25 |

0003也按统一算法重新发布了新增三类，所以新增区域数量可以和旧示例不同；原三类的采样格保持不变。

## 代码与验收

- 新增 [`support_semantics_publication.py`](../gr00t/rl/scene/support_semantics_publication.py)：批量离线生成、保存规则/区域/房间信息、验证并逐场景切换正式目录，保留回滚目录和发布收据。
- 修改 [`semantic_assets.py`](../gr00t/rl/pick/semantic_assets.py)：只读取正式六类发布资产，校验版本、类别声明和源场景指纹；旧版本明确要求离线升级，原运行时生成和派生缓存分支已删除。
- 新增 [`test_support_semantics_publication.py`](../gr00t/rl/tests/test_support_semantics_publication.py)：检查原区域保留、重复执行、旧版本拒绝、源场景变化拒绝，以及运行时不再生成区域。
- 16项发布、采样与建筑区域测试通过，语法与差异格式检查通过。
- 独立调用正式采集加载器读取本地262场景，检查全部区域文件、格索引、有效高度、房间ID、六类声明和原三类保留，262/262通过。

外部同步先写临时目录，完成文件列表、长度和SHA256校验后才切换该场景的正式 `support_semantics` 目录，未将复制中的半成品直接发布。

外部逐文件核验共 **29,473个文件、6.00 GiB内容**，262/262场景与本地完全一致，错误0。此大小为被核验的资产内容总量，包含复用的未变文件，不是新增传输量。

本地及外部盘旧版备份分别位于各自资产根目录的 `.support_semantics_backups/support_semantics_upgrade_20261207/`；新采集读取的是各场景正式目录，不读取这些备份。没有提交或推送工作区代码。

## 复现及记录

在采集镜像的Python环境中，离线发布入口为：

```bash
python -m gr00t.rl.scene.support_semantics_publication   --root /datasets/vlnverse_scenes   --release /job   --release-id support_semantics_upgrade_20261207   --workers 8
```

执行脚本、发布收据、完整统计、校验日志和代码快照保存在 [support_semantics_upgrade_20261207](/mnt/data2/yangfeihong/collection_maintenance_records/support_semantics_upgrade_20261207)。

[发布统计](/mnt/data2/yangfeihong/collection_maintenance_records/support_semantics_upgrade_20261207/result.json) · [本地加载验收](/mnt/data2/yangfeihong/collection_maintenance_records/support_semantics_upgrade_20261207/local_validation.json) · [外部逐文件验收](/mnt/data2/yangfeihong/collection_maintenance_records/support_semantics_upgrade_20261207/external_validation.json) · [外部每场景文件清单与SHA256](/mnt/data2/yangfeihong/collection_maintenance_records/support_semantics_upgrade_20261207/external_manifests) · [测试日志](/mnt/data2/yangfeihong/collection_maintenance_records/support_semantics_upgrade_20261207/final_tests.log) · [代码指纹](/mnt/data2/yangfeihong/collection_maintenance_records/support_semantics_upgrade_20261207/source_sha256.json)
