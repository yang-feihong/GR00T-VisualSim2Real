# data2 抓取和开门实验按日期占用明细

> 后续更新：11月15日及以前的实验批次现已按用户要求删除；此页数字为当时快照。详见[旧批次清理记录](pick_door_prune_through_20261115_20261204_zh.md)。

> 后续更新：本页是清理前的占用快照。现已统一清理389处任务缓存，回收约472.65 GiB；详见[清理记录](pick_door_cache_cleanup_20261204_zh.md)。下方原始统计保留用于追溯。

统计时间：2026-12-04 15:00。实验目录实际分配空间合计 **994.09 GiB**，已按硬链接去重。监控仍在写入，数字为扫描快照。

按实验目录名中的日期归类，代表实验批次日期，不代表文件写入日期。旧批次内的后续补跑、缓存与分析产物仍归该批次。例如11月14日目录内部11月15日至16日的运行也归11月14日。本表包含实验结果、实验缓存、源码快照和诊断中间文件，不等同于正式发布数据量。

范围为 `/mnt/data2/yangfeihong/` 下的 `auto_open_sandboxes`、`auto_open_experiments`、`auto_open_experiment_archive` 和此前盘点识别的抓取实验根目录。**不含**资产目录 `vlnverse_scenes`（此前统计489.69 GiB）、依赖上传包 `dependency_upload_20261119`（15.71 GiB），以及其他任务。

归档 `auto_open_experiment_archive/canonical` 内两组实验均为11月13日；`auto_open_experiments/canonical` 与 `work` 内实验均为12月3日，按实际子目录日期归类。未能确定日期的根级文件和依赖目录单列。

跨目录硬链接按 inode 去重；一个文件若被多个日期引用，空间归入最早的实验日期，其他日期不再重复计费。无读取错误。

## 逐日汇总

| 实验批次日期 | 去重占用 GiB | 主要目录或内容 |
|---|---:|---|
| 2026-11-11 | 19.17 | `pick_place_400_repaired_20261111`（5.69）；`pick_search_repair_20261111`（3.68）；`pick_alignment_400_20261111`（2.59） |
| 2026-11-12 | 1.49 | `vlnverse_hdr_unification_20261112`（1.49） |
| 2026-11-13 | 116.11 | `auto_open_sandboxes/approach_coupled_20261113`（58.61）；`auto_open_experiment_archive/canonical`（57.50） |
| 2026-11-14 | 427.22 | `auto_open_sandboxes/insert_grasp_joint_20261114`（427.20）；`axial_acceleration_intermediates_20261114`（0.01） |
| 2026-11-15 | 9.72 | `auto_open_sandboxes/pick_shared_attempt_20261115`（5.36）；`auto_open_sandboxes/pick_closedloop400_current_20261115`（3.85）；`auto_open_sandboxes/pick_spawn_clearance_20261115`（0.46） |
| 2026-11-16 | 17.58 | `auto_open_sandboxes/pick_closedloop400_current_20261116T182444`（5.00）；`auto_open_sandboxes/pick_closedloop400_candidate_20261116T223658`（3.48）；`auto_open_sandboxes/pick_external200_current_20261116T113748`（2.46） |
| 2026-11-17 | 95.94 | `auto_open_sandboxes/handle_escape_survey_20261117`（94.23）；`auto_open_sandboxes/pick_canonical200_wholebody2_20261117T233301`（1.44）；`auto_open_sandboxes/wholebody12_pick_d26a952_20261117`（0.25） |
| 2026-11-18 | 18.88 | `auto_open_sandboxes/closedloop400_current_20261118T104415`（6.63）；`auto_open_sandboxes/wholebody5_migration_collision_20261118`（3.59）；`auto_open_sandboxes/doorman_closedloop400_joint_grasp_20261118T222106`（2.04） |
| 2026-11-19 | 15.58 | `auto_open_sandboxes/pick_canonical200_wholebody4_20261119T120053`（8.58）；`auto_open_sandboxes/pregrasp_systematic_20261119`（4.36）；`auto_open_sandboxes/doorman_closedloop400_sixfix_20261119T220944`（1.50） |
| 2026-11-20 | 36.31 | `auto_open_sandboxes/pick_local200_20261120T115539`（15.70）；`auto_open_sandboxes/doorman_closedloop400_meshgap_20261120T193028`（3.92）；`auto_open_sandboxes/doorman_closedloop400_sixfix_20261120T040905`（3.24） |
| 2026-11-21 | 57.70 | `auto_open_sandboxes/doorman_regression_reaudit_20261121T212454`（54.03）；`auto_open_sandboxes/doorman_closedloop400_continuity_wall_20261121T102555`（3.60）；`auto_open_sandboxes/pick_multihost_20261121`（0.06） |
| 2026-11-23 | 11.47 | `auto_open_sandboxes/pick_place_local200_20261123T225900`（10.28）；`auto_open_sandboxes/pick_takeover_20261123`（1.19） |
| 2026-11-24 | 40.18 | `auto_open_sandboxes/pick_only_regression100_20261124T115835`（10.52）；`auto_open_sandboxes/basket_place_rerun100_20261124T101334`（6.61）；`auto_open_sandboxes/vlnverse_init_joint_budget_20261124T130633`（5.96） |
| 2026-11-25 | 2.67 | `auto_open_sandboxes/full300_four_gpu_20261125`（1.81）；`auto_open_sandboxes/grasp_insert_opt_20261125T230841`（0.46）；`auto_open_sandboxes/retract_cost_opt_20261125`（0.25） |
| 2026-11-26 | 74.65 | `auto_open_sandboxes/structured_support_semantics_all262_uniform50cm_20261126`（68.82）；`auto_open_sandboxes/full300_four_gpu_20261126T211641`（2.25）；`auto_open_sandboxes/base_route_opt_20261126T094519`（1.85） |
| 2026-11-27 | 0.74 | `auto_open_sandboxes/grasp_outer_intent_opt_20261127`（0.22）；`auto_open_sandboxes/af_guided_retract_20261127`（0.21）；`auto_open_sandboxes/structured_support_architecture_examples_20261127`（0.15） |
| 2026-11-29 | 6.02 | `auto_open_sandboxes/vlnverse_official8_20261129`（5.76）；`auto_open_sandboxes/traversal_failure_audit_20261129`（0.24）；`auto_open_sandboxes/gap_acceleration_research_20261129T120333`（0.02） |
| 2026-11-30 | 6.13 | `auto_open_sandboxes/mesh_simplification_1mm_20261130`（4.01）；`auto_open_sandboxes/ee_red_region_opt_20261130`（1.92）；`auto_open_sandboxes/grasp_failures_static_fix_replay_20261130`（0.17） |
| 2026-12-02 | 0.01 | `auto_open_sandboxes/insertion_candidate_bank_20261202T203224`（0.01）；`auto_open_sandboxes/seed37_insertion_solution_20261202T200136`（0.00）；`auto_open_sandboxes/stow_handoff_audit_20261202`（0.00） |
| 2026-12-03 | 13.22 | `auto_open_sandboxes/handle_orientation_follow_20261203`（5.84）；`auto_open_experiments/canonical`（5.62）；`auto_open_experiments/work`（0.91） |
| 2026-12-04 | 22.42 | `auto_open_sandboxes/pick_only_regression100_20261204T110447`（13.21）；`auto_open_sandboxes/pick_only_regression100_20261204T110300`（5.07）；`auto_open_sandboxes/pick_init_category_wide_20261204T125536`（1.75） |
| 未标日期 | 0.86 | `auto_open_sandboxes`（0.67）；`auto_open_sandboxes/semantic_sampling_test_deps`（0.19）；`auto_open_experiments`（0.00） |
| **合计** | **994.09** | 硬链接去重后 |

11月29日汇总已反映本次临时文件清理；监控代码尚未修复，新下载临时文件仍可能出现。

## 四个大目录的原因核查

以下针对各日期最大的目录，并非当天所有目录之和。统计来自目录层级拆分和实际文件类型，未删除文件。

| 批次与主目录 | 主目录 GiB | 主要原因 |
|---|---:|---|
| 11月14日 insert_grasp_joint | 427.20 | 多版本完整实验累计，同时单条元数据和缓存过大 |
| 11月17日 handle_escape_survey | 94.23 | 单轮实验的仿真派生缓存占主导 |
| 11月21日 doorman_regression_reaudit | 54.03 | 多轮候选版本实验和轨迹累计 |
| 11月26日 structured_support_semantics_all262 | 68.82 | 全262场景的几何缓存与语义PDF台账 |

### 11月14日 多版本与保存内容膨胀同时存在

`versions` 有23个子目录，占240.69 GiB，不只是代码副本，其中保存了实验数据。v9单独32.45 GiB，v18为29.09 GiB，多份版本各自达到约25至32 GiB。另有71.16 GiB的缓存归档；三轮完整运行合计67.47 GiB，其中缓存分别23.12、23.12、17.93 GiB；analysis为28.76 GiB。

还有一个具体的大文件问题：整个目录的JSON合计211.09 GiB。v9内部JSON占32.06 GiB；实查多个seed的 `meta/simulation_provenance.json`，单个约0.931 GiB。这意味着很大一部分空间不是轨迹或视频，而是每条episode保存的仿真溯源元数据。元数据内部哪个字段导致膨胀尚未进一步解析，但已能确认：不能把这427 GiB解释成单纯做了更多有效采集。

### 11月17日 单轮派生缓存异常大

`remaining_forms650_20261118T023522` 为67.34 GiB，其中 `push_gpu0_data/.cache` 就占64.81 GiB。最大文件集中在 `.cache/derived_data/batch-*/gpu0/largecachedata_*`，单个约2 GiB。这一份缓存占整个94.23 GiB目录约69%。相同运行的四路canonical目录各约0.56至0.67 GiB，明显不是正式轨迹数据撑大了目录。其他筛查与复验批次也有累计，但主因是这份仿真派生缓存。

### 11月21日 多轮实验累计

目录内有25个以 `full400` 开头的实验目录，以及62个 `source_candidate*` 源码目录；名称代表保留的运行目录数，不保证每轮都完成400条。较大的实验目录多数约2至3 GiB，最大的candidate5为4.22 GiB，其中一个超时诊断快照 `pull_timeout_rank0_snapshot.pt` 为1.73 GiB。

按文件类型，整个目录Parquet轨迹占33.40 GiB，JSON为6.29 GiB，NPZ为6.20 GiB，PT为3.61 GiB。这里的主因是反复候选版本对照、复跑和诊断的结果保留，轨迹为最大项，不是单个实验具有几十GiB缓存。

### 11月26日 场景批处理规模与几何缓存

这不是抓取或开门的seed采集实验，而是此前要求的262场景语义支撑区域批处理。`batch_cache/scene_geometry` 为48.97 GiB，`results` 为19.80 GiB。整个目录PDF占13.17 GiB，JSON为5.95 GiB，NPZ为49.40 GiB；这两套分类相互重叠，不能相加。

所以主要是为全场景保存了几何查询缓存和逐语义分页的矢量PDF交付物。几何缓存约占71%，不是重复跑了大量取放实验，也不是视频占用。

原始拆分：[四目录层级占用 TSV](/tmp/pick_door_disk_dates_20261204/four_large_du.tsv)、[各目录最大文件](/tmp/pick_door_disk_dates_20261204/four_large_files.json)。

## 每个日期的完整目录清单

下列是各目录独立计算的实际占用，目录内硬链接已去重；目录之间共享的文件可能在多个行出现，**这些明细行不要直接相加**。上面的逐日汇总和总计已对这些共享文件统一去重。所有路径相对于 `/mnt/data2/yangfeihong/`。

### 2026-11-11

| 目录 | 独立占用 GiB |
|---|---:|
| `pick_place_400_repaired_20261111` | 5.688 |
| `pick_search_repair_20261111` | 3.682 |
| `pick_alignment_400_20261111` | 2.589 |
| `pick_search_sampling_v3_20261111` | 2.421 |
| `pick_repeatability_20261111` | 2.315 |
| `pick_place_400_current_20261111` | 2.019 |
| `pick_place_planning_repair_20261111` | 0.450 |
| `pick_alignment_remaining_11_20261111` | 0.007 |
| `pick_basket_support_semantics_20261111` | 0.000 |
| `pick_place_height_floor_20261111` | 0.000 |

### 2026-11-12

| 目录 | 独立占用 GiB |
|---|---:|
| `vlnverse_hdr_unification_20261112` | 1.493 |

### 2026-11-13

| 目录 | 独立占用 GiB |
|---|---:|
| `auto_open_sandboxes/approach_coupled_20261113` | 58.610 |
| `auto_open_experiment_archive/canonical` | 57.503 |

### 2026-11-14

| 目录 | 独立占用 GiB |
|---|---:|
| `auto_open_sandboxes/insert_grasp_joint_20261114` | 427.203 |
| `axial_acceleration_intermediates_20261114` | 0.014 |

### 2026-11-15

| 目录 | 独立占用 GiB |
|---|---:|
| `auto_open_sandboxes/pick_shared_attempt_20261115` | 5.363 |
| `auto_open_sandboxes/pick_closedloop400_current_20261115` | 3.848 |
| `auto_open_sandboxes/pick_spawn_clearance_20261115` | 0.462 |
| `auto_open_sandboxes/pick_insertion_stability_20261115` | 0.042 |

### 2026-11-16

| 目录 | 独立占用 GiB |
|---|---:|
| `auto_open_sandboxes/pick_closedloop400_current_20261116T182444` | 4.996 |
| `auto_open_sandboxes/pick_closedloop400_candidate_20261116T223658` | 3.485 |
| `auto_open_sandboxes/pick_external200_current_20261116T113748` | 2.464 |
| `auto_open_sandboxes/pick_ee_ab_offline_20261116` | 2.292 |
| `auto_open_sandboxes/pick_closedloop400_repaired_20261116T204653` | 2.273 |
| `auto_open_sandboxes/pick_closedloop400_current_20261116T180703` | 1.002 |
| `auto_open_sandboxes/pick_closedloop400_current_20261116T175234` | 1.001 |
| `auto_open_sandboxes/precision_unification_20261116` | 0.062 |
| `auto_open_sandboxes/pick_precision_audit_20261116` | 0.000 |
| `auto_open_sandboxes/pick_drop_wait_20261116` | 0.000 |

### 2026-11-17

| 目录 | 独立占用 GiB |
|---|---:|
| `auto_open_sandboxes/handle_escape_survey_20261117` | 94.226 |
| `auto_open_sandboxes/pick_canonical200_wholebody2_20261117T233301` | 1.442 |
| `auto_open_sandboxes/wholebody12_pick_d26a952_20261117` | 0.250 |
| `auto_open_sandboxes/pick_alignment_closing_20261117` | 0.016 |
| `auto_open_sandboxes/basket_rim_340005_20261117` | 0.008 |
| `auto_open_sandboxes/wholebody5_pick_d26a952_20261117` | 0.002 |
| `auto_open_sandboxes/basket_physics_fix_20261117` | 0.000 |

### 2026-11-18

| 目录 | 独立占用 GiB |
|---|---:|
| `auto_open_sandboxes/closedloop400_current_20261118T104415` | 6.630 |
| `auto_open_sandboxes/wholebody5_migration_collision_20261118` | 3.586 |
| `auto_open_sandboxes/doorman_closedloop400_joint_grasp_20261118T222106` | 2.040 |
| `auto_open_sandboxes/doorman_closedloop400_current_20261118T162815` | 1.836 |
| `auto_open_sandboxes/pick_canonical200_wholebody2_20261118T162706` | 1.446 |
| `auto_open_sandboxes/pick_canonical200_wholebody2_20261118T200720` | 1.376 |
| `auto_open_sandboxes/pick_canonical200_wholebody2_20261118T184420` | 1.364 |
| `auto_open_sandboxes/pick_canonical200_wholebody2_20261118T181836` | 0.356 |
| `auto_open_sandboxes/pick_official_wholebody2_20261118T073026` | 0.126 |
| `auto_open_sandboxes/pick_official_pair_20261118T222200` | 0.053 |
| `auto_open_sandboxes/approach1187_obstacle_split_20261118` | 0.036 |
| `auto_open_sandboxes/pull_gap_station_region_20261118` | 0.025 |
| `auto_open_sandboxes/pull_gap_station_audit_20261118` | 0.007 |
| `auto_open_sandboxes/furniture_removal_contents_audit_20261118` | 0.001 |
| `auto_open_sandboxes/pick_side_clearance_band_20261118` | 0.000 |
| `auto_open_sandboxes/retract_search_reuse_20261118` | 0.000 |

### 2026-11-19

| 目录 | 独立占用 GiB |
|---|---:|
| `auto_open_sandboxes/pick_canonical200_wholebody4_20261119T120053` | 8.579 |
| `auto_open_sandboxes/pregrasp_systematic_20261119` | 4.362 |
| `auto_open_sandboxes/doorman_closedloop400_sixfix_20261119T220944` | 1.496 |
| `auto_open_sandboxes/pull_gap_yaw_planning_20261119` | 0.274 |
| `auto_open_sandboxes/doorman_sixfix_round2_focus_20261119T233131` | 0.250 |
| `auto_open_sandboxes/doorman_sixfix_round2_focus_20261119T233615` | 0.154 |
| `auto_open_sandboxes/doorman_sixfix_round2_focus_20261119T225736` | 0.137 |
| `auto_open_sandboxes/doorman_sixfix_round2_focus_20261119T232131` | 0.137 |
| `auto_open_sandboxes/doorman_sixfix_round2_focus_20261119T232627` | 0.098 |
| `auto_open_sandboxes/doorman_closedloop400_sixfix_20261119T234601` | 0.092 |
| `auto_open_sandboxes/pick_blocked_progress_20261119` | 0.000 |
| `auto_open_sandboxes/pick_preclose_recovery_20261119` | 0.000 |
| `auto_open_sandboxes/pick_single_contact_translation_20261119` | 0.000 |
| `auto_open_sandboxes/pick_height_invariant_20261119` | 0.000 |

### 2026-11-20

| 目录 | 独立占用 GiB |
|---|---:|
| `auto_open_sandboxes/pick_local200_20261120T115539` | 15.704 |
| `auto_open_sandboxes/doorman_closedloop400_meshgap_20261120T193028` | 3.917 |
| `auto_open_sandboxes/doorman_closedloop400_sixfix_20261120T040905` | 3.238 |
| `auto_open_sandboxes/doorman_closedloop400_solid_sign_20261120T060729` | 3.067 |
| `auto_open_sandboxes/doorman_closedloop400_sixfix_20261120T022652` | 2.140 |
| `auto_open_sandboxes/pick_local200_20261120T121937` | 2.089 |
| `auto_open_sandboxes/doorman_closedloop400_current_20261120T110349` | 1.922 |
| `auto_open_sandboxes/doorman_closedloop400_sixfix_20261120T010111` | 1.062 |
| `auto_open_sandboxes/doorman_closedloop400_sixfix_20261120T032030` | 1.040 |
| `auto_open_sandboxes/gap_recompute32_20261120T145757` | 0.359 |
| `auto_open_sandboxes/doorman_sixfix_round2_focus_20261120T011849` | 0.217 |
| `auto_open_sandboxes/gap_recompute28_20261120T175422` | 0.213 |
| `auto_open_sandboxes/pick_sparse200_wholebody2_20261120T073120` | 0.184 |
| `auto_open_sandboxes/doorman_sixfix_round2_focus_20261120T034301` | 0.172 |
| `auto_open_sandboxes/doorman_sixfix_round2_focus_20261120T015008` | 0.168 |
| `auto_open_sandboxes/pick_official8_20261120_ac37054` | 0.148 |
| `auto_open_sandboxes/doorman_sixfix_round2_focus_20261120T004930` | 0.106 |
| `auto_open_sandboxes/doorman_sixfix_round2_focus_20261120T003135` | 0.104 |
| `auto_open_sandboxes/gap_recompute28_20261120T174658` | 0.075 |
| `auto_open_sandboxes/doorman_sixfix_round2_focus_20261120T000853` | 0.063 |
| `auto_open_sandboxes/doorman_closedloop400_meshgap_20261120T192711` | 0.063 |
| `auto_open_sandboxes/doorman_closedloop400_sixfix_20261120T004046` | 0.062 |
| `auto_open_sandboxes/doorman_closedloop400_sixfix_20261120T001656` | 0.062 |
| `auto_open_sandboxes/doorman_sixfix_round2_focus_20261120T020116` | 0.045 |
| `auto_open_sandboxes/doorman_sixfix_round2_focus_20261120T002549` | 0.045 |
| `auto_open_sandboxes/doorman_closedloop400_sixfix_20261120T030314` | 0.044 |
| `auto_open_sandboxes/doorman_sixfix_round2_focus_20261120T001856` | 0.044 |
| `auto_open_sandboxes/pick_sparse200_wholebody4_20261120T073120` | 0.004 |

### 2026-11-21

| 目录 | 独立占用 GiB |
|---|---:|
| `auto_open_sandboxes/doorman_regression_reaudit_20261121T212454` | 54.033 |
| `auto_open_sandboxes/doorman_closedloop400_continuity_wall_20261121T102555` | 3.602 |
| `auto_open_sandboxes/pick_multihost_20261121` | 0.060 |

### 2026-11-23

| 目录 | 独立占用 GiB |
|---|---:|
| `auto_open_sandboxes/pick_place_local200_20261123T225900` | 10.277 |
| `auto_open_sandboxes/pick_takeover_20261123` | 1.191 |

### 2026-11-24

| 目录 | 独立占用 GiB |
|---|---:|
| `auto_open_sandboxes/pick_only_regression100_20261124T115835` | 10.522 |
| `auto_open_sandboxes/basket_place_rerun100_20261124T101334` | 6.611 |
| `auto_open_sandboxes/vlnverse_init_joint_budget_20261124T130633` | 5.964 |
| `auto_open_sandboxes/vlnverse_pushpull200_gpu01_20261124T114847` | 5.065 |
| `auto_open_sandboxes/pick_memory_cause_20261124T103742` | 3.281 |
| `auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208` | 2.632 |
| `auto_open_sandboxes/pick_place_same50_20261124T130322` | 2.412 |
| `auto_open_sandboxes/vlnverse_memory20_preflight_20261124T103406` | 1.323 |
| `auto_open_sandboxes/vlnverse_memory20_preflight_20261124T112757` | 0.627 |
| `auto_open_sandboxes/vlnverse_pushpull200_20261124T092307` | 0.489 |
| `auto_open_sandboxes/vlnverse_pushpull200_20261124T082201` | 0.404 |
| `auto_open_sandboxes/pick_tail_completion_20261124` | 0.402 |
| `auto_open_sandboxes/vlnverse_memory20_preflight_20261124T101253` | 0.281 |
| `auto_open_sandboxes/vlnverse_pushpull400_20261124T081644` | 0.165 |
| `auto_open_sandboxes/pick_tail_feasibility_20261124` | 0.003 |

### 2026-11-25

| 目录 | 独立占用 GiB |
|---|---:|
| `auto_open_sandboxes/full300_four_gpu_20261125` | 1.812 |
| `auto_open_sandboxes/grasp_insert_opt_20261125T230841` | 0.458 |
| `auto_open_sandboxes/retract_cost_opt_20261125` | 0.247 |
| `auto_open_sandboxes/gap_collision_simplify_20261125T204257` | 0.151 |

### 2026-11-26

| 目录 | 独立占用 GiB |
|---|---:|
| `auto_open_sandboxes/structured_support_semantics_all262_uniform50cm_20261126` | 68.823 |
| `auto_open_sandboxes/full300_four_gpu_20261126T211641` | 2.248 |
| `auto_open_sandboxes/base_route_opt_20261126T094519` | 1.851 |
| `auto_open_sandboxes/support_semantics_ledger_20261126` | 0.878 |
| `auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2` | 0.413 |
| `auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2_uniform50cm` | 0.243 |
| `auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126` | 0.194 |
| `auto_open_sandboxes/report_assets_20261126` | 0.003 |
| `auto_open_sandboxes/vlnverse_latch_limit_20261126` | 0.001 |
| `auto_open_sandboxes/common_grip_material_20261126` | 0.000 |

### 2026-11-27

| 目录 | 独立占用 GiB |
|---|---:|
| `auto_open_sandboxes/grasp_outer_intent_opt_20261127` | 0.223 |
| `auto_open_sandboxes/af_guided_retract_20261127` | 0.211 |
| `auto_open_sandboxes/structured_support_architecture_examples_20261127` | 0.150 |
| `auto_open_sandboxes/semantic_sampling_validation_20261127` | 0.069 |
| `auto_open_sandboxes/stow_departure_audit_20261127` | 0.065 |
| `auto_open_sandboxes/doorman_pull_grasp_audit_20261127` | 0.025 |

### 2026-11-29

| 目录 | 独立占用 GiB |
|---|---:|
| `auto_open_sandboxes/vlnverse_official8_20261129` | 5.760 |
| `auto_open_sandboxes/traversal_failure_audit_20261129` | 0.239 |
| `auto_open_sandboxes/gap_acceleration_research_20261129T120333` | 0.023 |
| `auto_open_sandboxes/gap_gpu_integration_20261129T132001` | 0.000 |

### 2026-11-30

| 目录 | 独立占用 GiB |
|---|---:|
| `auto_open_sandboxes/mesh_simplification_1mm_20261130` | 4.009 |
| `auto_open_sandboxes/ee_red_region_opt_20261130` | 1.923 |
| `auto_open_sandboxes/grasp_failures_static_fix_replay_20261130` | 0.166 |
| `auto_open_sandboxes/grasp_search_count_20261130` | 0.012 |
| `auto_open_sandboxes/grasp_seed2_audit_20261130` | 0.008 |
| `auto_open_sandboxes/full300_atlas_fix_20261130` | 0.008 |
| `auto_open_sandboxes/doorman_pull_seed9_frame604_20261130` | 0.006 |
| `auto_open_sandboxes/grasp_no_wall_budget_validation_20261130` | 0.000 |
| `auto_open_sandboxes/static_task_collision_fix_20261130` | 0.000 |
| `auto_open_sandboxes/grasp_seed8_audit_20261130` | 0.000 |
| `auto_open_sandboxes/grasp_seed25_audit_20261130` | 0.000 |
| `auto_open_sandboxes/execution_error_gates_cleanup_20261130` | 0.000 |
| `auto_open_sandboxes/grasp_height_feedback_20261130` | 0.000 |

### 2026-12-02

| 目录 | 独立占用 GiB |
|---|---:|
| `auto_open_sandboxes/insertion_candidate_bank_20261202T203224` | 0.007 |
| `auto_open_sandboxes/seed37_insertion_solution_20261202T200136` | 0.004 |
| `auto_open_sandboxes/stow_handoff_audit_20261202` | 0.001 |
| `auto_open_sandboxes/seed37_insertion_solution_20261202T200901` | 0.000 |
| `auto_open_sandboxes/doorman_pull_seed37_insert_audit_20261202` | 0.000 |
| `auto_open_sandboxes/seed37_insertion_solution_20261202T202715` | 0.000 |

### 2026-12-03

| 目录 | 独立占用 GiB |
|---|---:|
| `auto_open_sandboxes/handle_orientation_follow_20261203` | 5.838 |
| `auto_open_experiments/canonical` | 5.618 |
| `auto_open_experiments/work` | 0.906 |
| `auto_open_sandboxes/arm_collision_asset_install_20261203` | 0.348 |
| `auto_open_sandboxes/vlnverse_data_b2_delta_sync_20261203` | 0.321 |
| `auto_open_sandboxes/arm_mixed_primitives_fit_20261203` | 0.047 |
| `auto_open_sandboxes/stow_first_contact_audit_20261203` | 0.042 |
| `auto_open_sandboxes/gripper_geometry_shared_20261203` | 0.041 |
| `auto_open_sandboxes/arm_capsule_symmetric_fit_20261203` | 0.018 |
| `auto_open_sandboxes/grasp_final_check_seed6_20261203` | 0.016 |
| `auto_open_sandboxes/arm_collision_visual_audit_20261203` | 0.011 |
| `auto_open_sandboxes/grasp_candidate_budget_20261203` | 0.008 |
| `auto_open_sandboxes/grasp14_offline_recheck_20261203` | 0.006 |
| `auto_open_sandboxes/vlnverse_push_seed2_grasp_frame_audit_20261203` | 0.004 |
| `auto_open_sandboxes/stow_soft_region_replan_20261203` | 0.001 |

### 2026-12-04

| 目录 | 独立占用 GiB |
|---|---:|
| `auto_open_sandboxes/pick_only_regression100_20261204T110447` | 13.212 |
| `auto_open_sandboxes/pick_only_regression100_20261204T110300` | 5.067 |
| `auto_open_sandboxes/pick_init_category_wide_20261204T125536` | 1.749 |
| `auto_open_sandboxes/pick_only_regression100_20261204T111226` | 1.244 |
| `auto_open_sandboxes/vlnverse_official8_20261204` | 1.008 |
| `auto_open_sandboxes/pick_only_regression100_20261204T110400` | 0.306 |

### 未标日期

| 目录 | 独立占用 GiB |
|---|---:|
| `auto_open_sandboxes` | 0.671 |
| `auto_open_sandboxes/semantic_sampling_test_deps` | 0.189 |
| `auto_open_experiments` | 0.000 |
| `auto_open_experiment_archive` | 0.000 |

## 统计文件

- [完整扫描与硬链接记录](/tmp/pick_door_disk_dates_20261204/inventory.json)。
- [逐日汇总 TSV](/tmp/pick_door_disk_dates_20261204/daily.tsv)。

本次只统计，没有删除文件或改动实验进程。
