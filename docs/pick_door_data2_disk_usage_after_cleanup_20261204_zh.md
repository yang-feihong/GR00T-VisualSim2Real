# data2 抓取和开门实验按日期占用明细

> 后续更新：11月15日及以前的实验批次现已按用户要求删除；此页数字为当时快照。详见[旧批次清理记录](pick_door_prune_through_20261115_20261204_zh.md)。

统计时间：2026-12-04 15:24。实验目录实际分配空间合计 **676.85 GiB**，已按硬链接去重。监控仍在写入，数字为扫描快照。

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
| 2026-11-14 | 253.38 | `auto_open_sandboxes/insert_grasp_joint_20261114`（253.36）；`axial_acceleration_intermediates_20261114`（0.01） |
| 2026-11-15 | 7.61 | `auto_open_sandboxes/pick_closedloop400_current_20261115`（3.85）；`auto_open_sandboxes/pick_shared_attempt_20261115`（3.25）；`auto_open_sandboxes/pick_spawn_clearance_20261115`（0.46） |
| 2026-11-16 | 17.58 | `auto_open_sandboxes/pick_closedloop400_current_20261116T182444`（5.00）；`auto_open_sandboxes/pick_closedloop400_candidate_20261116T223658`（3.48）；`auto_open_sandboxes/pick_external200_current_20261116T113748`（2.46） |
| 2026-11-17 | 12.79 | `auto_open_sandboxes/handle_escape_survey_20261117`（11.07）；`auto_open_sandboxes/pick_canonical200_wholebody2_20261117T233301`（1.44）；`auto_open_sandboxes/wholebody12_pick_d26a952_20261117`（0.25） |
| 2026-11-18 | 18.88 | `auto_open_sandboxes/closedloop400_current_20261118T104415`（6.63）；`auto_open_sandboxes/wholebody5_migration_collision_20261118`（3.59）；`auto_open_sandboxes/doorman_closedloop400_joint_grasp_20261118T222106`（2.04） |
| 2026-11-19 | 15.58 | `auto_open_sandboxes/pick_canonical200_wholebody4_20261119T120053`（8.58）；`auto_open_sandboxes/pregrasp_systematic_20261119`（4.36）；`auto_open_sandboxes/doorman_closedloop400_sixfix_20261119T220944`（1.50） |
| 2026-11-20 | 36.30 | `auto_open_sandboxes/pick_local200_20261120T115539`（15.70）；`auto_open_sandboxes/doorman_closedloop400_meshgap_20261120T193028`（3.92）；`auto_open_sandboxes/doorman_closedloop400_sixfix_20261120T040905`（3.24） |
| 2026-11-21 | 57.69 | `auto_open_sandboxes/doorman_regression_reaudit_20261121T212454`（54.03）；`auto_open_sandboxes/doorman_closedloop400_continuity_wall_20261121T102555`（3.60）；`auto_open_sandboxes/pick_multihost_20261121`（0.06） |
| 2026-11-23 | 11.47 | `auto_open_sandboxes/pick_place_local200_20261123T225900`（10.28）；`auto_open_sandboxes/pick_takeover_20261123`（1.19） |
| 2026-11-24 | 34.45 | `auto_open_sandboxes/pick_only_regression100_20261124T115835`（10.52）；`auto_open_sandboxes/basket_place_rerun100_20261124T101334`（6.61）；`auto_open_sandboxes/vlnverse_init_joint_budget_20261124T130633`（5.96） |
| 2026-11-25 | 2.64 | `auto_open_sandboxes/full300_four_gpu_20261125`（1.81）；`auto_open_sandboxes/grasp_insert_opt_20261125T230841`（0.43）；`auto_open_sandboxes/retract_cost_opt_20261125`（0.25） |
| 2026-11-26 | 25.50 | `auto_open_sandboxes/structured_support_semantics_all262_uniform50cm_20261126`（19.85）；`auto_open_sandboxes/full300_four_gpu_20261126T211641`（2.25）；`auto_open_sandboxes/base_route_opt_20261126T094519`（1.85） |
| 2026-11-27 | 0.67 | `auto_open_sandboxes/grasp_outer_intent_opt_20261127`（0.22）；`auto_open_sandboxes/af_guided_retract_20261127`（0.21）；`auto_open_sandboxes/structured_support_architecture_examples_20261127`（0.15） |
| 2026-11-29 | 5.31 | `auto_open_sandboxes/vlnverse_official8_20261129`（5.05）；`auto_open_sandboxes/traversal_failure_audit_20261129`（0.24）；`auto_open_sandboxes/gap_acceleration_research_20261129T120333`（0.02） |
| 2026-11-30 | 6.13 | `auto_open_sandboxes/mesh_simplification_1mm_20261130`（4.01）；`auto_open_sandboxes/ee_red_region_opt_20261130`（1.92）；`auto_open_sandboxes/grasp_failures_static_fix_replay_20261130`（0.17） |
| 2026-12-02 | 0.01 | `auto_open_sandboxes/insertion_candidate_bank_20261202T203224`（0.01）；`auto_open_sandboxes/seed37_insertion_solution_20261202T200136`（0.00）；`auto_open_sandboxes/stow_handoff_audit_20261202`（0.00） |
| 2026-12-03 | 13.22 | `auto_open_sandboxes/handle_orientation_follow_20261203`（5.84）；`auto_open_experiments/canonical`（5.62）；`auto_open_experiments/work`（0.91） |
| 2026-12-04 | 20.00 | `auto_open_sandboxes/pick_only_regression100_20261204T110447`（13.21）；`auto_open_sandboxes/pick_only_regression100_20261204T110300`（3.03）；`auto_open_sandboxes/pick_init_category_wide_20261204T125536`（1.75） |
| 未标日期 | 0.86 | `auto_open_sandboxes`（0.67）；`auto_open_sandboxes/semantic_sampling_test_deps`（0.19）；`auto_open_experiments`（0.00） |
| **合计** | **676.85** | 硬链接去重后 |

11月29日汇总已反映本次临时文件清理；监控代码尚未修复，新下载临时文件仍可能出现。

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
| `auto_open_sandboxes/insert_grasp_joint_20261114` | 253.362 |
| `axial_acceleration_intermediates_20261114` | 0.014 |

### 2026-11-15

| 目录 | 独立占用 GiB |
|---|---:|
| `auto_open_sandboxes/pick_closedloop400_current_20261115` | 3.848 |
| `auto_open_sandboxes/pick_shared_attempt_20261115` | 3.253 |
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
| `auto_open_sandboxes/handle_escape_survey_20261117` | 11.075 |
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
| `auto_open_sandboxes/doorman_closedloop400_sixfix_20261119T220944` | 1.495 |
| `auto_open_sandboxes/pull_gap_yaw_planning_20261119` | 0.274 |
| `auto_open_sandboxes/doorman_sixfix_round2_focus_20261119T233131` | 0.250 |
| `auto_open_sandboxes/doorman_sixfix_round2_focus_20261119T233615` | 0.154 |
| `auto_open_sandboxes/doorman_sixfix_round2_focus_20261119T225736` | 0.137 |
| `auto_open_sandboxes/doorman_sixfix_round2_focus_20261119T232131` | 0.137 |
| `auto_open_sandboxes/doorman_sixfix_round2_focus_20261119T232627` | 0.098 |
| `auto_open_sandboxes/doorman_closedloop400_sixfix_20261119T234601` | 0.090 |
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
| `auto_open_sandboxes/doorman_closedloop400_solid_sign_20261120T060729` | 3.063 |
| `auto_open_sandboxes/doorman_closedloop400_sixfix_20261120T022652` | 2.140 |
| `auto_open_sandboxes/pick_local200_20261120T121937` | 2.089 |
| `auto_open_sandboxes/doorman_closedloop400_current_20261120T110349` | 1.922 |
| `auto_open_sandboxes/doorman_closedloop400_sixfix_20261120T010111` | 1.061 |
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
| `auto_open_sandboxes/doorman_closedloop400_sixfix_20261120T004046` | 0.058 |
| `auto_open_sandboxes/doorman_closedloop400_sixfix_20261120T001656` | 0.058 |
| `auto_open_sandboxes/doorman_sixfix_round2_focus_20261120T020116` | 0.045 |
| `auto_open_sandboxes/doorman_sixfix_round2_focus_20261120T002549` | 0.044 |
| `auto_open_sandboxes/doorman_closedloop400_sixfix_20261120T030314` | 0.044 |
| `auto_open_sandboxes/doorman_sixfix_round2_focus_20261120T001856` | 0.043 |
| `auto_open_sandboxes/pick_sparse200_wholebody4_20261120T073120` | 0.004 |

### 2026-11-21

| 目录 | 独立占用 GiB |
|---|---:|
| `auto_open_sandboxes/doorman_regression_reaudit_20261121T212454` | 54.030 |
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
| `auto_open_sandboxes/pick_memory_cause_20261124T103742` | 2.997 |
| `auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208` | 2.632 |
| `auto_open_sandboxes/pick_place_same50_20261124T130322` | 1.706 |
| `auto_open_sandboxes/vlnverse_memory20_preflight_20261124T103406` | 1.323 |
| `auto_open_sandboxes/vlnverse_memory20_preflight_20261124T112757` | 0.627 |
| `auto_open_sandboxes/vlnverse_pushpull200_20261124T092307` | 0.489 |
| `auto_open_sandboxes/vlnverse_pushpull200_20261124T082201` | 0.404 |
| `auto_open_sandboxes/pick_tail_completion_20261124` | 0.402 |
| `auto_open_sandboxes/vlnverse_pushpull200_gpu01_20261124T114847` | 0.324 |
| `auto_open_sandboxes/vlnverse_memory20_preflight_20261124T101253` | 0.281 |
| `auto_open_sandboxes/vlnverse_pushpull400_20261124T081644` | 0.165 |
| `auto_open_sandboxes/pick_tail_feasibility_20261124` | 0.003 |

### 2026-11-25

| 目录 | 独立占用 GiB |
|---|---:|
| `auto_open_sandboxes/full300_four_gpu_20261125` | 1.812 |
| `auto_open_sandboxes/grasp_insert_opt_20261125T230841` | 0.432 |
| `auto_open_sandboxes/retract_cost_opt_20261125` | 0.247 |
| `auto_open_sandboxes/gap_collision_simplify_20261125T204257` | 0.144 |

### 2026-11-26

| 目录 | 独立占用 GiB |
|---|---:|
| `auto_open_sandboxes/structured_support_semantics_all262_uniform50cm_20261126` | 19.853 |
| `auto_open_sandboxes/full300_four_gpu_20261126T211641` | 2.248 |
| `auto_open_sandboxes/base_route_opt_20261126T094519` | 1.851 |
| `auto_open_sandboxes/support_semantics_ledger_20261126` | 0.878 |
| `auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2` | 0.346 |
| `auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2_uniform50cm` | 0.176 |
| `auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126` | 0.149 |
| `auto_open_sandboxes/report_assets_20261126` | 0.003 |
| `auto_open_sandboxes/vlnverse_latch_limit_20261126` | 0.001 |
| `auto_open_sandboxes/common_grip_material_20261126` | 0.000 |

### 2026-11-27

| 目录 | 独立占用 GiB |
|---|---:|
| `auto_open_sandboxes/grasp_outer_intent_opt_20261127` | 0.223 |
| `auto_open_sandboxes/af_guided_retract_20261127` | 0.211 |
| `auto_open_sandboxes/structured_support_architecture_examples_20261127` | 0.150 |
| `auto_open_sandboxes/stow_departure_audit_20261127` | 0.065 |
| `auto_open_sandboxes/doorman_pull_grasp_audit_20261127` | 0.025 |
| `auto_open_sandboxes/semantic_sampling_validation_20261127` | 0.000 |

### 2026-11-29

| 目录 | 独立占用 GiB |
|---|---:|
| `auto_open_sandboxes/vlnverse_official8_20261129` | 5.052 |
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
| `auto_open_sandboxes/pick_only_regression100_20261204T110300` | 3.029 |
| `auto_open_sandboxes/pick_init_category_wide_20261204T125536` | 1.749 |
| `auto_open_sandboxes/vlnverse_official8_20261204` | 1.008 |
| `auto_open_sandboxes/pick_only_regression100_20261204T111226` | 0.860 |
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
