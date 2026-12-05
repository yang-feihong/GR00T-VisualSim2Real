# data2实验占用清理迁移后现状

统计时间：2026年12月4日15:57左右。已删除11月15日及以前的实验批次，并计入本次从data1迁入的剩余数据集和实验产物。按批次名称中的日期归类，硬链接去重，读取错误0。

范围包括既有auto_open_sandboxes、auto_open_experiments等实验目录，以及collection_data中的datasets与artifacts；不包括场景和物体资产、依赖包、部署归档、查看器运行缓存及其他任务。

| 实验批次日期 | 占用 GiB |
|---|---:|
| 2026-11-16 | 17.58 |
| 2026-11-17 | 12.79 |
| 2026-11-18 | 18.88 |
| 2026-11-19 | 17.24 |
| 2026-11-20 | 43.38 |
| 2026-11-21 | 57.69 |
| 2026-11-23 | 11.47 |
| 2026-11-24 | 34.45 |
| 2026-11-25 | 2.64 |
| 2026-11-26 | 25.50 |
| 2026-11-27 | 4.56 |
| 2026-11-28 | 5.13 |
| 2026-11-29 | 11.63 |
| 2026-11-30 | 10.44 |
| 2026-12-02 | 2.20 |
| 2026-12-03 | 13.22 |
| 2026-12-04 | 20.00 |
| 未标日期 | 1.03 |
| **合计** | **309.84** |

日期是批次日期，不是文件最后修改日期；较新批次内部的后续诊断和参考文件仍属于该批次。监控临时下载仍可能随时间增长。

## 各日期目录明细

各目录独立占用内部已去重，但目录之间共享文件可能重复出现；不要直接相加。上表已经统一去重。

### 2026-11-16

| 目录 | 独立占用 GiB |
|---|---:|
| `/mnt/data2/yangfeihong/auto_open_sandboxes/pick_closedloop400_current_20261116T182444` | 4.996 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/pick_closedloop400_candidate_20261116T223658` | 3.485 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/pick_external200_current_20261116T113748` | 2.464 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/pick_ee_ab_offline_20261116` | 2.292 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/pick_closedloop400_repaired_20261116T204653` | 2.273 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/pick_closedloop400_current_20261116T180703` | 1.002 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/pick_closedloop400_current_20261116T175234` | 1.001 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/precision_unification_20261116` | 0.062 |

### 2026-11-17

| 目录 | 独立占用 GiB |
|---|---:|
| `/mnt/data2/yangfeihong/auto_open_sandboxes/handle_escape_survey_20261117` | 11.075 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/pick_canonical200_wholebody2_20261117T233301` | 1.442 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/wholebody12_pick_d26a952_20261117` | 0.250 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/pick_alignment_closing_20261117` | 0.016 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/basket_rim_340005_20261117` | 0.008 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/wholebody5_pick_d26a952_20261117` | 0.002 |

### 2026-11-18

| 目录 | 独立占用 GiB |
|---|---:|
| `/mnt/data2/yangfeihong/auto_open_sandboxes/closedloop400_current_20261118T104415` | 6.630 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/wholebody5_migration_collision_20261118` | 3.586 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/doorman_closedloop400_joint_grasp_20261118T222106` | 2.040 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/doorman_closedloop400_current_20261118T162815` | 1.836 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/pick_canonical200_wholebody2_20261118T162706` | 1.446 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/pick_canonical200_wholebody2_20261118T200720` | 1.376 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/pick_canonical200_wholebody2_20261118T184420` | 1.364 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/pick_canonical200_wholebody2_20261118T181836` | 0.356 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/pick_official_wholebody2_20261118T073026` | 0.126 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/pick_official_pair_20261118T222200` | 0.053 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/approach1187_obstacle_split_20261118` | 0.036 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/pull_gap_station_region_20261118` | 0.025 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/pull_gap_station_audit_20261118` | 0.007 |

### 2026-11-19

| 目录 | 独立占用 GiB |
|---|---:|
| `/mnt/data2/yangfeihong/auto_open_sandboxes/pick_canonical200_wholebody4_20261119T120053` | 8.579 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/pregrasp_systematic_20261119` | 4.362 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/doorman_closedloop400_sixfix_20261119T220944` | 1.495 |
| `/mnt/data2/yangfeihong/collection_data/datasets/pick/canonical/auto_open_pick_external_v1_seeds0-99_canonical_no_camera_20261119T234402` | 0.902 |
| `/mnt/data2/yangfeihong/collection_data/datasets/pick/canonical/auto_open_pick_basket_v1_seeds0-99_canonical_no_camera_20261119T234402` | 0.761 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/pull_gap_yaw_planning_20261119` | 0.274 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/doorman_sixfix_round2_focus_20261119T233131` | 0.250 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/doorman_sixfix_round2_focus_20261119T233615` | 0.154 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/doorman_sixfix_round2_focus_20261119T225736` | 0.137 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/doorman_sixfix_round2_focus_20261119T232131` | 0.137 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/doorman_sixfix_round2_focus_20261119T232627` | 0.098 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/doorman_closedloop400_sixfix_20261119T234601` | 0.090 |

### 2026-11-20

| 目录 | 独立占用 GiB |
|---|---:|
| `/mnt/data2/yangfeihong/auto_open_sandboxes/pick_local200_20261120T115539` | 15.704 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/doorman_closedloop400_meshgap_20261120T193028` | 3.917 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/doorman_closedloop400_sixfix_20261120T040905` | 3.238 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/doorman_closedloop400_solid_sign_20261120T060729` | 3.063 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/doorman_closedloop400_sixfix_20261120T022652` | 2.140 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/pick_local200_20261120T121937` | 2.089 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/doorman_closedloop400_current_20261120T110349` | 1.922 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/doorman_closedloop400_sixfix_20261120T010111` | 1.061 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/doorman_closedloop400_sixfix_20261120T032030` | 1.040 |
| `/mnt/data2/yangfeihong/collection_data/datasets/pick/canonical/auto_open_pick_external_v1_seeds0-99_canonical_no_camera_20261120T122053` | 0.901 |
| `/mnt/data2/yangfeihong/collection_data/datasets/pick/canonical/auto_open_pick_external_v1_seeds0-99_canonical_no_camera_20261120T173513` | 0.809 |
| `/mnt/data2/yangfeihong/collection_data/datasets/pick/canonical/auto_open_pick_external_v1_seeds0-99_canonical_no_camera_20261120T180019` | 0.800 |
| `/mnt/data2/yangfeihong/collection_data/datasets/pick/canonical/auto_open_pick_basket_v1_seeds0-99_canonical_no_camera_20261120T122053` | 0.740 |
| `/mnt/data2/yangfeihong/collection_data/datasets/pick/canonical/auto_open_pick_basket_v1_seeds0-99_canonical_no_camera_20261120T163420` | 0.712 |
| `/mnt/data2/yangfeihong/collection_data/datasets/pick/canonical/auto_open_pick_basket_v1_seeds0-99_canonical_no_camera_20261120T180019` | 0.706 |
| `/mnt/data2/yangfeihong/collection_data/datasets/pick/canonical/auto_open_pick_basket_v1_seeds0-99_canonical_no_camera_20261120T173513` | 0.704 |
| `/mnt/data2/yangfeihong/collection_data/datasets/pick/canonical/auto_open_pick_external_v1_seeds0-99_canonical_no_camera_20261120T163420` | 0.649 |
| `/mnt/data2/yangfeihong/collection_data/datasets/pick/canonical/auto_open_pick_basket_v1_seeds0-99_canonical_no_camera_20261120T134054` | 0.411 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/gap_recompute32_20261120T145757` | 0.359 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/doorman_sixfix_round2_focus_20261120T011849` | 0.217 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/gap_recompute28_20261120T175422` | 0.213 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/pick_sparse200_wholebody2_20261120T073120` | 0.184 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/doorman_sixfix_round2_focus_20261120T034301` | 0.172 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/doorman_sixfix_round2_focus_20261120T015008` | 0.168 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/pick_official8_20261120_ac37054` | 0.148 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/doorman_sixfix_round2_focus_20261120T004930` | 0.106 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/doorman_sixfix_round2_focus_20261120T003135` | 0.104 |
| `/mnt/data2/yangfeihong/collection_data/datasets/pick/canonical/auto_open_pick_external_v1_seeds0-99_canonical_no_camera_20261120T134054` | 0.087 |
| `/mnt/data2/yangfeihong/collection_data/datasets/pick/canonical/auto_open_pick_external_v1_seeds0-99_canonical_no_camera_20261120T141453` | 0.087 |
| `/mnt/data2/yangfeihong/collection_data/datasets/pick/canonical/auto_open_pick_external_v1_seeds0-99_canonical_no_camera_20261120T115751` | 0.087 |
| `/mnt/data2/yangfeihong/collection_data/datasets/pick/canonical/auto_open_pick_external_v1_seeds0-99_canonical_no_camera_20261120T173331` | 0.087 |
| `/mnt/data2/yangfeihong/collection_data/datasets/pick/canonical/auto_open_pick_basket_v1_seeds0-99_canonical_no_camera_20261120T141453` | 0.079 |
| `/mnt/data2/yangfeihong/collection_data/datasets/pick/canonical/auto_open_pick_basket_v1_seeds0-99_canonical_no_camera_20261120T115751` | 0.079 |
| `/mnt/data2/yangfeihong/collection_data/datasets/pick/canonical/auto_open_pick_basket_v1_seeds0-99_canonical_no_camera_20261120T173331` | 0.079 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/gap_recompute28_20261120T174658` | 0.075 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/doorman_sixfix_round2_focus_20261120T000853` | 0.063 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/doorman_closedloop400_meshgap_20261120T192711` | 0.063 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/doorman_closedloop400_sixfix_20261120T004046` | 0.058 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/doorman_closedloop400_sixfix_20261120T001656` | 0.058 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/doorman_sixfix_round2_focus_20261120T020116` | 0.045 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/doorman_sixfix_round2_focus_20261120T002549` | 0.044 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/doorman_closedloop400_sixfix_20261120T030314` | 0.044 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/doorman_sixfix_round2_focus_20261120T001856` | 0.043 |
| `/mnt/data2/yangfeihong/collection_data/datasets/pick/canonical/auto_open_pick_basket_v1_seeds0-99_selected2_canonical_no_camera_20261120T145512` | 0.024 |
| `/mnt/data2/yangfeihong/collection_data/datasets/pick/canonical/auto_open_pick_basket_v1_seeds0-99_selected2_canonical_no_camera_20261120T140407` | 0.015 |
| `/mnt/data2/yangfeihong/collection_data/datasets/pick/canonical/auto_open_pick_basket_v1_seeds0-99_selected1_canonical_no_camera_20261120T134755` | 0.010 |
| `/mnt/data2/yangfeihong/collection_data/datasets/pick/canonical/auto_open_pick_basket_v1_seeds0-99_selected1_canonical_no_camera_20261120T142959` | 0.008 |
| `/mnt/data2/yangfeihong/collection_data/datasets/pick/canonical/auto_open_pick_basket_v1_seeds0-99_selected1_canonical_no_camera_20261120T141453` | 0.008 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/pick_sparse200_wholebody4_20261120T073120` | 0.004 |

### 2026-11-21

| 目录 | 独立占用 GiB |
|---|---:|
| `/mnt/data2/yangfeihong/auto_open_sandboxes/doorman_regression_reaudit_20261121T212454` | 54.030 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/doorman_closedloop400_continuity_wall_20261121T102555` | 3.602 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/pick_multihost_20261121` | 0.060 |

### 2026-11-23

| 目录 | 独立占用 GiB |
|---|---:|
| `/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_local200_20261123T225900` | 10.277 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/pick_takeover_20261123` | 1.191 |

### 2026-11-24

| 目录 | 独立占用 GiB |
|---|---:|
| `/mnt/data2/yangfeihong/auto_open_sandboxes/pick_only_regression100_20261124T115835` | 10.522 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/basket_place_rerun100_20261124T101334` | 6.611 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/vlnverse_init_joint_budget_20261124T130633` | 5.964 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/pick_memory_cause_20261124T103742` | 2.997 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_basket50_fixed_20261124T150208` | 2.632 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/pick_place_same50_20261124T130322` | 1.706 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/vlnverse_memory20_preflight_20261124T103406` | 1.323 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/vlnverse_memory20_preflight_20261124T112757` | 0.627 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/vlnverse_pushpull200_20261124T092307` | 0.489 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/vlnverse_pushpull200_20261124T082201` | 0.404 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/pick_tail_completion_20261124` | 0.402 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/vlnverse_pushpull200_gpu01_20261124T114847` | 0.324 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/vlnverse_memory20_preflight_20261124T101253` | 0.281 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/vlnverse_pushpull400_20261124T081644` | 0.165 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/pick_tail_feasibility_20261124` | 0.003 |

### 2026-11-25

| 目录 | 独立占用 GiB |
|---|---:|
| `/mnt/data2/yangfeihong/auto_open_sandboxes/full300_four_gpu_20261125` | 1.812 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/grasp_insert_opt_20261125T230841` | 0.432 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/retract_cost_opt_20261125` | 0.247 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/gap_collision_simplify_20261125T204257` | 0.144 |

### 2026-11-26

| 目录 | 独立占用 GiB |
|---|---:|
| `/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_all262_uniform50cm_20261126` | 19.853 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/full300_four_gpu_20261126T211641` | 2.248 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/base_route_opt_20261126T094519` | 1.851 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/support_semantics_ledger_20261126` | 0.878 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2` | 0.346 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126_v2_uniform50cm` | 0.176 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_semantics_kujiale_0003_20261126` | 0.149 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/report_assets_20261126` | 0.003 |

### 2026-11-27

| 目录 | 独立占用 GiB |
|---|---:|
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/canonical/auto_open_v1_seeds0-99_doorman_pull_canonical_full300_gpu1_20261127T231943581698` | 0.613 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/canonical/auto_open_v1_seeds0-99_doorman_pull_canonical_full300_gpu1_20261127T151300580393` | 0.532 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/canonical/auto_open_v1_seeds0-99_doorman_push_canonical_full300_gpu0_20261127T231943581698` | 0.467 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/canonical/auto_open_v1_seeds0-99_doorman_push_canonical_full300_gpu0_20261127T151300580393` | 0.463 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/work/auto_open_v1_seeds0-99_mixed_push_pull_work_full300_four_gpu_20261127T151300580393` | 0.281 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/canonical/auto_open_v1_seeds0-49_vlnverse_push_canonical_full300_gpu2_20261127T151300580393` | 0.281 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/canonical/auto_open_v1_seeds0-49_vlnverse_push_canonical_full300_gpu2_20261127T231943581698` | 0.279 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/canonical/auto_open_v1_seeds0-49_vlnverse_pull_canonical_full300_gpu3_20261127T151300580393` | 0.277 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/canonical/auto_open_v1_seeds0-49_vlnverse_pull_canonical_full300_gpu3_20261127T231943581698` | 0.267 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/work/auto_open_v1_seeds0-99_mixed_push_pull_work_full300_four_gpu_20261127T231943581698` | 0.265 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/grasp_outer_intent_opt_20261127` | 0.223 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/af_guided_retract_20261127` | 0.211 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/work/auto_open_v1_seeds0-99_mixed_push_pull_work_full300_four_gpu_20261127T151050192047` | 0.165 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/structured_support_architecture_examples_20261127` | 0.150 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/stow_departure_audit_20261127` | 0.065 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/doorman_pull_grasp_audit_20261127` | 0.025 |

### 2026-11-28

| 目录 | 独立占用 GiB |
|---|---:|
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/canonical/auto_open_v1_seeds0-99_doorman_pull_canonical_full300_gpu1_20261128T081922484520` | 0.659 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/canonical/auto_open_v1_seeds0-99_doorman_pull_canonical_full300_gpu1_20261128T233016329535` | 0.635 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/canonical/auto_open_v1_seeds0-99_doorman_push_canonical_full300_gpu0_20261128T081922484520` | 0.562 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/canonical/auto_open_v1_seeds0-99_doorman_push_canonical_full300_gpu0_20261128T233016329535` | 0.538 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/canonical/auto_open_v1_seeds0-99_doorman_push_canonical_full300_gpu0_20261128T223021952059` | 0.537 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/canonical/auto_open_v1_seeds0-49_vlnverse_pull_canonical_full300_gpu3_20261128T081922484520` | 0.327 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/canonical/auto_open_v1_seeds0-49_vlnverse_pull_canonical_full300_gpu3_20261128T233016329535` | 0.299 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/canonical/auto_open_v1_seeds0-49_vlnverse_push_canonical_full300_gpu2_20261128T233016329535` | 0.296 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/canonical/auto_open_v1_seeds0-49_vlnverse_push_canonical_full300_gpu2_20261128T081922484520` | 0.294 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/work/auto_open_v1_seeds0-99_mixed_push_pull_work_full300_four_gpu_20261128T233016329535` | 0.292 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/work/auto_open_v1_seeds0-99_mixed_push_pull_work_full300_four_gpu_20261128T081922484520` | 0.279 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/work/auto_open_v1_seeds0-99_mixed_push_pull_work_full300_four_gpu_20261128T223021952059` | 0.256 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/canonical/auto_open_v1_seeds0-99_doorman_pull_canonical_full300_gpu1_20261128T223021952059` | 0.083 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/canonical/auto_open_v1_seeds0-49_vlnverse_push_canonical_full300_gpu2_20261128T223021952059` | 0.059 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/canonical/auto_open_v1_seeds0-49_vlnverse_pull_canonical_full300_gpu3_20261128T223021952059` | 0.015 |

### 2026-11-29

| 目录 | 独立占用 GiB |
|---|---:|
| `/mnt/data2/yangfeihong/auto_open_sandboxes/vlnverse_official8_20261129` | 5.052 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/canonical/auto_open_v1_seeds0-99_doorman_pull_canonical_full300_gpu1_20261129T133122066644` | 0.646 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/canonical/auto_open_v1_seeds0-99_doorman_pull_canonical_full300_gpu1_20261129T144244807572` | 0.639 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/canonical/auto_open_v1_seeds0-99_doorman_pull_canonical_full300_gpu1_20261129T093404069732` | 0.637 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/canonical/auto_open_v1_seeds0-99_doorman_push_canonical_full300_gpu0_20261129T093404069732` | 0.536 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/canonical/auto_open_v1_seeds0-99_doorman_push_canonical_full300_gpu0_20261129T144244807572` | 0.535 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/canonical/auto_open_v1_seeds0-99_doorman_push_canonical_full300_gpu0_20261129T133122066644` | 0.534 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/work/auto_open_v1_seeds0-99_mixed_push_pull_work_full300_four_gpu_20261129T144244807572` | 0.387 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/canonical/auto_open_v1_seeds0-49_vlnverse_pull_canonical_full300_gpu3_20261129T093404069732` | 0.331 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/canonical/auto_open_v1_seeds0-49_vlnverse_pull_canonical_full300_gpu3_20261129T133122066644` | 0.325 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/canonical/auto_open_v1_seeds0-49_vlnverse_pull_canonical_full300_gpu3_20261129T144244807572` | 0.316 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/canonical/auto_open_v1_seeds0-49_vlnverse_push_canonical_full300_gpu2_20261129T093404069732` | 0.306 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/canonical/auto_open_v1_seeds0-49_vlnverse_push_canonical_full300_gpu2_20261129T144244807572` | 0.301 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/canonical/auto_open_v1_seeds0-49_vlnverse_push_canonical_full300_gpu2_20261129T133122066644` | 0.300 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/work/auto_open_v1_seeds0-99_mixed_push_pull_work_full300_four_gpu_20261129T093404069732` | 0.294 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/traversal_failure_audit_20261129` | 0.239 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/work/auto_open_v1_seeds0-99_mixed_push_pull_work_full300_four_gpu_20261129T133122066644` | 0.231 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/gap_acceleration_research_20261129T120333` | 0.023 |

### 2026-11-30

| 目录 | 独立占用 GiB |
|---|---:|
| `/mnt/data2/yangfeihong/auto_open_sandboxes/mesh_simplification_1mm_20261130` | 4.009 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/ee_red_region_opt_20261130` | 1.923 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/canonical/auto_open_v1_seeds0-99_doorman_pull_canonical_full300_gpu1_20261130T112427672027` | 0.629 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/canonical/auto_open_v1_seeds0-99_doorman_pull_canonical_full300_gpu1_20261130T204844554335` | 0.627 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/canonical/auto_open_v1_seeds0-99_doorman_push_canonical_full300_gpu0_20261130T112427672027` | 0.538 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/canonical/auto_open_v1_seeds0-99_doorman_push_canonical_full300_gpu0_20261130T204844554335` | 0.509 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/canonical/auto_open_v1_seeds0-49_vlnverse_pull_canonical_full300_gpu3_20261130T112427672027` | 0.343 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/work/auto_open_v1_seeds0-99_mixed_push_pull_work_full300_four_gpu_20261130T112427672027` | 0.334 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/canonical/auto_open_v1_seeds0-49_vlnverse_push_canonical_full300_gpu2_20261130T112427672027` | 0.296 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/canonical/auto_open_v1_seeds0-49_vlnverse_push_canonical_full300_gpu2_20261130T204844554335` | 0.270 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/work/auto_open_v1_seeds0-99_mixed_push_pull_work_full300_four_gpu_20261130T204844554335` | 0.210 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/work/auto_open_v1_seeds0-99_mixed_push_pull_work_full300_four_gpu_20261130T200358338581` | 0.180 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/canonical/auto_open_v1_seeds0-49_vlnverse_pull_canonical_full300_gpu3_20261130T204844554335` | 0.171 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/grasp_failures_static_fix_replay_20261130` | 0.166 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/canonical/auto_open_v1_seeds0-49_vlnverse_push_canonical_full300_gpu2_20261130T200358338581` | 0.121 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/canonical/auto_open_v1_seeds0-49_vlnverse_pull_canonical_full300_gpu3_20261130T200358338581` | 0.059 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/grasp_search_count_20261130` | 0.012 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/grasp_seed2_audit_20261130` | 0.008 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/full300_atlas_fix_20261130` | 0.008 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/doorman_pull_seed9_frame604_20261130` | 0.006 |
| `/mnt/data2/yangfeihong/collection_data/datasets/pick/canonical/auto_open_pick_external_v1_seeds0-0_pick_external_canonical_20261130T190351627546` | 0.004 |
| `/mnt/data2/yangfeihong/collection_data/datasets/pick/canonical/auto_open_pick_external_v1_seeds0-0_pick_external_canonical_20261130T155444813674` | 0.004 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/canonical/auto_open_v1_seeds0-99_doorman_push_canonical_full300_gpu0_20261130T200358338581` | 0.003 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/canonical/auto_open_v1_seeds0-99_doorman_pull_canonical_full300_gpu1_20261130T200358338581` | 0.003 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/canonical/auto_open_v1_seeds0-0_vlnverse_pull_canonical_20261130T155442738724` | 0.002 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/canonical/auto_open_v1_seeds0-0_vlnverse_pull_canonical_20261130T190004268627` | 0.002 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/canonical/auto_open_v1_seeds0-0_vlnverse_push_canonical_20261130T154239398731` | 0.002 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/canonical/auto_open_v1_seeds0-0_vlnverse_push_canonical_20261130T184456887972` | 0.002 |
| `/mnt/data2/yangfeihong/collection_data/datasets/pick/canonical/auto_open_pick_external_v1_seeds0-0_pick_external_canonical_20261130T154640568837` | 0.001 |

### 2026-12-02

| 目录 | 独立占用 GiB |
|---|---:|
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/canonical/auto_open_v1_seeds0-99_doorman_pull_canonical_full300_gpu1_20261202T170437426916` | 0.638 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/canonical/auto_open_v1_seeds0-99_doorman_push_canonical_full300_gpu0_20261202T170437426916` | 0.518 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/canonical/auto_open_v1_seeds0-49_vlnverse_pull_canonical_full300_gpu3_20261202T170437426916` | 0.340 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/canonical/auto_open_v1_seeds0-49_vlnverse_push_canonical_full300_gpu2_20261202T170437426916` | 0.279 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/work/auto_open_v1_seeds0-99_mixed_push_pull_work_full300_four_gpu_20261202T170437426916` | 0.214 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/work/auto_open_v1_seeds0-99_mixed_push_pull_work_full300_four_gpu_20261202T165740532860` | 0.172 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/canonical/auto_open_v1_seeds0-49_vlnverse_pull_canonical_full300_gpu3_20261202T165740532860` | 0.018 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/insertion_candidate_bank_20261202T203224` | 0.007 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/seed37_insertion_solution_20261202T200136` | 0.004 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/canonical/auto_open_v1_seeds0-99_doorman_push_canonical_full300_gpu0_20261202T165740532860` | 0.003 |
| `/mnt/data2/yangfeihong/collection_data/datasets/auto_open/canonical/auto_open_v1_seeds0-99_doorman_pull_canonical_full300_gpu1_20261202T165740532860` | 0.003 |

### 2026-12-03

| 目录 | 独立占用 GiB |
|---|---:|
| `/mnt/data2/yangfeihong/auto_open_sandboxes/handle_orientation_follow_20261203` | 5.838 |
| `/mnt/data2/yangfeihong/auto_open_experiments/canonical` | 5.618 |
| `/mnt/data2/yangfeihong/auto_open_experiments/work` | 0.906 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/arm_collision_asset_install_20261203` | 0.348 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/vlnverse_data_b2_delta_sync_20261203` | 0.321 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/arm_mixed_primitives_fit_20261203` | 0.047 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/stow_first_contact_audit_20261203` | 0.042 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/gripper_geometry_shared_20261203` | 0.041 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/arm_capsule_symmetric_fit_20261203` | 0.018 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/grasp_final_check_seed6_20261203` | 0.016 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/arm_collision_visual_audit_20261203` | 0.011 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/grasp_candidate_budget_20261203` | 0.008 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/grasp14_offline_recheck_20261203` | 0.006 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/vlnverse_push_seed2_grasp_frame_audit_20261203` | 0.004 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/stow_soft_region_replan_20261203` | 0.001 |

### 2026-12-04

| 目录 | 独立占用 GiB |
|---|---:|
| `/mnt/data2/yangfeihong/auto_open_sandboxes/pick_only_regression100_20261204T110447` | 13.212 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/pick_only_regression100_20261204T110300` | 3.029 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/pick_init_category_wide_20261204T125536` | 1.749 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/vlnverse_official8_20261204` | 1.008 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/pick_only_regression100_20261204T111226` | 0.860 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/pick_only_regression100_20261204T110400` | 0.306 |

### 未标日期

| 目录 | 独立占用 GiB |
|---|---:|
| `/mnt/data2/yangfeihong/auto_open_sandboxes` | 0.671 |
| `/mnt/data2/yangfeihong/auto_open_sandboxes/semantic_sampling_test_deps` | 0.189 |
| `/mnt/data2/yangfeihong/collection_data/artifacts/vlnverse_movable_rooms` | 0.146 |
| `/mnt/data2/yangfeihong/collection_data/artifacts/vlnverse_scene_maintenance` | 0.023 |
| `/mnt/data2/yangfeihong/collection_data/artifacts` | 0.002 |

[完整原始统计](/mnt/data2/yangfeihong/collection_maintenance_records/disk_usage_after_migration_20261204/inventory.json)。
