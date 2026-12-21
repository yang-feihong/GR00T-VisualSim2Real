# 永久禁用：0236 D2 与 0239 D3

生效日期：2026-12-21。用户判定两处门周围物理环境摆放不合理，明确要求以后任何情况下不采用。两门永久退出所有目标选择及回放，不因重新计算开角而自动恢复。

| 门 | 唯一资产 ID | 当前环境问题 | 打开侧 5cm 离线清场后首次接触 |
|---|---|---|---|
| 0236 D2 | `kujiale_0236:f5ffbb108cd7` | 门板撞邻门 D9 上门框 | 3.0625–3.078125° |
| 0239 D3 | `kujiale_0239:af52b876f002` | 门板撞旁侧垂直墙 wall_0010 | 60.453125–60.46875° |

上述接触可由当前视觉网格复现；0239 墙视觉与碰撞厚度均约 140mm。禁用依据是实际环境布置不合理，不是代理碰撞体额外加厚。角度是既有离线试算证据，未应用清场、未修改正式限位。

[查看完整环境及局部图 PDF](/mnt/data2/yangfeihong/auto_open_sandboxes/door_open_angle_all1187_20261221/environment_views_0236_0239_20261221/door_environment_0236D2_0239D3_20261221_zh.pdf)

正式规则及原因保存于[资产库永久禁用名单](/mnt/data2/yangfeihong/vlnverse_scenes/door_assets/permanent_door_exclusions.json)及[仓库机器规则](../gr00t/rl/config/vlnverse/permanent_door_exclusions.json)。[元数据变更审计](/mnt/data2/yangfeihong/vlnverse_scenes/door_assets/permanent_door_exclusions_audit_20261221.json)记录库存及可用数量。

运行时先验证原 1187 条库存身份，再剔除两门，返回 1185 个可用目标。选门器、分组选择、资产解析及原生绑定安装均执行禁用检查，旧目录和旧回放记录不能绕过。优选池与 push/pull 池在原身份验证后统一排除；历史库存、台账和报告保留原义。禁用门的背景几何保留，不裁掉真实障碍来恢复其资格。
