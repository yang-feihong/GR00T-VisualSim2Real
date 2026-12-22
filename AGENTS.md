# VLNVerse 资产任务规则

处理 VLNVerse 门、碰撞体、开角、场景和部署任务前，先阅读 [当前资产使用规则](docs/vlnverse_current_asset_policy_zh.md) 和 [机器规则](docs/vlnverse_asset_policy.json)。

- 只用 `door_assets/runtime_doorways.json` 解析的当前修复资产及当前组合场景中启用的碰撞几何。已接受修订是 bug 修复，不是两套并列有效版本。
- 未经用户明确要求调查历史，不分析或展示修复前错误几何；不重新激活被替换的源门子树，不以旧 CAD 干涉否决当前分析或部署。
- 不按目录名删除中间层；保留当前 USD 实际引用的依赖。当前资产缺失时解决解析问题，不回退旧几何。
- 当前资产如有新问题，针对当前组合场景诊断并修复。真实机械限位未知不能作为使用旧错误几何的理由。

资产库宿主机位置：`/mnt/data2/yangfeihong/vlnverse_scenes/door_assets/`；库内 `README.md`、`ASSET_POLICY.json` 记录同一规则。

- 永久禁用目标：`kujiale_0236:f5ffbb108cd7`（0236 D2，撞邻门 D9 上框）和 `kujiale_0239:af52b876f002`（0239 D3，撞旁侧墙）。任何分析选样、采样、部署、训练、采集或回放不得采用；显式 ID／历史记录无例外。见 `permanent_door_exclusions.json`（仓库：`gr00t/rl/config/vlnverse/permanent_door_exclusions.json`）。保留场景背景几何及后续修复。

<!-- scoped-asset-derived-reuse -->
- 门框净空／门角修订仅修改授权范围。派生计算按对象有效碰撞体、世界变换及算法规则是否变化来失效；无变化的对象复用已验证结果，不因场景根哈希改变就重新计算无关物体。复用必须保留原结果的来源身份及未变化证明，不把旧回执直接改名为新测量。
<!-- /scoped-asset-derived-reuse -->

<!-- current-opening-clearance-revision -->
- 当前追加修订：`20261221_opening_clearance5cm_angles_v1`。正式组合已含打开侧总5cm净空、宽度每侧一门厚；1185扇合法门按本轮计算值保存逐门最大开角。只从正式目录和当前USD组合读取限位，不采用祖先独立机构中的90°或旧半门厚回执覆盖当前资产。后续修改继续追加，保留依赖、策略与可回滚证据。
<!-- /current-opening-clearance-revision -->
