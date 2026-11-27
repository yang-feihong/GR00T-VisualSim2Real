# 完整取放输入独立生成：修复与验证

日期：2026-11-25。范围仅为两个取放方向的输入生成、输入分发及准备重试；未修改抓取、放置候选搜索、路径规划或验收算法，未启动完整取放采集，未操作远程任务。

## 根因与审计结论

11月24日15:08那轮使用了临时实验脚本构造的 manifest：保留历史筐内 seed7 的睫毛膏纸盒，又从历史外部 seed7 的果汁包装输入中复制 `external_support`。相同 seed 不代表两个独立任务选择相同物体。

正常的 `prepare_transfer_batch` 原本已经能在本轮内确定目标资产，调用共享外部支撑/出生采样函数，再为同一资产生成筐内布局；它不需要先运行另一条外部抓取 episode。不能将函数名 `prepare_external_batch` 理解为读取历史外部抓取实验：它是当前任务使用的采样函数。

实际缺口是：

1. 正常 manifest 导入直接信任拼接后的字段，没有核对外部目标当初针对哪件物体生成。
2. 导入筐内完整取放输入后，还会重新选择机器人起点并搬动筐内物体，却继续保留未知来源的外部目标，形成另一条区别于正常完整任务生成的入口。
3. 外部初始化重试更新外部目标时，原代码从重采样的临时 placement 构造目标描述，随后才恢复 episode 原 seed。增加任务归属后，必须先恢复原 seed，再给新目标记录归属，避免把采样随机 seed 当成 episode 身份。

## 已修改

|位置|最终行为|
|---|---|
|[transfer_inputs.py](../gr00t/rl/pick/transfer_inputs.py)|定义目标身份：名称、变体、尺寸、USD及碰撞顶点/面文件SHA-256。外部目标记录本轮seed、房间、目标身份；身份记录与可变资产字典独立，避免被原地修改一起改变。|
|[transfer_preparation.py](../gr00t/rl/pick/transfer_preparation.py)|外部目标由本轮采样结果生成时记录任务归属；筐内布局生成后核对最终目标几何与选点时相同。删除导入历史筐内取放后单独重新初始化的分支实现。|
|[prepare_batch.py](../gr00t/rl/pick/prepare_batch.py)|正常完整取放输入必须是同一任务、同一目标几何的完整输入。没有归属记录的旧拼接输入、跨seed/房间/几何输入明确拒绝；不读取其他episode来补字段。命令行操作与输入操作不一致也拒绝，避免用pick_only参数绕过检查。显式`--replay`保留历史恢复。|
|[task_initialization.py](../gr00t/rl/pick/task_initialization.py)|外部输入重采样沿用本轮目标资产；先恢复原episode seed，再生成新外部目标描述。采样随机seed仍单独保存。|
|[object_benchmark/prepare.py](../gr00t/rl/pick/object_benchmark/prepare.py)|受控实验仍能用自身显式配置独立构造完整输入，并从同一资产生成外部目标描述；不借用历史任务。|

没有通过扫描历史目录寻找匹配物体，也没有从其他episode补放置目标。正常生成入口及显式完整配置保留；历史拼接输入不被静默“修好”后继续采集。正常任务的同轮完整快照可以继续用于多GPU分发。

## 入口与重试审计

|链路|检查结果与处理|
|---|---|
|`run_auto_open.sh` → `scene.prepare_shared_rank` → `prepare_batch`|正常准备传入本轮seed、方向、操作、场景/资产等显式配置。没有默认查找历史外部抓取的代码；显式manifest经过新的完整输入校验。|
|`prepare_transfer_batch` 的两个方向|共享本轮选定的一个目标资产。筐内方向将这个资产放入筐内布局，外部方向以它作为外部抓取目标。外部支撑描述与最终目标几何一致。|
|按场景预生成输入、场景亲和分发|分发完整输入快照，不以另一个任务的seed补数据；快照正常导入须通过归属校验。|
|外部初始化重试|固定目标资产，重新采样位置；原episode seed与重试随机seed分开。新增测试覆盖这一点。|
|筐内布局重试|只对本轮已有目标和干扰物重新采布局，按名称映射回原目标，不引入其他任务资产；真实批量重试核对几何身份与外部目标未改变。|
|相机回放、`REUSE_CANONICAL_ROOT`恢复|用于显式回放或同一官方工作流恢复，不是从另一条任务生成新输入。显式历史回放不要求旧数据补写新格式。|
|旧临时实验脚本|其错误发生在manifest拼接。未改写历史脚本和冻结证据；这些旧拼接输入在当前正常导入入口会明确拒绝，不能再静默复现该错误。|

## 独立准备验证

使用真实房间 `kujiale_0094`、原有采样条件。单seed为7，批量为0–49。验证容器禁用网络，不挂载任何历史实验目录；只挂载当前代码、场景/资产资源和本次验证输出。额外注册文件读取审计，禁止读取 `auto_open_sandboxes` 和 canonical历史数据路径。

验证分别直接调用完整任务准备函数、通过实际`prepare_batch.main()`命令行解析入口执行。整个过程未启动`SimulationApp`或物理采集。

|方向|单独seed7|批量0–49|单独seed7与批量中的seed7|
|---|---:|---:|---|
|筐内取 → 外部放|1/1准备成功|48准备成功，2明确拒绝|完整输出一致|
|外部取 → 筐内放|1/1准备成功|48准备成功，2明确拒绝|完整输出一致|

- 两个方向的48对成功输入，目标资产完整描述及外部支撑描述逐对完全相同，包括变体、尺寸和网格指纹。
- seed35、36均以`No valid initial scene in GPU placement batch`拒绝，没有替换seed或放宽采样条件。
- 历史文件读取次数为 **0**。
- 筐内48个成功输入执行一次真实布局重采样：47个成功、1个没有有效布局；47个成功结果的目标身份和外部目标均保持不变。这里的“重试”仅执行输入生成，不运行物理仿真。
- 本次正常生成的seed7目标为`lightwheel_Juice012`，两端一致；没有导入原失败实验的纸盒或果汁位置。seed是随机输入，不是历史实验索引。

上述数量是**输入准备结果，不是抓取或完整取放成功率**。真实房间验证使用了一个显式指定房间；并不据此声称所有房间均完成验证。

## 自动测试

相关测试最终 **116项通过**，覆盖：两个方向的本轮生成、跨任务/跨几何导入拒绝、同名不同形状、网格字节变化、身份快照不随原资产字典原地变化、完整输入导入、显式历史回放、操作不匹配、世界坐标往返、外部重试seed归属，以及现有资产生成、筐内准备、出生检查、任务初始化和取放行为回归。

测试没有放宽历史断言以接受跨物体拼接。旧的“历史筐内输入导入后重新定位”测试改为验证新的完整输入导入约束；纯抓取与显式回放仍保留原行为。

## 证据

- [准备函数审计](/mnt/data2/yangfeihong/auto_open_sandboxes/report_assets_20261126/pick_place_independent_inputs_20261125/preparation_audit.json)
- [命令行入口审计](/mnt/data2/yangfeihong/auto_open_sandboxes/report_assets_20261126/pick_place_independent_inputs_20261125/cli_preparation_audit.json)
- [100条批量输入的目标身份与拒绝记录](/mnt/data2/yangfeihong/auto_open_sandboxes/report_assets_20261126/pick_place_independent_inputs_20261125/batch_target_identity_audit.json)
- [准备验证容器参数](/mnt/data2/yangfeihong/auto_open_sandboxes/report_assets_20261126/pick_place_independent_inputs_20261125/preparation_command.json) · [入口验证容器参数](/mnt/data2/yangfeihong/auto_open_sandboxes/report_assets_20261126/pick_place_independent_inputs_20261125/cli_command.json)
- [测试输出](/mnt/data2/yangfeihong/auto_open_sandboxes/report_assets_20261126/pick_place_independent_inputs_20261125/tests.log) · [实现文件SHA-256](/mnt/data2/yangfeihong/auto_open_sandboxes/report_assets_20261126/pick_place_independent_inputs_20261125/source_sha256.json)
- 原始本轮准备输入与验证程序：`/tmp/transfer-input-independent-20261125/`，其中`cli/{basket,external}/{single,batch}/prepared.json`为实际入口输出。

本次未解决、也未修改的另一个问题：放置时改变释放朝向或采用水平备用偏移后，外部桌面是否充分承托，仍属于放置候选生成/验算逻辑。不能把输入身份修复说成已解决该问题，也没有重新采集或覆盖11月24日的历史结果。
