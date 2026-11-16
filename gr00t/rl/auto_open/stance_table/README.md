# AutoOpen 站位表维护

本目录和相邻 `stance_distribution.npz`、`stance_distribution.manifest.json` 是一组主流程依赖。运行时 `JointStanceDistribution` 沿用已发布的表，仅校验表文件与发布清单的SHA256是否一致。源码和输入指纹记录生成时的来源，不作为当前工作区的加载条件。源码、参数或资产发生变化时不自动重算、不阻止沿用；只有用户明确要求重新计算时，才执行建表并发布新表。

## 文件与口径

- `prepare.py`：只读 USD，建立标准门法向坐标系、当前 reset 捕获几何和便携 CAD；不启动仿真。
- `build.py`：复用当前 `pregrasp_pitch_constants`、`solve_grasp_endpoints`、`grasp_followup_pose_family`、共享 IK；执行完整站位网格，逐门分片并汇总。
- `inputs.zip`：集中保存55份原始NPZ/JSON成员，包括25 个门、每个推拉各一例的输入、CAD、机器人模板及来源。主流程不依赖外部实验目录或历史数据集；正常复算直接使用这些维护的输入。`source_metadata` 和原资产路径是来源记录，只有重建输入时才用到原资产。
- `results.zip`：集中保存50门侧 × 9高度的450份NPZ计算分片，以及50份连续高度复核JSON和1份汇总。归档内部保留原成员名、数组类型和全部字段，可审计到每一个站位。
- `validation.py`：检查发布表文件完整性；不检查当前源码或输入是否与生成时一致。
- `visualize.py`：静态图和无需联网的 HTML 联合分布浏览器。

X 为从把手中心沿门法向指向机器人，Y 为沿门板且按门轴侧镜像归一化，yaw 为相对正对门板的角度（度），取与线上相同的映射：`base_y = hinge_side*y`，`base_yaw = pi - hinge_side*radians(yaw)`。Z 向上，距离单位米。

每种推拉方向均为25个门，每个门权重相同；通过率至少95%实际需要至少24/25（96%）。不使用推荐盒或独立边缘分布。高度0.85–1.25m、步长5cm；X=0.45–1.10m，Y=−0.40–0.35m，步长5cm；yaw=−50–50°，步长10°，完整组合2464个。

预计算保留理想站姿：基座高度0.52m、水平、不迈步、不下蹲；参考初始机械臂关节由输入给出；抓取位置噪声为0，pitch 增量1.5°，候选0/5/10/15/20°。已选朝向不改。对不同高度采用整个目标世界竖直平移的等价计算。

判据包括：当前预抓位可达；当前CAD求解的7个有限侧向抓握终点中存在合格可达终点；理想直达伸入路径及压把手/转门/回把手预检采样均可达；从初始固定关节FK到所选预抓位的直线姿态过渡可达。位置残差4mm、朝向残差1e-4、原关节限位均保留；终点保持6mm尖端/门板和共用掌部止挡面条件。

此表是**运动学先验**：不检查房间、机器狗、整臂或路径的场景碰撞，不包含在线避障绕行搜索、狗臂同步、反馈和闭环执行。CAD仅用于构造当前抓握目标及其局部终点约束。线性插值是估计，25样本的96%不意味着每个资产或连续高度的成功保证。这里检查理想目标链的存在性，不是在线 `plan_pregrasp` 对当时实际起点、贪心目标优先级、有限避障路线和噪声的逐例重放。实际每个采样点仍由在线原有场景规划筛选。

## 复算

在项目根目录中，使用安装了项目Torch/CUDA、Warp、OpenUSD的Python；项目根目录及 `gr00t/rl/third_party/visual_wholebody_lowlevel` 加入 `PYTHONPATH`。无需 Isaac Sim 应用或仿真进程。

```bash
python -m gr00t.rl.auto_open.stance_table.build --part 0 --parts 1
python -m gr00t.rl.auto_open.stance_table.build --assemble
python -m gr00t.rl.auto_open.stance_table.validation
python -m gr00t.rl.auto_open.stance_table.visualize --output /mnt/data2/yangfeihong/auto_open_sandboxes/insert_grasp_joint_20261114/stance_table_workspace_artifacts_20261116/figures
```

多GPU可用4个进程分别设 `CUDA_VISIBLE_DEVICES=0/1/2/3`，运行 `--part 0/1/2/3 --parts 4`；所有进程完成后才执行 `--assemble`。工作进程独立写入 `.results_pending/`，汇总阶段校验全部450个分片，原子更新 `results.zip`、表和清单，并清除临时分片。无指纹变化时支持读取归档和临时分片断点续算；指纹变化时必须将原 `results.zip` 和 `.results_pending/` 移到历史版本目录，再从空状态重算，禁止混用分片。不能把不完整结果发布给运行时。

若 reset 捕获几何、资产或机器人模板变化，先重建输入：

```bash
python -m gr00t.rl.auto_open.stance_table.prepare \
  --assets-root /path/to/vlnverse_scenes/door_assets \
  --model-snapshot /path/to/recorded/static_context.pt
```

`--model-snapshot` 提供运行时保存的测量夹爪CAD标定，**只在重建输入时需要**，正常复算不读取该实验文件。`prepare.py` 按`inputs.zip` 中维护的 `sources.json` 选择同一门集，用当前机器人USD和 runtime reset 中的纯几何语句建立输入；没有第二份腕部符号规则或 VLNVerse 专用反号。若 reset 结构变化，AST边界检查会明确报错，需审核输入生成适配，不会自动猜测。用户明确要求按新机器人重算时，需要同步重新导出静态标定，再更新发布表、来源记录及可视化报告。

连续高度的独立复核可以执行 `python -m gr00t.rl.auto_open.stance_table.check_interpolation --part 0 --parts 1`，完成后执行同模块的 `--assemble`。它在每两个高度节点中间重新调用IK，结果保存在 `results.zip` 内的 `interpolation/`，不会用插值值冒充实算值。

## 查询集中结果

归档不依赖实验目录。可以直接使用ZIP工具浏览和提取成员，也可以通过统一读取接口查询：

```python
import json
from gr00t.rl.auto_open.stance_table.result_storage import load_result, read_result

with load_result('case_23_h04.npz') as result:
    print(result['planning_ok'])
print(json.loads(read_result('interpolation/case_23.json')))
```

正常运行只读取相邻的发布表及清单；结果归档用于重算续接、汇总、核查和测试，不进入逐步控制计算。

输入通过 `input_storage.read_input(name)` 或 `load_input(name)` 读取。重建输入时在临时目录准备完整数据，逐成员验证后原子发布 `inputs.zip`，临时目录自动清理。

图表、实验报告与历史对照数据保存在工作区外的 `/mnt/data2/yangfeihong/auto_open_sandboxes/insert_grasp_joint_20261114/stance_table_workspace_artifacts_20261116`，不属于主流程依赖。
