# 本轮照片模型入库、落稳分类与抓取准入交付

日期：2026-12-05；模型源批次：2026-12-04。

**31个源物体、79份资产已安装到现有抓取物品库。其中76份通过当前目标准入，3份保留为库内未准入资产。** 基础几何16个源物体含64份外观版本，水果12款，易拉罐、水瓶、玩具3款。原有148款的审核记录、成功分子／分母和采样配置保持原值。

## 1. PDF与台账文件

- [本轮新增物体台账PDF](/mnt/data2/yangfeihong/collection_data/artifacts/pick_object_catalog/pick_object_catalog_photo_models_20261205_zh.pdf)：79份资产，837类实测落稳姿态，83页。
- [与原有物体合并的完整台账PDF](/mnt/data2/yangfeihong/collection_data/artifacts/pick_object_catalog/pick_object_catalog_hybrid_zh.pdf)：227款，2,343类实测落稳姿态，235页；其中182款准入、45款未准入。
- [本轮逐资产准入CSV](/mnt/data2/yangfeihong/photo_library_integration_20261204/new_assets_admission.csv)及[完整PDF目录CSV](/mnt/data2/yangfeihong/collection_data/artifacts/pick_object_catalog/pick_object_catalog_hybrid_zh.csv)。

两份PDF沿用原有A3版式、可点击目录和书签，每款一页；页内包含中文名称、英文资产ID、原始模型尺寸、质量、抓取成功分子／合格实际尝试分母、四视图，以及全部细分落稳姿态、采样组和最终概率。物体页按准入、未准入排序。新模型、贴图、渲染图片与PDF均保存在Git工作区外。

## 2. 入库位置与运行时接入

现有库：`/datasets/vlnverse_scenes/pick_assets/`；宿主机路径：`/mnt/data2/yangfeihong/vlnverse_scenes/pick_assets/`。新增目录采用ASCII小写与下划线，分别以`photo_base_`、`photo_fruit_`、`photo_product_`开头，与已有YCB、GSO、Lightwheel、Extwin资产并列。

[批次清单](../gr00t/rl/config/pick/photo_models_20261204/manifest.json)保存全部79个资产ID、31个源物体映射、原始模型包围盒、材质版本与来源指纹。现有采样器读取同一库；通过准入的资产可作为抓取目标，未准入资产不绕过既有规则。语义类别使用自然的物体名称，物体ID与语义类别分别保存。

每个新增资产具备`asset.json`、自带材质引用的`object.usda`、规划边界`collision_support.npy`／`collision_faces.npy`、独立凸块`collision_parts.npz`及源记录。水瓶、易拉罐与玩具保留分部件材质。

U形拱口、中空管、香蕉内弯与玩具凹口没有被整体凸包填平：物理碰撞采用原有复合凸块，规划网格使用这些凸块的CSG并集外边界，去除内部重复面。基础圆柱的解析碰撞体统一为64边凸网格，源半径下表面偏差小于0.03mm，物理与规划均使用该入库几何。变体生成同时变换全部外观、碰撞块、法线、质心及惯量，保留原生材质；缓存键包含原始物理源指纹。

## 3. 预处理与实测依据

落稳共执行5,160次试放，新增837类。使用当前12秒平面物理落稳、0.005秒步长、末1秒静稳窗口、2mm位移跨度、2°重力方向跨度、1cm/s速度及15°分类分辨率。代表旋转均取自实际静稳端点。分组逐物体核对；先等概率选主要姿态组，再在组内等概率选实测细分类。

新增目录已发布到[落稳注册表](../gr00t/rl/config/pick/settled_pose_v1/registry.json)、[分类CSV](../gr00t/rl/config/pick/settled_pose_v1/classes.csv)、[逐物体分组](../gr00t/rl/config/pick/settled_pose_v1/sampling_profiles.json)与[运行时采样配置](../gr00t/rl/config/pick/settled_pose_v1/sampling.json)。

抓取审核在冻结代码与固定原始尺寸、质量下，按全部实测细分类 × 4个支撑高度 × 4个朝向执行，共13,392个条件；合格实际尝试12,514次，完成抓取、持有与转移12,245次。逐资产分数按本资产的实际合格尝试计算；本批总计不替代逐资产门槛。

准入仍使用当前规则：原始三维至少两维在1.2～9cm闭区间、至少4类实测落稳姿态、完整抓取／持有／转移成功率≥85%。[准入注册表](../gr00t/rl/config/pick/object_benchmark_v1/registry.json)与[逐物体筛选表](../gr00t/rl/config/pick/object_benchmark_v1/admission.csv)已按实测发布。香蕉只有3类实测落稳姿态，因此维持未准入；未通过的资产没有人为补类别或改分数。

本轮重建模型统一使用50g占位质量，尚未称重；结果针对该仿真质量及当前摩擦参数。水果恢复未压扁形态，目录名尺寸是实拍参考，本页原始尺寸指入库模型尺寸。水瓶在USD使用PreviewSurface透明度回退，PDF采用该预览材质，未显示真实光线折射；GLB原交付的透射材质仍在源模型目录中。

## 4. 按31个源物体汇总

同一源物体的多个迷彩版本分别保存审核结果；完整79行见CSV和PDF。姿态数、采样组数的范围为该源物体各外观版本的实测范围。

| 源物体 | 版本数 | 准入版本 | 入库XYZ尺寸mm | 细分类数 | 采样组数 |
| --- | ---: | ---: | --- | ---: | ---: |
| U型_迷彩_16x4x8cm | 7 | 7/7 | 160 × 40 × 80 | 6 | 4 |
| U型_黑_16x4x8cm | 1 | 1/1 | 160 × 40 × 80 | 6 | 4 |
| 半圆_迷彩_8x4x4cm | 7 | 7/7 | 80 × 40 × 40 | 4 | 3 |
| 半圆_黑_8x4x4cm | 1 | 1/1 | 80 × 40 × 40 | 4 | 3 |
| 大圆柱_迷彩_4.5x4.5x16.5cm | 7 | 7/7 | 45 × 45 × 165 | 15～17 | 2 |
| 大圆柱_黑_4x4x16cm | 1 | 1/1 | 40 × 40 × 160 | 16 | 2 |
| 大长方体_迷彩_7.5x7.5x26cm | 7 | 7/7 | 75 × 75 × 260 | 6 | 6 |
| 大长方体_黑_4x4x16cm | 1 | 1/1 | 40 × 40 × 160 | 6 | 6 |
| 小圆柱_迷彩_4x4x8cm | 7 | 7/7 | 40 × 40 × 80 | 15～18 | 2 |
| 小圆柱_黑_4x4x8cm | 1 | 1/1 | 40 × 40 × 80 | 18 | 2 |
| 小长方体_迷彩_4x4x8cm | 7 | 7/7 | 40 × 40 × 80 | 6 | 6 |
| 小长方体_黑_4x4x8cm | 1 | 1/1 | 40 × 40 × 80 | 6 | 6 |
| 直角三角形_迷彩_16x8x7cm | 7 | 7/7 | 160 × 80 × 70 | 5 | 5 |
| 直角三角形_黑_16x8x7cm | 1 | 1/1 | 160 × 80 × 70 | 5 | 5 |
| 等腰直角三角形_迷彩_8x8x5.5cm | 7 | 7/7 | 80 × 80 × 55 | 5 | 5 |
| 等腰直角三角形_黑_8x8x5.5cm | 1 | 1/1 | 80 × 80 × 55 | 5 | 5 |
| 无花果_5x4.5x6.5cm | 1 | 1/1 | 54 × 52 × 72 | 23 | 2 |
| 木瓜_12x7x5cm | 1 | 1/1 | 120 × 74 × 66 | 12 | 1 |
| 柿子_7x7x6cm | 1 | 1/1 | 75 × 73 × 63 | 34 | 1 |
| 桃子_5x4x6.5cm | 1 | 1/1 | 74 × 67 × 72 | 31 | 1 |
| 梨_6x5x9cm | 1 | 1/1 | 64 × 61 × 95 | 13 | 2 |
| 橘子_7x6.5x6cm | 1 | 1/1 | 70 × 70 × 65 | 34 | 1 |
| 石榴_6x6x7cm | 1 | 1/1 | 68 × 68 × 75 | 38 | 1 |
| 芒果_12x5x4.5cm | 1 | 1/1 | 120 × 57 × 51 | 11 | 1 |
| 苹果_亮红_6x5.5x6cm | 1 | 1/1 | 67 × 65 × 64 | 33 | 1 |
| 苹果_深红_5x4.5x8cm | 1 | 1/1 | 63 × 60 × 80 | 20 | 1 |
| 苹果_青_5x5x6.5cm | 1 | 1/1 | 62 × 61 × 68 | 35 | 1 |
| 香蕉_13.5x3x3cm | 1 | 0/1 | 145 × 62.1 × 30 | 3 | 3 |
| 塑料水瓶_5x5x17cm | 1 | 0/1 | 55 × 55.1 × 172.1 | 7 | 3 |
| 易拉罐_6.5x6.5x9cm | 1 | 1/1 | 65 × 65 × 98.7 | 15 | 3 |
| 玩具_21x4.5x4.5cm | 1 | 0/1 | 235.9 × 45.7 × 45.7 | 11 | 2 |

### 未准入资产及原因

| 资产 | 实测落稳类 | 完整成功／合格实际尝试 | 成功率 | 原因 |
| --- | ---: | ---: | ---: | --- |
| 香蕉_13.5x3x3cm (`photo_fruit_banana`) | 3 | 47/48 | 97.92% | 仅3类实测落稳姿态，少于4类门槛 |
| 百岁山348mL水瓶 (`photo_product_bottle`) | 7 | 92/110 | 83.64% | 成功率低于85%门槛 |
| 玩具长柄 (`photo_product_toy`) | 11 | 143/175 | 81.71% | 成功率低于85%门槛 |

三款均已安装到统一库，保留源模型、落稳分类与抓取证据；当前默认目标采样不启用。水瓶和玩具的成绩为本轮原始模型尺寸、50g占位质量及当前抓取控制器下的实测结果。


## 5. 验证、修复与复现

79份资产及其尺寸／旋转变体逐一通过检查：规划网格闭合且绕序一致，物理凸块数量保持，全部贴图可解析，外观与全部碰撞块的变换和规划边界一致；质量参数随几何仿射变换保持对应。相关57项回归测试通过，覆盖拱口空腔、BVH复用、质量／惯量变换和合法零帧初始化失败。

批量落稳预初始化改为分散出生，避免复合物体临时重叠造成接触缓存溢出；抓取初始化修复了复用现有BVH时写入只读属性的问题；审核解析器明确识别合法的零帧布置失败，不把它计入实际抓取分母。受影响的无效基础设施运行保留在外部归档中，最终证据只使用无基础设施错误的完整批次。

审计总目录：[/mnt/data2/yangfeihong/photo_library_integration_20261204](/mnt/data2/yangfeihong/photo_library_integration_20261204)。其中`delivery_summary.json`、`library_validation.json`、`frozen_source_manifest.json`记录物体结果、几何检查与冻结代码／策略权重指纹；`benchmark/plan_repartitioned.json`与原始计划的13,392个条件逐项相同，仅调整GPU分批；全部原始控制与分析记录保留。

```bash
# 在具备USD与离线转换依赖的Isaac Python环境中安装本批；已安装且源匹配时复用。
python -m gr00t.rl.scripts.install_photo_pick_assets --source-root /mnt/data2/yangfeihong --output /mnt/data2/yangfeihong/photo_library_integration_20261204
# PDF使用仓库既有生成器和已完成审核的渲染清单。
python3 gr00t/rl/scripts/build_pick_object_catalog_pdf.py --manifest /mnt/data2/yangfeihong/photo_library_integration_20261204/catalog_renders/manifest_new.json --output /mnt/data2/yangfeihong/collection_data/artifacts/pick_object_catalog/pick_object_catalog_photo_models_20261205_zh.pdf --date 2026-12-05
```
