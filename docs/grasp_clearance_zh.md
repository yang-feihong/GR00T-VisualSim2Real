# 抓取资产与采样规则

物体资产统一维护在宿主机 `/mnt/data2/yangfeihong/vlnverse_scenes/pick_assets/`，与场景及 `door_assets/` 共用资产区；容器路径为 `/datasets/vlnverse_scenes/pick_assets/`。基础物体、`.variants/` 和下载源文件均在此目录。默认根目录由 `VLNVERSE_SCENES_ROOT/pick_assets` 确定；源码内原 `gr00t/rl/data/pick_assets` 仅作历史引用的兼容链接，不再维护第二份资产。读取旧元数据时按其实际目录定位USD及碰撞文件，保持已审核USD和历史记录字节不变。

外部和筐内共用唯一的几何预筛：**物体三个原始维度中，至少两个在1.2～9cm闭区间内。** 不再额外限制第三维长度、最短/中间维比例，也不依据夹爪候选、离线支撑面间隙或筐内5mm中心深度排除物体。

- `grasp_size.py`定义统一尺寸判据，导入转换和采样共用；旧离线审计的`enabled=false`不再代表不能参加抓取。
- 2026-12-04将统一尺寸上限由7.5cm调整为9cm，下限仍为1.2cm；导入、采样、方向判断与在线预抓取搜索共用这一上限。至少4个实测细分落稳姿态和完整成功率≥85%的要求继续沿用。
- 模型身份、许可和转换有效性检查仍保留。尺寸合格后还须通过下述受控实验门槛；无手动排除特例。
- 尺寸随机化不使用旧的可抓尺寸库；若随机尺度使物体不满足尺寸条件，使用原始尺度。
- 初始摆姿先等概率抽取审核保存的主要落姿组，再在组内等概率抽取细分姿态，不按能否找到抓取候选筛摆姿；外部和筐内使用相同规则。
- 6mm间隙仍用于具体场景的在线规划和碰撞检查，**不再是物体入库或采样资格条件**。
- 实际场景采样仍检查支撑面、非穿透摆放和机器狗站位；机械臂可达性、接触及持物稳定性由后续规划和执行判断。

下方图册及导入记录来自既有资产版本，用于查外观和来源，不作为当前准入名单。`installed_assets()`包含尺寸合格的评估输入及干扰物；目标名单由`target_asset_eligible()`的尺寸和实验结果共同决定。当前148个已测物体中106个符合目标准入。

<a id="object-benchmark"></a>

## 物体实验准入与复用方法

在尺寸规则之外，目标须有至少4类**实测落稳姿态**，且完整抓取、持有、转移成功／合格实际抓取尝试≥85%。审核阶段维护`gr00t/rl/config/pick/settled_pose_v1/registry.json`，逐资产保存支持类别、实测代表旋转、原始模型指纹、稳定性指标与物理条件；`classes.csv`可直接查看每类朝向。抓取成功率证据见[物体筛选表](pick_current_400seed_validation_zh.md#object-selection)。

姿态审核以原始尺寸和质量，在干净平面上进行GPU批量物理落稳。几何候选仅用于覆盖初始重力方向，每15°覆盖区域用四个8°扰动试放；运行12秒，检查末1秒的位置跨度≤2mm、重力方向跨度≤2°及速度≤1cm/s，并检查落在支撑面上。按原始模型中的有向重力方向以15°分辨率归类，朝下的相反面分开；代表旋转取自实际稳定状态，不使用平均出来但未经实测的旋转。骰子实测为六类；曲面上的连续姿态以角分辨率离散表示。这是有限试放目录，不宣称数学上穷尽所有稳定状态。

**运行时从已审核的主要落姿组中等概率抽取，再在组内等概率抽取具体细分姿态。** 每个物体的分组在资产审核阶段保存；采用形状模板初分组并逐物体核对：圆润外形合为连续朝向组，长杆区分立放／平放，圆瓶圆罐区分两端／侧躺，扁圆形区分正反／侧立，非旋转对称物体区分不同主要支撑面。只对实测存在的组分配概率，不在运行时根据形状临时分组。

轴向规则只用于初分组，最终以支撑方式为准：左右镜像可归同组，侧立与斜靠需要分开。逐物体配置支持显式列出成员；014乐高积木采用`[0] / [1] / [2,3] / [4,5]`四组，各25%。

同一主要落姿有更多细分朝向，不会得到更高总概率。当前148个物体共有471个采样组，保留全部1,506个细分姿态；**组数只用于采样权重，不替代准入中的细分姿态数量**，106个准入物体保持不变。

|物体|主要落姿组与候选采样概率|组内分配|
|---|---|---|
|001汤罐头|正立、倒立、侧躺各1/3|13个侧躺姿态各1/39|
|007记号笔|立放、平放各1/2|1个立放50%；8个平放各6.25%|
|011高尔夫球|一个连续落姿组，100%|33个细分朝向各1/33|
|016圆瓶|正立、侧躺各1/2|1个正立50%；10个侧躺各5%|

这些概率是在已选定该物体后、场景与物理初始化筛选前的候选权重。原有水平朝向与尺寸随机化继续使用；落稳偏离所选细分类时重新布置同一类别。支撑面、遮挡和其他初始化约束会影响最终通过子集的频数，不能把表中概率当作交付数据的保证比例。

[逐物体审核配置](../gr00t/rl/config/pick/settled_pose_v1/sampling_profiles.json)、[运行时分组与概率](../gr00t/rl/config/pick/settled_pose_v1/sampling.json)、[逐姿态概率CSV](../gr00t/rl/config/pick/settled_pose_v1/sampling.csv)统一维护分组依据、成员、总概率和源资产指纹。运行时记录组ID、组概率、组内概率和最终概率；目录缺失或指纹不匹配时要求重新审核。

新资产在姿态审核时，将分组模板、轴向及说明加入`sampling_profiles.json`并核对成员；使用`python -m gr00t.rl.pick.settled_poses.sampling_review`发布分组，缺少逐物体配置时不会默认放行。

新资产先审核姿态，再执行抓取、持有和转移控制实验。控制实验使用目录中**全部类别 × 35/45/55/65cm四个高度 × 四个水平朝向**，不再限制最多四个初始旋转。使用宽平支撑面，无障碍及干扰物，复用当前主流程；确认离面和双侧持有2秒，转移并持有2秒，末尾观察1秒，重力方向变化至少20°。未进入合格抓取尝试的布置、规划和关节余量问题单列。

在带Isaac环境的容器中，从仓库根目录执行（资产ID、输出目录和GPU按实际替换；同一输出目录可恢复已完成批次）：

```bash
python -m gr00t.rl.pick.settled_poses.build plan --assets NEW_ASSET_ID --output datasets/pick/analysis/new_asset_pose_review --batch-size 768
python -m gr00t.rl.pick.settled_poses.build run --plan datasets/pick/analysis/new_asset_pose_review/plan.json --gpus 0,1,2,3
python -m gr00t.rl.pick.settled_poses.build publish --plan datasets/pick/analysis/new_asset_pose_review/plan.json
python -m gr00t.rl.pick.object_benchmark.cli plan --assets NEW_ASSET_ID --output datasets/pick/analysis/new_object_benchmark --seed-start 280000 --batch-size 96
python -m gr00t.rl.pick.object_benchmark.cli run --plan datasets/pick/analysis/new_object_benchmark/plan.json --gpus 0,1,2,3 --slots-per-gpu 4
python -m gr00t.rl.pick.object_benchmark.cli summarize --plan datasets/pick/analysis/new_object_benchmark/plan.json --publish
```

测试入口也可用`python gr00t/rl/scripts/evaluate_pick_objects.py`。plan保存源资产、初始旋转和全部组合；run调用当前生产抓取、IK、接触反馈和转移代码，使用GPU批量环境。准备阶段逐资产序列化不等于逐环境仿真。控制器更新直接反映到后续实验中，不使用冻结主流程；每批记录源码哈希与提交号用于追溯，不要求数值结果完全复现。已有完整批次直接复用；部分异常批次保留证据并报错，避免悄悄覆盖。summarize检查批次完成、输入哈希和试验覆盖后才能发布，保存紧凑逐次CSV与计划，不仅保存通过名单。新增物体不因尚未有成绩而自动放行。

源几何和质量变化需要重新评估；控制流程变化不删除既有基准，但可对受影响对象另建计划重新测量并发布。发布实验结果更新registry；[筛选展示表](../gr00t/rl/config/pick/object_benchmark_v1/admission.csv)与报告是本轮基准快照，后续发布自动更新admission.csv，报告正文统计需同步更新。

<a id="catalog"></a>

## 物体与落稳姿态台账

[打开PDF台账](../artifacts/pick_object_catalog/pick_object_catalog_hybrid_zh.pdf) · [逐物体目录CSV](../artifacts/pick_object_catalog/pick_object_catalog_hybrid_zh.csv)

**227个已审核物体，182个准入、45个未准入；全部2,343类实测落稳姿态，235页。** 先列准入物体，再列未准入物体；每个物体独占一页，PDF目录和书签可点击跳转。

本轮照片重建物体另有[新增79份资产独立台账](../artifacts/pick_object_catalog/pick_object_catalog_photo_models_20261205_zh.pdf)，入库与实测结果见[交付说明](photo_models_library_integration_20261205_zh.md)。原有148个物体的审核与采样记录保持原值。

物体页标出主要落姿采样组的总概率和每个细分姿态的最终概率。

物体页列出中文名称、源资产ID、原始X/Y/Z尺寸、质量、准入状态、完整成功分子／合格尝试分母及落稳类别数。上方保留带真实纹理的正视、右视、俯视和三维等轴视图；下方按采样组排列全部实测旋转，标注细分ID、所属组、最终抽中概率及组内均分数量。灰色支撑面与接触阴影表示落稳位置，红X、绿Y、蓝Z方向标记用于辨认球形、曲面等外观接近的姿态。

同一物体的姿态缩略图采用相同展示窗，图内提供毫米比例尺；不同物体按展示窗缩放，实际大小以尺寸和比例尺为准。名称、尺寸、视角、类别编号均为PDF原生矢量文字，可搜索、复制。曲面连续落姿按15°角分辨率离散归类；抓取成功率的实验覆盖见[筛选基准](pick_current_400seed_validation_zh.md)，与姿态目录的类别数分开记录。

### 重新生成

渲染读取当前原始USD及审核目录，不执行抓取实验，也不更改准入。渲染脚本在Isaac Python环境中运行，依赖`pyrender`、`PyOpenGL`、`freetype-py`和EGL；PDF排版在安装Pillow、reportlab及中文字体的Python环境中运行。

```bash
PYOPENGL_PLATFORM=egl python gr00t/rl/scripts/render_pick_object_catalog.py --output /mnt/data2/yangfeihong/photo_library_integration_20261204/catalog_renders
python3 gr00t/rl/scripts/build_pick_object_catalog_pdf.py --manifest /mnt/data2/yangfeihong/photo_library_integration_20261204/catalog_renders/manifest.json --output /mnt/data2/yangfeihong/collection_data/artifacts/pick_object_catalog/pick_object_catalog_hybrid_zh.pdf --date 2026-12-05
```

生成清单保存每个物体的PDF页码、类别数和源资产指纹；渲染清单逐类保存实测旋转与图像路径。台账文件位于Git忽略的`artifacts/pick_object_catalog/`，生成脚本在`gr00t/rl/scripts/`中维护。


<a id="lightwheel"></a>

## Lightwheel来源与材质

### 当前状态

用户已确认仅用于非商业研究。按外部/背筐统一6mm规则，Lightwheel现有78个启用资产、15类：小物体包76个，KitchenRoom调味罐和瓶盖2个；其中66个有背筐支撑形态。加上48个YCB/GSO资产与11个Extwin资产，默认库共137个资产、59类。这里的准入不等于逐资产闭环物理抓取验证。当前规则与准入证据见[统一抓取间隙](grasp_clearance_zh.md)。

| 来源 | 实际文件 | 完整性 | 当前检查 |
| --- | --- | --- | --- |
| RoboCasa官方分发的Lightwheel小物体包 | 791939656字节 | SHA256 `a1db739b0e80fc4d56d4be27d89dba3aa60000e9648c5607874700e0f14b7955` 已核对 | 968个模型中210个通过粗筛；105个试导入，当前统一6 mm后76个启用 |
| Lightwheel KitchenRoom | 699682909字节 | SHA256 `721fb9e47d09b2c43a7db396c1d63c659e987d5925db0a5e78cf4fd40cd0b0b0` 与官方Git LFS一致 | 已检查6个独立模型，3个进入试导入/准入，当前2个启用 |

### KitchenRoom 初筛

| 独立资产 | X×Y×Z，毫米 | 当前结论 |
| --- | --- | --- |
| SM_P_Flavour_02 | 70.89×70.89×190.93 | 含玻璃瓶身和不同部件材质，当前不转为单一不透明材质，明确拒收 |
| SM_P_Flavour_04 | 55.48×55.48×93.43 | 原始分组及多边形已正确处理；保留三维顶点及单位，通过GPU准入，已启用 |
| SM_P_Flavour_03_Cover | 36.64×36.64×17.47 | 独立瓶盖，补充静态稳定摆姿后通过6 mm检查，已恢复 |
| SM_P_Flavour_03 | 107.13×97.93×305.64 | 超过当前最大尺寸，不缩小救回 |
| SM_P_Jar_01 | 93.29×93.29×112.17 | 初筛通过，但横截面超过当前单凸包资产转换要求，且为空心玻璃罐，不能直接当实心小物体发布 |
| SM_P_Tray_01 | 215.61×325.84×9.12 | 超尺寸且为薄片，不纳入 |

### 边界

- 使用`lightwheel_`前缀，保留来源、归档哈希、CC BY-NC 4.0许可及非商业研究范围，不将镜像站的软件许可误报为资产商用许可。
- 不改推拉门或抓取控制；通过既有`asset.json`、USD、变体和GPU准入进入相同采集链路。
- 单网格导入器对透明、多部件或未烘焙变换显式拒收，不默默丢零件、变材质或改变尺寸。
- 下载、渲染、PDF和逐资产报告保留于Git忽略的`artifacts/lightwheel_acquisition/`及资产数据目录，不提交二进制。

### 已启用类别

| 类别 | 实例数 |
| --- | ---: |
| 鸡腿 | 8 |
| 曲奇面团球 | 10 |
| 奶油奶酪棒 | 1 |
| 热狗面包 | 10 |
| 冰块 | 1 |
| 柠檬瓣 | 1 |
| 棉花糖 | 5 |
| 芥末酱瓶 | 7 |
| 胡椒瓶 | 7 |
| 盐瓶 | 7 |
| 虾 | 1 |
| 调味瓶/罐（KitchenRoom） | 1 |

保留原始尺寸；原尺寸存在支撑面夹取候选后，再分别检查0.95和1.05倍等比变体，只保留通过的变体。透明、空心容器及当前不支持的多部件材质没有强行变成实心单物体。

### 材质、准入与交付

显式指定的源贴图优先；有贴图却没有有效UV的资产拒收，不能将OBJ默认灰色占位图当作真实材质。转换过程保留源几何、UV和材质信息，准入与外观分别检查。

实际USD、碰撞缓存、默认采样池、尺寸变体和背筐过滤使用当前发布库。原离线检查数量记录在[6mm诊断统计](../artifacts/unified_grasp_clearance/summary.json)，不控制当前物体池，源贴图核对见[纹理记录](../artifacts/lightwheel_acquisition/texture_repair.json)。

[当前物体与落稳姿态PDF](../artifacts/pick_object_catalog/pick_object_catalog_hybrid_zh.pdf)展示227个审核资产及全部2,343类落稳姿态，标注准入结果、中文名称、尺寸和比例尺。Extwin来源单列于[资产说明](grasp_clearance_zh.md#extwin)。

### 来源

- [Lightwheel开源资产与署名要求](https://github.com/LightwheelAI/Lightwheel-simready-asset)
- [Lightwheel KitchenRoom及许可](https://github.com/LightwheelAI/Lightwheel_Kitchen)
- [RoboCasa官方分发清单，固定提交](https://github.com/robocasa/robocasa/blob/be22d659b02db8f6d7f3a3c3edc742934fdcbaae/robocasa/models/assets/box_links/box_links_assets.json)


<a id="extwin"></a>

## Extwin来源与转换

### 结论

已实际接入。通过官网公开API查到8类、301个目录实例，按每类固定取3个公开模型下载，共24个，未按实验seed或抓取结果定制选样。按[外部/背筐统一6mm间隙](grasp_clearance_zh.md)，当前11个进入默认采样池。未进行逐资产闭环物理抓取验证。

| 已启用类别 | 实例数 | 资产 |
| --- | ---: | --- |
| 柠檬 | 3 | `extwin_lemon_001/002/003` |
| 小瓶 | 2 | `extwin_bottle_030/032` |
| 肥皂 | 2 | `extwin_soap_001/002` |
| 魔方 | 2 | `extwin_rubik_cube_001/002` |
| 洗发水 | 2 | `extwin_shampoo_001/003` |

该批次原先按凹槽/支撑面候选筛选的结果仅作诊断保留；当前两类任务统一按本文开头的尺寸条件选物体，不再要求离线候选通过。

### 首批原始尺寸示例

按USD的米制单位及所有父级世界变换计算包围盒，未缩放。样本均为单网格，API标记无关节，实际遍历也未发现关节。

| 类别 | 目录实例数 | 样本 | X×Y×Z，毫米 | 三角面 | 尺寸初筛 |
| --- | ---: | --- | --- | ---: | --- |
| 苹果 | 62 | apple_001 | 77.24×82.09×63.54 | 499994 | 通过 |
| 梨 | 37 | pear_001 | 86.47×83.99×71.53 | 499994 | 通过 |
| 橙子 | 37 | orange_001 | 78.18×75.73×87.06 | 502228 | 最小轴75.73 mm超过当前75 mm门槛 |
| 柠檬 | 32 | lemon_001 | 56.03×55.75×64.49 | 499996 | 通过 |
| 小瓶 | 26 | bottle_001 | 66.66×66.14×216.30 | 87096 | 通过 |
| 洗发水瓶 | 38 | shampoo_001 | 41.22×61.81×172.38 | 69416 | 通过 |
| 肥皂 | 37 | soap_001 | 62.30×107.93×34.52 | 500118 | 通过 |
| 魔方 | 32 | rubik_cube_001 | 57.47×57.56×57.29 | 499994 | 通过 |

这些只是每类第一个样本的原始尺寸，不能把尺寸初筛当作夹爪准入结果。例如`bottle_001`尺寸初筛通过但GPU准入未通过，实际启用的是更细的`bottle_030/032`。类别内保留独立原始扫描外观及通过准入的0.95/1.0/1.05倍变体。

### 转换与验证

- 保留世界变换、米制比例、面角UV、UV节点（包括源模型1000倍UV缩放）和原始RGB贴图；纹理逐像素与原始USD引用图像核对。不支持的额外材质贴图明确拒收，不静默丢弃。
- 稠密模型先按位置和UV无损重索引，再离线纹理感知减面，统一从20k/40k/80k面预算中选择满足误差约束的最小版本。每方向最多8192个表面采样点，双向抽样表面误差及包围盒尺寸差均要求不超过0.5 mm。
- 仍复用现有单凸包刚体资产和材质随机化机制，不宣称保留作者的SDF碰撞、所有PBR参数、实测质量或真实摩擦。质量明确记录`configured_not_measured`。源文件与依赖哈希全部保留，可重建。
- 本轮全部13个新资产（含KitchenRoom的2个）通过四视角纹理/几何对照：轮廓IoU最低0.99524，RGB平均绝对差最大2.57/255；此对照是未减面的已转换源纹理网格与实际导出资产，不是原生USD渲染器像素等价声明。
- 新资产最大碰撞凸包2689个顶点，未超过10000点；所有复杂转换在离线完成，没有加入控制/规划热路径。接触及凹槽准入复用既有GPU内核，不修改推拉门、控制器或任务验收。
- 已核对默认采样池、背筐过滤、变体缓存及纹理引用。每类仍由标准接口选择一个实例，同类增加实例不会按数量提高该类采样概率。
- [逐资产准入结果](../artifacts/asset_expansion/admission_results.json)、[实际库验证](../artifacts/asset_expansion/verification.json)、[外观对照](../artifacts/asset_expansion/appearance/report.json)。
- 离线转换额外依赖见`gr00t/rl/pick/requirements-assets.txt`；采集已安装资产无需加载这些转换依赖。

### 许可与来源

官网官方插件README对资产声明CC BY-NC 4.0，用户已经确认非商业研究。Hugging Face元数据标记为CC BY 4.0，但正文仍写CC BY-NC 4.0；本次按更严格的非商业条款处理，不视为获得商业授权。

- [资产网站](https://synthesis.extwin.com/#/home)
- [官方插件及资产许可说明](https://github.com/Extwin-Synthesis/Synthesis-Assets-Explorer)
- [官方Hugging Face说明，仓库本身不含模型文件](https://huggingface.co/datasets/Extwin/Synthesis-Sim-Ready-Assets)
- [公开分类接口](https://synthesis-server.extwin.com/api/Global/GetCategoryList)
- [本地逐样本原始URL及测量结果](../artifacts/extwin_acquisition/inventory.json)

所有下载、API响应及检查产物均在Git忽略的`artifacts/extwin_acquisition/`，本文件仅保留轻量说明。
