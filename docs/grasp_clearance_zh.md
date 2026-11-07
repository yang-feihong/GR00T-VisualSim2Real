# 抓取资产与准入手册

本页相关章节：

- [当前物体图册](#catalog)
- [Lightwheel来源与材质](#lightwheel)
- [Extwin来源与转换](#extwin)

外部抓取和背筐抓取统一使用`gr00t/rl/pick/grasp_clearance.py`中的`GRASP_CLEARANCE_M = 0.006`。准入、在线抓取规划、站位筛选和诊断探针使用同一值。

变体缓存键包含该公共阈值，避免复用旧标准的缓存。显式非默认间隙仅可用于诊断，不能发布默认准入库。

## 当前资源

- 当前137个实例、59类，背筐池119个实例。
- Lightwheel 78个（RoboCasa小物体包76个、KitchenRoom调味罐和瓶盖2个）、Extwin 11个、YCB 20个、GSO 28个。
- 共1532个合格尺寸形态、136个检查未通过的尺寸形态，已检查尺寸均有准入记录。仅将有合格证据的尺寸与摆姿写入采样，不扩大原有缩放范围，不缩小超尺寸物体来救回。
- 使用已有摆姿及6mm背筐准入证据；需要补充时，以GPU计算凸包重心向支撑三角面的投影，提出最多32个相隔20°的静态稳定摆姿，再复用原抓取候选检查。不按实验seed设计候选。不将静态稳定性冒称动态摆姿概率。
- 接触云按8192点分块并归并全局极值与接触统计，保留完整几何点。没有新增在线CPU核心计算或逐环境控制循环。
- [逐实例结果及当前统计](../artifacts/unified_grasp_clearance/summary.json)、[原始输入及回查日志](../artifacts/unified_grasp_clearance/)。

## 仍未通过的实例

下表是在已查摆姿和补充静态支撑面候选中，已经满足凹槽、对向接触及水平夹持检查时，能够达到的最大预测支撑面间隙。四者均未达到6 mm；这是有限候选检查的结论，不是物理上绝对不可抓的证明。同类别其他实例均保留。

| 实例 | 已查尺寸数 | 最佳预测间隙 | 阻断条件 |
| --- | ---: | ---: | --- |
| `lightwheel_CreamCheeseStick005` 奶油奶酪条 | 2 | 4.746 mm | 支撑面间隙不足6 mm |
| `lightwheel_LemonWedge006` 柠檬瓣 | 1 | 0.705 mm | 支撑面间隙不足6 mm |
| `lightwheel_LemonWedge010` 柠檬瓣 | 3 | 5.353 mm | 支撑面间隙不足6 mm |
| `lightwheel_SugarCube002` 方糖 | 3 | 5.130 mm | 支撑面间隙不足6 mm |

[逐实例尺寸状态](../artifacts/unified_grasp_clearance/recovery/publication.json)、[未通过条件及数值](../artifacts/unified_grasp_clearance/recovery/exclusions.json)。资产文件均保留，没有删除素材。

当前PDF为137个基础资产、12页、约5.7 MB；每页4行3列，末页5个，其余留空。按来源和类别排序，中文说明，统一比例、位图物体和矢量文字。此处仍是几何准入，不是新的闭环成功率实验。


<a id="catalog"></a>

## 当前物体图册

[当前PDF：物体位图、中文矢量文字，约5.7 MB](../artifacts/pick_object_catalog/pick_object_catalog_hybrid_zh.pdf)

当前按外部/背筐统一6 mm间隙更新，共137个资产、59个类别、12页；每页4行3列，末页5个、其余留空。每个物体包含正视、右视、俯视和三维等轴斜视图，A3原尺寸全册统一比例1:6.5。包括78个Lightwheel资产（含KitchenRoom调味罐和瓶盖2个）和11个Extwin资产；不包括当前未通过的4个实例。准入规则和完整复核证据见[统一抓取间隙](grasp_clearance_zh.md)。

排序先按原始来源：YCB、GSO、光轮Lightwheel/RoboCasa小物体包、光轮Lightwheel/KitchenRoom厨房包、Extwin。每个来源内按中文类别归组、同类别按原实例编号排序。每个物体标注中文类别、原始来源、原始尺寸和中文视角名，保留英文资产编号供回查；不把不同来源的同类别混排。

物体视图保留实际模型的纹理，以位图嵌入；名称、尺寸、视角标签和比例尺均为原生矢量文字与线条，可选择、复制。位图区域不包含截图文字。视角沿资产原始坐标系，不代表语义上的正面。

图册展示当前启用且通过形状筛选的基础资产，不枚举连续随机缩放、调色，不表示每个资产都已通过物理抓取验证。

### 按形状分类

[形状分类PDF（14页）](../artifacts/pick_object_catalog/pick_object_catalog_shape_classified_zh.pdf)；[逐物体CSV](../artifacts/pick_object_catalog/pick_object_catalog_shape_classified_zh.csv)。保留原137个资产的四视图，首页列出全部未归类项及尺寸比例。

按基础资产原始尺寸从小到大记为a≤b≤c，使用未四舍五入的数据；“接近”取比例<2，“偏长/偏短”取比例≥2。

| 分类 | 条件 | 数量 |
| --- | --- | ---: |
| 长物体 | b/a<2 且 c/b≥2 | 46 |
| 方物体 | c/a<2 | 64 |
| 扁物体 | b/a≥2 且 c/b<2 | 6 |
| 未归类 | 其余 | 21 |

当前21个未归类项均为c/a≥2、b/a<2、c/b<2的过渡形状；不代表资产不可抓。该分类未修改任务资产准入或抓取控制。分类JSON、资产快照和生成脚本与PDF存放于同目录。

图册及生成清单存于Git忽略的 `artifacts/pick_object_catalog/`。本页维护当前137资产图册的说明和链接；二进制文件需要随数据环境提供或重新生成。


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

实际USD、碰撞缓存、默认采样池、尺寸变体和背筐过滤使用当前发布库。准入数量以[统一6mm统计](../artifacts/unified_grasp_clearance/summary.json)为准，源贴图核对见[纹理记录](../artifacts/lightwheel_acquisition/texture_repair.json)。

[当前四视图PDF](../artifacts/pick_object_catalog/pick_object_catalog_hybrid_zh.pdf)展示137个资产、12页，每页4行3列，中文矢量说明和统一比例尺。Extwin来源单列于[资产说明](grasp_clearance_zh.md#extwin)。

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

未启用样本受尺寸门槛或凹槽/支撑面联合候选限制。默认池包含已通过静态稳定摆姿与6mm间隙检查的实例，不通过缩小超尺寸物体或放宽间隙增加准入数量。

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
