# 门场景随机化

当前规则适用于推门与拉门；本轮只修改材质、光照与初始位姿，不改变开门阶段控制和任务验收。

## 当前规则

- 门板加入橡木、胡桃木、桃花心木、桦木、樱桃木、胶合板、胡桃木贴皮和金属门8类现有MDL材质，保留随机纯色漆；资源和贴图路径已核查。
- 每个seed固定一盏环境光（强度300–1800）和前后两盏矩形灯（各500–5000），色温3000–7500K；矩形灯的位置、倾斜和yaw随机。单个episode内不闪变，光照/阴影只作用于本环境，快照保存并恢复实际属性、链接和元数据。相机曝光不变。
- 机械臂以middle preset为中心，各关节独立均匀随机±0.25rad并受关节限位约束；先固定真实关节姿态，再筛选站位。
- 候选以门中点为圆心，保持当前侧，半径均匀取0–3m（r=3u），极角均匀覆盖当前侧半圆，yaw均匀覆盖−180°至180°。固定相机基准为trunk前方0.46m，不叠加额外相机扰动。
- 要求相机到门中点水平距离≤3m；门板两端角域与相机前向±60°相交；相机及trunk在当前侧；随机姿态后的全身不与外部物体碰撞。正常足地接触允许。
- 64候选一轮，GPU批量筛选，取首个合法候选，最多8轮，无合法候选则报错，不非法兜底。候选半径均匀，选中后的分布受合法性筛选影响。

## 计算与边界

部署USD关节树FK覆盖26个刚体，使用135个启用碰撞体的逐体OBB，包含腿、背筐、相机壳、机械臂及夹爪；不加固定最小离墙距离。复杂形状的OBB是保守边界，可能排除少量形状不碰撞但包围盒相交的贴边位置，不宣称精确表面碰撞或穷尽所有合法姿态。

USD读取和静态元数据打包仅在场景建立时执行；随机数、FK、视角及碰撞筛选均GPU批量，无逐环境候选规划或CPU核心几何计算。宽相后，每次SAT窄相最多8192对，不做大规模表面点接触计算。

## 验收

- 最新相关离线回归99项通过，覆盖半径分布、随机臂FK、GPU随机一致性、碰撞边界、纹理资源、灯光隔离、跨环境回放和嵌套USD元数据导出。
- 最新半径均匀分布：100环境GPU采样0.36秒，1000环境0.80秒；1000/1000合法。相机离墙最小0.188m，313条小于旧0.75m下限，103条横向超出旧±2m。计时不包含USD加载、渲染。
- 正式debug入口：推门1700–1703、拉门1704–1707，各60帧，初始化与渲染8/8通过。初始非足地外部接触全部0；距离、视角和当前侧均合法，六视角视频全部生成。
- 仅检查初始化，未执行完整开门。因此整任务数据验收0/8是短段未完成的预期结果，不作为完整任务成功率，也未放宽整任务验收。
- 最初短段的USD DoubleArray导出错误已修复并重跑；未提交推送或改远程采集。
- 原始证据：artifacts/door_baseline_validation/reset_sampling_benchmark.json、reset_debug_validation.json。

## 六视角视频

### 1700

<video controls preload="metadata" width="100%" src="../datasets/auto_open/debug/auto_open_debug_push_v1_seeds1700-1703_selected4_episodes0_six_camera_20261103T142726/six_camera_mosaics/seed1700_six_camera_mosaic.mp4"></video>

### 1701

<video controls preload="metadata" width="100%" src="../datasets/auto_open/debug/auto_open_debug_push_v1_seeds1700-1703_selected4_episodes0_six_camera_20261103T142726/six_camera_mosaics/seed1701_six_camera_mosaic.mp4"></video>

### 1702

<video controls preload="metadata" width="100%" src="../datasets/auto_open/debug/auto_open_debug_push_v1_seeds1700-1703_selected4_episodes0_six_camera_20261103T142726/six_camera_mosaics/seed1702_six_camera_mosaic.mp4"></video>

### 1703

<video controls preload="metadata" width="100%" src="../datasets/auto_open/debug/auto_open_debug_push_v1_seeds1700-1703_selected4_episodes0_six_camera_20261103T142726/six_camera_mosaics/seed1703_six_camera_mosaic.mp4"></video>

### 1704

<video controls preload="metadata" width="100%" src="../datasets/auto_open/debug/auto_open_debug_pull_v1_seeds1704-1707_selected4_episodes0_six_camera_20261103T142743/six_camera_mosaics/seed1704_six_camera_mosaic.mp4"></video>

### 1705

<video controls preload="metadata" width="100%" src="../datasets/auto_open/debug/auto_open_debug_pull_v1_seeds1704-1707_selected4_episodes0_six_camera_20261103T142743/six_camera_mosaics/seed1705_six_camera_mosaic.mp4"></video>

### 1706

<video controls preload="metadata" width="100%" src="../datasets/auto_open/debug/auto_open_debug_pull_v1_seeds1704-1707_selected4_episodes0_six_camera_20261103T142743/six_camera_mosaics/seed1706_six_camera_mosaic.mp4"></video>

### 1707

<video controls preload="metadata" width="100%" src="../datasets/auto_open/debug/auto_open_debug_pull_v1_seeds1704-1707_selected4_episodes0_six_camera_20261103T142743/six_camera_mosaics/seed1707_six_camera_mosaic.mp4"></video>


