# 抓取相机调整：六视角首帧预览

本报告展示调整后的实际仿真首帧：外部抓取、背筐取物各一个场景，均为 seed 1700、frame 000000。每张图包含六个视角，并保留视角名称和帧号。

## 本次调整

- 外部抓取和筐内抓取的机身俯视相机，距各自中心的垂直距离从 1.8 m 缩短至 1.2 m。
- 背筐侧上方、后上方相机，在提高俯角后，再将水平偏移从 0.65 m 缩至 0.52 m、高度偏移从 0.75 m 缩至 0.60 m；到背筐中心的距离缩短 20%，俯角保持约 49°。
- 外部抓取的机身相机中心仍为机械臂安装点；筐内抓取的相机中心仍为背筐重心。

## 外部抓取

场景：`kujiale_0218`；目标：柠檬（`014_lemon`）。左下角是拉近后的机身俯视。

![外部抓取：seed 1700，第 000000 帧六视角](../artifacts/camera_preview_20261104_adjusted/external_seed1700_frame000000.png)

[打开原图](../artifacts/camera_preview_20261104_adjusted/external_seed1700_frame000000.png)

## 背筐取物

场景：`kujiale_0218`；目标：蜗牛卷尺（`gso_SNAIL_MEASURING_TAPE`）。左下角为拉近后的背筐俯视，上排中间、右侧分别为进一步拉近后的背筐侧上方、后上方。

![背筐取物：seed 1700，第 000000 帧六视角](../artifacts/camera_preview_20261104_adjusted/basket_closer_seed1700_frame000000.png)

[打开原图](../artifacts/camera_preview_20261104_adjusted/basket_closer_seed1700_frame000000.png)

## 验证与来源

5 项相机测试通过，涉及两类任务、不同机身朝向及背筐中心计算；相机和测试文件的 Ruff 检查通过。本次仿真只导出首帧，用于相机位置验收，不作为抓取成功率测试。

- [外部抓取本次运行目录](../datasets/pick/debug/auto_open_debug_pick_external_v1_seeds1700-1700_episodes0_six_camera_20261104T105927/)
- [背筐取物本次运行目录](../datasets/pick/debug/auto_open_debug_pick_basket_v1_seeds1700-1700_episodes0_six_camera_20261104T112124/)
- [预览元数据](../artifacts/camera_preview_20261104_adjusted/previews.json)

修改留在工作区，未暂存。
