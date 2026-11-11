# VLA 执行参考代码

这里的三个 Python 文件是参考库的原样快照，不另行定义部署时序。
本地运行不需要挂载参考库，也不部署模型服务。

- `chunk_scheduling.py`、`simulation_timing.py`：来自 Docker 容器
  `visual_wholebody_yfh_lab30` 的
  `/workspace/visual_wholebody/low-level/legged_gym/utils/`。
  取用时工作树 HEAD：`db7a8b9e042bd2103e1f5f5745a6de06240e5a71`。
- `trajectory_control.py`：来自
  `/mnt/data1/yangfeihong/docker/vla_wholebody_closed_loop/common/trajectory_control.py`。
  取用时 HEAD：`592c46725004dd0cdd8d563e3afe32aa2210c2c5`。
- 网络双线程/latest-only 组织参考前述 visual 库
  `low-level/legged_gym/scripts/vla_closed_loop.py` 中的 `AsyncVLAClient`，
  适配代码在上一级 `dagger_async.py`。
- JSON TCP v2 线协议及物理状态/动作字段参考闭环库的
  `common/wholebody_protocol.py`、`wholebody_adapter.py`、`wholebody_service.py`。
  本地只实现客户端，不复制模型输入拼装、归一化或模型推理。
  后续协议适配已对照 `4206cae` 的 `WholebodyClient._select_format` 更新 worker
  发现、同主机端口探测、route 代次和观测发送前的网关回退；继续使用兼容的 JSON
  逐帧动作。以上三个原样快照及 SYNC/RTC 调度未变。

SHA256（文件内容为准，参考库可能包含未提交改动）：

```text
eeff4f95943b62e3e0e04e05cec3b62d77cd21a5d22216cdd4ed3a0d2bec7b84  chunk_scheduling.py
505891e67c960627e1e1b80bba2df4632979343e4be017e23060f57fe40c22c9  simulation_timing.py
1f6215f6a5216abe11ed0d2731533bff30f2cbfb42752c92201c42deaa4f3220  trajectory_control.py
```

visual_wholebody 的许可证为 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)，
原版权声明：Copyright (c) 2024 Minghuan Liu, Zixuan Chen, Xuxin Cheng,
Yandong Ji, Rizhao Qiu, Ruihan Yang, Xiaolong Wang。上述两个 visual 文件未修改。
