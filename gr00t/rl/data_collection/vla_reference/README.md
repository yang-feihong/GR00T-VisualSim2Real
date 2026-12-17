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


## 2026-12-14 接口更新

参考仓库：`http://gitlab.ebgroup.com/yangfeihong/vla_wholebody_closed_loop`，
提交 `440e73c51f4470fba482616c46a02cd4bdfe201f`。

以下文件从该提交的 `common/` 原样复制，仅依赖 Python 标准库：

- `execution_clock.py`：`PublishedClock` 及公共执行时钟快照。
- `rtc_timing.py`：`RTCTiming` 运行时请求、结果、实际采用反馈和 RTC 参数计算。

`../dagger_protocol.py` 将本地逐帧物理观测接到公共接口，按该提交
`WholebodyAdapter.submit/_observe/poll` 的契约组织请求与校验结果。
支持公共执行时钟时，RTC 使用参考库的模型侧自主准入：输入线准备最新观测，
发布仿真时钟并反馈实际采用，推理选择由远端完成。
SYNC 使用唯一 request_id、空 RTC 参考和完整动作块执行确认。
本地继续使用 JSON 逐帧物理目标，模型输入组窗、归一化和模型推理由远端负责。

新增快照 SHA256：

```text
c9165ebf97d6f23e1cb921a228dcac5fe365016b6573ff5a2b9e3217aaf54812  execution_clock.py
45bc42bd11c86c2498c46f4028deb11b0669021dd99a64352a1851d3c143457f  rtc_timing.py
```


## 2026-12-14 多环境接口参考

参考提交 `b305fd60cb280f485ada7c5a2bbe44fe2f2361cb` 的
`common/wholebody_batch_client.py`、`common/session_multiplexer.py` 和
`MODEL_SERVICE_API.md` 多环境章节。使用参考库新增的 `op=batch/batch_op/requests` 原生协议；每行沿用独立 v2 会话。
`dagger_batch_io.py` 集中准备、发布批量观测并隔离会话；`dagger_native_batch.py` 按参考库实现 16 MiB 拆帧、逐行错误隔离与 poll 前执行时钟心跳；整个 rank 共用上传、结果和时钟连接及固定数量线程。
`dagger_actions.py` 收包时使用原版 `trajectory_reference`，SE2 反馈公式转为行张量计算并与原版数值对照。
仿真控制循环使用原正式批量 FSM，阶段、计时、名额和模型动作均按设备张量处理。
以上原样快照及哈希保持不变。
