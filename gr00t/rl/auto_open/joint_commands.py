"""Passive FP32 realization of the two existing joint command limiters."""
import torch
import warp as wp



@wp.kernel
def _joint_limit_timeline(raw: wp.array3d(dtype=wp.float32),
                          initial_limited: wp.array2d(dtype=wp.float32),
                          initial_safety: wp.array2d(dtype=wp.float32),
                          steps: wp.array(dtype=wp.float32), safety_step: float,
                          output: wp.array3d(dtype=wp.float32)):
    row, joint = wp.tid()
    limited = initial_limited[row, joint]
    safety = initial_safety[row, joint]
    for tick in range(raw.shape[1]):
        limited = limited + wp.clamp(raw[row, tick, joint]-limited, -steps[joint], steps[joint])
        safety = safety + wp.clamp(limited-safety, -safety_step, safety_step)
        output[row, tick, joint] = safety


def filtered_joint_commands(raw, limited, safety, speed_steps, safety_step):
    """Mirror the existing two FP32 joint command limiters without live writes."""
    raw, limited, safety, speed_steps = [x.float().contiguous() for x in
                                       (raw, limited, safety, speed_steps)]
    if raw.is_cuda:
        wp.init()
        output = torch.empty_like(raw)
        wp.launch(_joint_limit_timeline, dim=(len(raw), raw.shape[-1]),
                  inputs=[wp.from_torch(raw), wp.from_torch(limited), wp.from_torch(safety),
                          wp.from_torch(speed_steps), float(safety_step), wp.from_torch(output)],
                  device=str(raw.device), stream=wp.stream_from_torch(torch.cuda.current_stream(raw.device)))
        return output
    limited, safety = limited.clone(), safety.clone()
    values = []
    for tick in range(raw.shape[1]):
        limited = limited+(raw[:, tick]-limited).clamp(-speed_steps, speed_steps)
        safety = safety+(limited-safety).clamp(-safety_step, safety_step)
        values.append(safety.clone())
    return torch.stack(values, 1)
