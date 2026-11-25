"""Approach's layered arm search on a fixed doorway body route and shared clock."""
import torch
import warp as wp

from gr00t.rl.auto_open.coupled_approach import plan_arm
from gr00t.rl.robot_control.base_trajectory import BasePoseTrajectory
from gr00t.rl.robot_control.precision import command_tensor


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


class ArmDistanceScene:
    """Preserve the existing doorway distance margins on the moving arm."""
    def __init__(self, source):
        self.source = source

    def clear_pairs(self, rows, corners, margin):
        from gr00t.rl.auto_open.joint_grasp_scene import GraspScene
        from gr00t.rl.robot_control.scene_collision import BoxSceneCollision, MeshSceneCollision, paired_scene_clear
        if isinstance(self.source, GraspScene):
            return self.source.clear_pairs(rows, corners, margin, distance_margin=True)
        if isinstance(self.source, BoxSceneCollision):
            return self.source.clear_distance_margin(rows, corners, margin, return_pairs=True)
        if isinstance(self.source, MeshSceneCollision):
            return self.source.clear_distance_margin(rows, corners, margin, return_pairs=True)
        return paired_scene_clear(self.source, rows, corners, margin)

    def clear(self, rows, corners, margin):
        result = self.clear_pairs(rows, corners, margin)
        return result[1] & result[0].all(-1) if isinstance(result, tuple) else result.all(-1)


class CoupledTraversalAcceptance:
    """Accept body routes only with a dense-certified arm path ending at middle.

    Joint mode is the existing doorway interface. Its first command continues
    the preceding actuator target, and both existing limiters are certified.
    No stationary middle preparation or real-time mode recovery is inserted.
    """
    def __init__(self, env, state, target, scene, *, capacity=4096):
        self.env, self.state, self.target = env, state, target
        self.scene = ArmDistanceScene(scene)
        roots = state['root_states']
        self.timeline = BasePoseTrajectory(len(roots), roots.device, capacity=capacity)
        self.commands = roots.new_zeros(len(roots), capacity, len(env.arm_joint_ids), dtype=torch.float32)
        self.valid = torch.zeros(len(roots), device=roots.device, dtype=torch.bool)
        self.report = {}
        self.origin = env.arm_joint_safety_targets.clone()
        speed = torch.minimum(env.teleop_arm_joint_speed_limits,
                              self.origin.new_full((len(env.arm_joint_ids),), min(1., float(env.arm_joint_target_speed_limit))))
        counts = ((target-self.origin).abs()/(speed[None]*float(env.dt)*5)).amax(-1).ceil().long().clamp_min(1)
        # Keep report/candidate dimensions stable as pending environment subsets shrink.
        self.candidate_width = int(counts.max())+1

    def __call__(self, rows, goal, routes):
        ids = self.env.arm_joint_ids
        speed = torch.minimum(self.env.teleop_arm_joint_speed_limits,
                              self.origin.new_full((len(ids),), min(1., float(self.env.arm_joint_target_speed_limit))))
        if not torch.isfinite(speed).all() or (speed <= 0).any():
            raise ValueError('Coupled traversal requires positive finite joint speed limits')
        delta = self.target[rows]-self.origin[rows]
        # As in approach: five-frame layers, adjacent arm configurations.
        counts = (delta.abs()/(speed[None]*float(self.env.dt)*5)).amax(-1).ceil().long().clamp_min(1)
        width = self.candidate_width
        progress = (torch.arange(width, device=rows.device)[None]/counts[:, None]).clamp_max(1)
        bank = torch.lerp(self.origin[rows, None], self.target[rows, None], progress[..., None])
        bank = command_tensor(bank)
        local_state = dict(self.state)
        local_state['dof_pos'] = self.state['dof_pos'].clone()
        local_state['dof_pos'][:, ids] = self.origin.to(local_state['dof_pos'])
        mode = self.state.get('arm_joint_control_mask', getattr(self.env, 'teleop_arm_joint_control_mask', None))
        mode = torch.zeros(len(self.origin), device=rows.device, dtype=torch.bool) if mode is None else mode.bool()
        limited = self.env.teleop_arm_joint_limited_targets[rows].clone()
        previous = getattr(self.env, '_arm_pos_targets_for_step', None)
        handoff = self.state['dof_pos'][rows][:, ids] if previous is None else previous[rows]
        limited = torch.where(mode[rows, None], limited, handoff.to(limited))
        filtered = {}
        def command_filter(raw):
            filtered["commands"] = filtered_joint_commands(raw, limited, self.origin[rows],
                self.env.teleop_arm_joint_speed_limits*float(self.env.dt),
                float(self.env.arm_joint_target_speed_limit)*float(self.env.dt))
            return filtered["commands"]
        timeline, commands, valid, detail = plan_arm(
            self.env, local_state, goal, routes, torch.ones(len(rows), device=rows.device, dtype=torch.bool),
            self.scene, rows=rows, joint_candidates=bank, terminal_candidate=counts,
            joint_speed_limits=speed[None].expand(len(rows), -1), terminal_frames=counts*5+3,
            clearance_margin=routes.new_tensor([.05, .05, .025]),
            command_filter=command_filter, publish_ee=False)
        # Scene and limiter endpoint checks are independent of reaching a graph label.
        final = filtered["commands"][torch.arange(len(rows), device=rows.device), timeline.length-1]
        middle = (final-self.target[rows]).abs().amax(-1) <= 1e-6
        valid &= middle
        selected, local = rows[valid], torch.where(valid)[0]
        for name in ('poses', 'velocities', 'length', 'index', 'first_segment_end'):
            getattr(self.timeline, name)[selected] = getattr(timeline, name)[local]
        self.commands[selected] = command_tensor(commands[local])
        self.valid[selected] = True
        detail['arm_middle_endpoint_valid'] = middle
        for name, values in detail.items():
            if name not in self.report:
                self.report[name] = values.new_zeros((len(self.origin), *values.shape[1:]))
            self.report[name][rows] = values
        return valid
