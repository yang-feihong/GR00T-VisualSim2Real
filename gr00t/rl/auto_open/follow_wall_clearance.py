"""Generate a speed-limited outward offset against one analytic wall plane."""
import torch

from gr00t.rl.robot_control.precision import planning_precision
from gr00t.rl.robot_control.base_trajectory import wrapped_angle


@planning_precision
def monotone_wall_path(poses, normal):
    """Remove inward base motion before computing the additional wall offset.

    Hold the greatest wall-normal position reached so far. Preserve sample
    times, the measured start, along-wall coordinates and all yaw samples.
    """
    normal = normal / normal.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    distance = (poses[..., :2] * normal[:, None]).sum(-1)
    correction = distance.cummax(1).values - distance
    fixed = poses.clone()
    fixed[..., :2] += correction[..., None] * normal[:, None]
    return fixed


@planning_precision
def wall_offset_curve(poses, lengths, bounds, hinge, normal, wall_front, *,
                      clearance, max_speed, dt):
    """Follow cumulative wall demand from zero, retaining the base curve/yaw.

    bounds is one yaw-local XY rectangle per robot, [env, lower/upper, xy].
    All trajectory samples and environments are scanned on device. There is
    no geometric certification, initial-contact veto or per-environment loop.
    """
    normal = normal / normal.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    center = bounds.mean(1)
    half = (bounds[:, 1] - bounds[:, 0]) / 2
    c, s = poses[..., 2].cos(), poses[..., 2].sin()
    nx = c * normal[:, :1] + s * normal[:, 1:2]
    ny = -s * normal[:, :1] + c * normal[:, 1:2]
    gap = ((poses[..., :2] - hinge[:, None, :2]) * normal[:, None]).sum(-1)
    gap += nx * center[:, :1] + ny * center[:, 1:2]
    gap -= nx.abs() * half[:, :1] + ny.abs() * half[:, 1:2]
    gap -= wall_front[:, None]
    target = (clearance - gap).clamp_min(0).cummax(1).values
    times = torch.arange(poses.shape[1], device=poses.device, dtype=poses.dtype) * dt
    ramp = times * max_speed
    # Closed form of d[i] = min(target[i], d[i-1] + speed*dt), d[0]=0.
    ceiling = target - ramp
    ceiling[:, 0] = 0
    offsets = (ramp + ceiling.cummin(1).values).clamp_min(0)
    last = (lengths - 1).clamp_min(0)[:, None]
    offsets = torch.where(times[None] > last * dt, offsets.gather(1, last), offsets)
    fixed = poses.clone()
    fixed[..., :2] += offsets[..., None] * normal[:, None]
    return fixed, offsets, target


def install_follow_wall_trajectory(fsm, state, rows, start, route):
    """Make base distance monotone, then add a separate speed-limited offset."""
    from gr00t.rl.auto_open.pull_station import robot_motion_envelope

    bank = fsm.pull_base_trajectory
    bank.install(rows, start, route, fsm.dt)
    # Reduce stage-entry geometry once to a single outer rectangle. No room
    # geometry or per-body collision queries participate in path generation.
    envelope = robot_motion_envelope(state['root_states'][rows].double(),
        state['robot_body_state_w'][rows].double(), fsm.pull_motion_points.double(),
        fsm.pull_motion_body_indices)[..., :2].flatten(1, 2)
    bounds = torch.stack((envelope.amin(1), envelope.amax(1)), 1)
    poses = monotone_wall_path(bank.poses[rows], fsm.door_normal[rows, :2])
    lengths = bank.length[rows].clone()
    fixed, offsets, _ = wall_offset_curve(poses, lengths, bounds,
        fsm.hinge_world[rows], fsm.door_normal[rows, :2], fsm.pull_wall_front[rows],
        clearance=fsm.pull_station_config.planning_margin_m,
        max_speed=fsm.pull_station_config.follow_wall_offset_speed_m_s, dt=fsm.dt)
    # Keep the original clock: retiming afterwards would make this no longer
    # the maximal offset for those timestamps. Base inward motion was removed
    # separately; only the additional clearance offset uses the offset limit.
    fixed = fixed.to(bank.poses)
    bank.poses[rows] = fixed
    delta = fixed[:, 1:] - fixed[:, :-1]
    delta[..., 2] = wrapped_angle(delta[..., 2])
    bank.velocities[rows] = 0
    active = torch.arange(bank.capacity - 1, device=rows.device)[None] < lengths[:, None] - 1
    bank.velocities[rows, :-1] = torch.where(active[..., None], delta / fsm.dt, 0.)
    if not hasattr(fsm, 'pull_follow_wall_offset_max'):
        fsm.pull_follow_wall_offset_max = bank.poses.new_zeros(len(bank.length))
    fsm.pull_follow_wall_offset_max[rows] = offsets.gather(1, (lengths - 1)[:, None])[:, 0].to(bank.poses)
