"""GPU batch retiming of fixed dog routes with concurrent arm adjustment.

Only arm rate limits permit local slowdown: at most fourfold, covering at most
25% of nominal route time and at most three consecutive five-frame layers.
"""
from dataclasses import dataclass
import torch
import warp as wp
from gr00t.rl.auto_open.coupled_approach import arm_mask
from gr00t.rl.robot_control.pose_collision import rotate_z
from gr00t.rl.robot_control.motion_math import _quat_rotate, _yaw_from_wxyz
from gr00t.rl.robot_control.pose_planning import solve_pose_targets
from gr00t.rl.robot_control.kinematics import b2z1_gripper_pose_and_jacobian
from legged_gym.utils.ee_steady_inverse_gpu import _matrix_to_quaternion_wxyz

STRIDE = 5
RETRACTIONS = 61
MAX_JUMP = 4
MAX_FACTOR = 4
MAX_RUN = 3
INFINITY = 1 << 60
DEVICE_INFINITY = wp.constant(wp.int64(INFINITY))


@wp.kernel
def _advance_labels(previous: wp.array4d(dtype=wp.int64),
                    durations: wp.array3d(dtype=wp.int32),
                    steps: wp.array(dtype=wp.int32),
                    budgets: wp.array(dtype=wp.int32),
                    multiplier: wp.int64,
                    current: wp.array4d(dtype=wp.int64),
                    parents: wp.array4d(dtype=wp.int32)):
    env, target, used, run = wp.tid()
    width = previous.shape[2]
    nominal = steps[env]
    best = DEVICE_INFINITY
    parent = int(0)
    if nominal == 0:
        best = previous[env, target, used, run]
        parent = (target * width + used) * 4 + run
    else:
        for edge in range(9):
            source = target + edge - 4
            duration = durations[env, target, edge]
            if source >= 0 and source < 61 and duration > 0:
                if duration == nominal and run == 0 and used * 5 <= budgets[env]:
                    for prior_run in range(4):
                        cost = previous[env, source, used, prior_run]
                        value = cost + wp.int64(target * duration)
                        if cost < DEVICE_INFINITY and value < best:
                            best = value
                            parent = (source * width + used) * 4 + prior_run
                elif duration > nominal and used > 0 and run > 0:
                    frames = (used - 1) * 5 + nominal
                    if frames <= budgets[env]:
                        cost = previous[env, source, used - 1, run - 1]
                        value = cost + wp.int64(duration - nominal) * multiplier + wp.int64(target * duration)
                        if cost < DEVICE_INFINITY and value < best:
                            best = value
                            parent = (source * width + used - 1) * 4 + run - 1
    current[env, target, used, run] = best
    parents[env, target, used, run] = parent


def advance_labels(costs, durations, steps, budgets, multiplier):
    """Update every environment/label on device, preserving lexicographic cost."""
    wp.init()
    current = torch.empty_like(costs)
    parents = torch.empty_like(costs, dtype=torch.int32)
    wp.launch(_advance_labels, dim=costs.shape, inputs=[
        wp.from_torch(costs), wp.from_torch(durations), wp.from_torch(steps),
        wp.from_torch(budgets), wp.int64(multiplier), wp.from_torch(current),
        wp.from_torch(parents)], device=str(costs.device),
        stream=wp.stream_from_torch(torch.cuda.current_stream(costs.device)) if costs.is_cuda else None)
    return current, parents


@dataclass
class TimingPlan:
    valid: torch.Tensor
    poses: torch.Tensor
    joints: torch.Tensor
    lengths: torch.Tensor
    extra_time_s: torch.Tensor
    endpoint_retraction_m: torch.Tensor
    peak_retraction_m: torch.Tensor
    slow_nominal_fraction: torch.Tensor
    max_joint_speed_rad_s: torch.Tensor


def plan_local_timing(env, state, rows, base, lengths, obstacles):
    """Retiming for a compact batch; obstacle indices remain original row IDs.

    Environment, retraction, edge and dynamic-program labels stay on device.
    Python loops dispatch shared temporal layers or bounded query chunks.
    """
    roots, allq = state['root_states'][rows], state['dof_pos'][rows]
    n, capacity, _ = base.shape
    device, dt = roots.device, float(env.dt)
    model, ids = env._shared_robot_collision_model, env.arm_joint_ids
    mask = arm_mask(model, env)
    q0 = allq[:, ids]
    yaw = _yaw_from_wxyz(roots[:, 3:7])
    start = torch.cat((roots[:, :2], yaw[:, None]), -1)
    torch._assert_async(torch.isclose(base[:, 0], start, atol=.0003, rtol=1e-5).all(),
                        'Local retiming must start at the initial base pose')
    p, rotation, _ = b2z1_gripper_pose_and_jacobian(
        roots[:, :3].double(), roots[:, [4, 5, 6, 3]].double(), q0.double())
    orientation = _matrix_to_quaternion_wxyz(rotation)
    offsets = roots.new_tensor([i * .01 for i in range(RETRACTIONS)]).double()
    direction = torch.stack((yaw.cos(), yaw.sin(), yaw * 0), -1).double()
    target = p[:, None] - offsets[None, :, None] * direction[:, None]
    solved = solve_pose_targets(target.reshape(-1, 3),
        orientation[:, None].expand(-1, RETRACTIONS, -1).reshape(-1, 4),
        base_position_world=roots[:, None, :3].double().expand(-1, RETRACTIONS, -1).reshape(-1, 3),
        base_orientation_world_xyzw=roots[:, None, [4, 5, 6, 3]].double().expand(-1, RETRACTIONS, -1).reshape(-1, 4),
        initial_arm_joint_positions=q0[:, None].double().expand(-1, RETRACTIONS, -1).reshape(-1, 6),
        joint_limits=env.dof_pos_limits[ids].double())
    q = torch.nan_to_num(solved.arm_joint_positions.float()).reshape(n, RETRACTIONS, 6)
    reachable = solved.exact.reshape(n, RETRACTIONS).clone()
    q[:, 0], reachable[:, 0] = q0, True
    radii = model.joint_motion_radii[ids]
    signs = roots.new_tensor([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])

    def cloud(owners, joints):
        full = allq[owners].clone()
        full[:, ids] = joints
        center, axes = model.local_boxes(full)
        points = center[:, mask, None] + torch.einsum(
            'nbij,bkj->nbki', axes[:, mask], signs[None] * model.half[mask, None])
        quat = roots[owners, None, None, 3:7].expand(*points.shape[:-1], 4)
        points = _quat_rotate(quat.reshape(-1, 4), points.reshape(-1, 3)).reshape_as(points)
        return rotate_z(points, -yaw[owners, None, None])

    def check(owners, joints, poses, padding, *, times_s=None, observations=None):
        valid = torch.empty(len(owners), device=device, dtype=torch.bool)
        for begin in range(0, len(owners), 512):
            end = begin + 512
            owner = owners[begin:end]
            points = cloud(owner, joints[begin:end])
            pose = poses[begin:end]
            corners = rotate_z(points, pose[:, None, None, 2])
            corners += torch.cat((pose[:, :2], roots[owner, 2:3]), -1)[:, None, None]
            center = corners.mean(-2)
            vectors = torch.stack((corners[:, :, 4] - corners[:, :, 0],
                                   corners[:, :, 2] - corners[:, :, 0],
                                   corners[:, :, 1] - corners[:, :, 0]), -1)
            widths = vectors.norm(dim=-2).clamp_min(1e-8)
            axes = vectors / widths[..., None, :]
            half = widths / 2 + padding[begin:end, None, None]
            corners = center[:, :, None] + torch.einsum(
                'nbij,nbkj->nbki', axes, signs[None, None] * half[:, :, None])
            margin = roots.new_full((3,), .006)
            if observations is not None:
                valid[begin:end] = departure.observe(owner, observations[begin:end], corners, margin, dt)
            elif times_s is not None:
                valid[begin:end] = departure.screen(owner, corners, margin, times_s[begin:end])
            else:
                valid[begin:end] = obstacles.clear(rows[owner], corners, margin=margin).all(-1)
        return valid

    owners = torch.arange(n, device=device)
    bank_owners = owners[:, None].expand(-1, RETRACTIONS).flatten()
    local = cloud(bank_owners, q.flatten(0, 1)).reshape(n, RETRACTIONS, -1, 8, 3)
    radius = local.norm(dim=-1).amax((1, 2, 3))
    from gr00t.rl.robot_control.path_acceptance import SceneContactDeparture
    initial_world = rotate_z(local[:, 0], yaw[:, None, None]) + roots[:, None, None, :3]
    departure = SceneContactDeparture(obstacles, rows, initial_world,
        roots.new_full((3,), .006), capacity)
    # One batch extent read controls dispatch, never an individual environment.
    max_length = int(lengths.max())
    layers = (max_length - 1 + STRIDE - 1) // STRIDE
    width = (max_length - 1) // 20 + 2
    budgets = ((lengths - 1) // 4).int().contiguous()
    multiplier = 61 * MAX_FACTOR * capacity + 1
    costs = torch.full((n, RETRACTIONS, width, 4), INFINITY, device=device, dtype=torch.int64)
    costs[:, 0, 0, 0] = torch.where(departure.initial_strict, 0, INFINITY)
    targets = torch.arange(RETRACTIONS, device=device)
    sources = targets[:, None] + torch.arange(-MAX_JUMP, MAX_JUMP + 1, device=device)
    boundary = (sources >= 0) & (sources < RETRACTIONS)
    sources = sources.clamp(0, RETRACTIONS - 1)
    difference = (q[:, sources] - q[:, :, None]).abs()
    joint_need = torch.ceil((difference.amax(-1).double() - 1e-7) / dt).long()
    retract_need = torch.ceil((sources - targets[:, None]).abs().double() * .01 / (.1 * dt) - 1e-6).long()
    joint_sweep = (difference * radii).sum(-1)
    parent_layers, duration_layers = [], []
    for layer in range(layers):
        before = torch.minimum(torch.full_like(lengths, layer * STRIDE), lengths - 1)
        after = torch.minimum(before + STRIDE, lengths - 1)
        steps = after - before
        duration = torch.maximum(torch.maximum(joint_need, retract_need[None]), steps[:, None, None])
        front = (costs < INFINITY).flatten(2).any(-1)
        candidate = (front[:, sources] & boundary[None] & reachable[:, :, None]
                     & (steps > 0)[:, None, None] & (duration <= MAX_FACTOR * steps[:, None, None]))
        owner, target_index, edge = torch.where(candidate)
        accepted = torch.zeros((n, RETRACTIONS, 9), device=device, dtype=torch.int32)
        duration = duration.int()
        if len(owner):
            source = sources[target_index, edge]
            dd = duration[owner, target_index, edge].long()
            counts = dd + 1
            sample_owner = torch.repeat_interleave(torch.arange(len(owner), device=device), counts)
            starts = counts.cumsum(0) - counts
            sample = torch.arange(len(sample_owner), device=device) - starts[sample_owner]
            fraction = sample / dd[sample_owner]
            rr = owner[sample_owner]
            ss, tt = source[sample_owner], target_index[sample_owner]
            joints = torch.lerp(q[rr, ss], q[rr, tt], fraction[:, None])
            progress = before[rr] + fraction * steps[rr]
            lo = progress.floor().long().minimum(lengths[rr] - 1)
            hi = (lo + 1).minimum(lengths[rr] - 1)
            delta = base[rr, hi] - base[rr, lo]
            delta[:, 2] = torch.atan2(delta[:, 2].sin(), delta[:, 2].cos())
            poses = base[rr, lo] + (progress - lo)[:, None] * delta
            times = (before[:, None] + torch.arange(STRIDE, device=device)).minimum((lengths - 1)[:, None])
            next_time = (times + 1).minimum((lengths - 1)[:, None])
            step_delta = base[owners[:, None], next_time] - base[owners[:, None], times]
            step_delta[..., 2] = torch.atan2(step_delta[..., 2].sin(), step_delta[..., 2].cos())
            bound = (step_delta[..., :2].norm(dim=-1) + radius[:, None] * step_delta[..., 2].abs()).amax(-1)
            padding = .5 * (bound[owner] * steps[owner] / dd + joint_sweep[owner, target_index, edge] / dd)
            # Nominal time is an optimistic screen; the existing dense check
            # below uses the selected route's actual retimed clock.
            safe = check(rr, joints, poses, padding[sample_owner], times_s=progress*dt)
            failures = torch.zeros(len(owner), device=device, dtype=torch.int32)
            failures.scatter_add_(0, sample_owner, (~safe).int())
            accepted[owner, target_index, edge] = torch.where(failures == 0, dd.int(), 0)
        costs, parents = advance_labels(costs, accepted, steps.int().contiguous(), budgets, multiplier)
        parent_layers.append(parents)
        duration_layers.append(accepted)

    # Final priority: extra duration, endpoint retraction, integrated retraction.
    extra, integrated = costs // multiplier, costs % multiplier
    score = extra * (RETRACTIONS * multiplier) + targets[None, :, None, None] * multiplier + integrated
    score = score.masked_fill(costs >= INFINITY, INFINITY)
    chosen = score.flatten(1).argmin(-1)
    valid = (costs < INFINITY).flatten(1).any(-1)
    node = chosen // (width * 4)
    endpoint = node.clone()
    source_nodes, target_nodes, durations = [], [], []
    for layer in range(layers - 1, -1, -1):
        previous = parent_layers[layer].flatten(1)[owners, chosen].long()
        source = previous // (width * 4)
        edge = (source - node + MAX_JUMP).clamp(0, 8)
        dd = duration_layers[layer][owners, node, edge].long()
        source_nodes.append(source); target_nodes.append(node); durations.append(dd)
        chosen, node = previous, source
    if layers:
        src = torch.stack(source_nodes[::-1], 1)
        dst = torch.stack(target_nodes[::-1], 1)
        dd = torch.stack(durations[::-1], 1)
        ends = dd.cumsum(-1)
        out_lengths = ends[:, -1] + 1
        times = torch.arange(capacity, device=device)[None].expand(n, -1).contiguous()
        segment = torch.searchsorted(ends.contiguous(), times, right=True).clamp_max(layers - 1)
        duration = dd.gather(1, segment)
        elapsed = (ends - dd).gather(1, segment)
        fraction = ((times - elapsed) / duration.clamp_min(1)).clamp(0, 1)
        start_progress = segment * STRIDE
        nominal_steps = (lengths[:, None] - 1 - start_progress).clamp(0, STRIDE)
        progress = start_progress + fraction * nominal_steps
        lo = progress.floor().long().minimum((lengths - 1)[:, None])
        hi = (lo + 1).minimum((lengths - 1)[:, None])
        delta = base[owners[:, None], hi] - base[owners[:, None], lo]
        delta[..., 2] = torch.atan2(delta[..., 2].sin(), delta[..., 2].cos())
        poses = base[owners[:, None], lo] + (progress - lo)[..., None] * delta
        joints = torch.lerp(q[owners[:, None], src.gather(1, segment)],
                            q[owners[:, None], dst.gather(1, segment)], fraction[..., None])
        at_end = times >= out_lengths[:, None] - 1
        poses = torch.where(at_end[..., None], base[owners, lengths - 1][:, None], poses)
        joints = torch.where(at_end[..., None], q[owners, endpoint][:, None], joints)
        slowed_frames = torch.where(dd > (lengths[:, None] - 1 - torch.arange(layers, device=device)[None] * STRIDE).clamp(0, STRIDE),
                                    (lengths[:, None] - 1 - torch.arange(layers, device=device)[None] * STRIDE).clamp(0, STRIDE), 0).sum(-1)
        peak = torch.maximum(src.amax(-1), dst.amax(-1)).to(roots) * .01
    else:
        poses, joints = base.clone(), q0[:, None].expand(-1, capacity, -1).clone()
        out_lengths = lengths.clone()
        slowed_frames, peak = torch.zeros_like(lengths), roots.new_zeros(n)
    valid &= out_lengths <= capacity
    active = torch.arange(capacity - 1, device=device)[None] < out_lengths[:, None] - 1
    dq = (joints[:, 1:] - joints[:, :-1]).abs()
    speed = (dq.amax(-1) / dt).masked_fill(~active, 0).amax(-1)
    delta = poses[:, 1:] - poses[:, :-1]
    delta[..., 2] = torch.atan2(delta[..., 2].sin(), delta[..., 2].cos())
    stationary = ((delta[..., :2].norm(dim=-1) + delta[..., 2].abs()) < 1e-8) & active
    valid &= (speed <= 1.0001) & ~stationary.any(-1)
    bound = (dq * radii).sum(-1) + delta[..., :2].norm(dim=-1) + radius[:, None] * delta[..., 2].abs()
    bound = torch.cat((bound * .5, roots.new_zeros(n, 1)), -1)
    rr, tt = torch.where((torch.arange(capacity, device=device)[None] < out_lengths[:, None]) & valid[:, None])
    if len(rr):
        safe = check(rr, joints[rr, tt], poses[rr, tt], bound[rr, tt], observations=tt)
        failures = torch.zeros(n, device=device, dtype=torch.int32)
        failures.scatter_add_(0, rr, (~safe).int())
        valid &= failures == 0
    valid &= departure.finish(out_lengths, dt)
    return TimingPlan(valid, poses, joints, out_lengths,
                      (out_lengths - lengths).to(roots) * dt, endpoint.to(roots) * .01,
                      peak, slowed_frames / (lengths - 1).clamp_min(1), speed)
