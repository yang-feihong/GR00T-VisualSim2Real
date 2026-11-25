"""Clearance correction of the existing shoulder curve; no route search."""
from copy import copy
import torch
from gr00t.rl.robot_control.pose_collision import RobotPoseCollision
from gr00t.rl.robot_control.scene_collision import BoxSceneCollision
from gr00t.rl.robot_control.planning_geometry import _quat_rotate
from gr00t.rl.robot_control.precision import planning_precision

FOLLOW_MARGIN = (.05, .05, .025)
FOLLOW_TARGET_MARGIN = (.10, .10, .025)


class FollowScene:
    def __init__(self, scene, *, panel_index=None):
        self.scene, self.panel_index = scene, panel_index

    def clear(self, rows, corners, margin):
        s = self.scene
        if self.panel_index is not None:
            return s.panel_clear(rows, corners, margin, self.panel_index, distance_margin=True)
        result = torch.ones(corners.shape[:-2], device=corners.device, dtype=torch.bool)
        if s.room is not None:
            result &= s.room.clear_distance_margin(rows, corners, margin)
        for index, group in s.mesh_groups:
            if group.geometries:
                selected = torch.where(~s.moving_with_panel[rows, index])[0]
                if len(selected):
                    result[selected] &= group.clear_distance_margin(rows[selected], corners[selected], margin)
        for index, center, axes, half in s.box_groups:
            pose = s.body[:, index, :7]
            world = pose[:, None, :3]+_quat_rotate(pose[:, None, 3:7], center)
            rotation = _quat_rotate(pose[:, None, None, 3:7], axes.transpose(-1,-2)).transpose(-1,-2)
            clear = BoxSceneCollision(world, rotation, half).clear_distance_margin(rows, corners, margin)
            result &= clear | s.moving_with_panel[rows, index, None]
        return result

    def clear_pairs(self, rows, corners, margin):
        """Same distance predicate, retaining authored initial-contact identities."""
        from gr00t.rl.robot_control.scene_collision import MeshSceneCollision
        source = self.scene
        strict = torch.ones(corners.shape[:-2], device=corners.device, dtype=torch.bool)
        parts = []
        def append(obstacle, selected):
            if not len(selected):
                return
            owner, cloud = rows[selected], corners[selected]
            if isinstance(obstacle, BoxSceneCollision):
                pairs = obstacle.clear_distance_margin(owner, cloud, margin, return_pairs=True)
                required = torch.ones_like(pairs[..., 0]) if pairs.shape[-1] else torch.ones(
                    cloud.shape[:-2], device=cloud.device, dtype=torch.bool)
            elif isinstance(obstacle, MeshSceneCollision):
                pairs, required = obstacle.clear_distance_margin(owner, cloud, margin, return_pairs=True)
            else:
                # No named-collider API: do not lend one obstacle another's exemption.
                strict[selected] &= obstacle.clear_distance_margin(owner, cloud, margin)
                return
            full = torch.ones((*strict.shape, pairs.shape[-1]), device=corners.device, dtype=torch.bool)
            full[selected] = pairs
            parts.append(full)
            strict[selected] &= required
        all_rows = torch.arange(len(rows), device=rows.device)
        if self.panel_index is None and source.room is not None:
            append(source.room, all_rows)
        for index, group in source.mesh_groups:
            if not group.geometries:
                continue
            if self.panel_index is None:
                selected = torch.where(~source.moving_with_panel[rows, index])[0]
            else:
                if index != self.panel_index:
                    continue
                selected = all_rows
            append(group, selected)
        for index, center, axes, half in source.box_groups:
            if self.panel_index is None:
                selected = torch.where(~source.moving_with_panel[rows, index])[0]
            else:
                if index != self.panel_index:
                    continue
                selected = all_rows
            pose = source.body[:, index, :7]
            world = pose[:, None, :3]+_quat_rotate(pose[:, None, 3:7], center)
            rotation = _quat_rotate(pose[:, None, None, 3:7], axes.transpose(-1,-2)).transpose(-1,-2)
            append(BoxSceneCollision(world, rotation, half), selected)
        return (torch.cat(parts, -1) if parts else strict.new_ones((*strict.shape, 0))), strict


def wall_sample_acceptance(checker, rows, poses, lengths, dt):
    """One real-start grace clock; separation permanently ends each exemption."""
    active = torch.arange(poses.shape[1], device=poses.device)[None] < lengths[:, None]
    owner, tick = torch.where(active)
    result = torch.ones_like(active)
    result[owner, tick] = checker.clear(rows[owner], poses[owner, tick])
    if not (getattr(checker, 'allow_initial_contact', False) and hasattr(checker, 'clear_pairs')):
        return result
    # Most routes start clear. Preserve their original batched boolean query;
    # build contact histories only for actual initial clearance deficits.
    affected = torch.where(~result[:, 0])[0]
    if not len(affected):
        return result
    from gr00t.rl.robot_control.path_acceptance import SceneContactDeparture
    from gr00t.rl.robot_control.base_trajectory import wrapped_angle
    rr, path = rows[affected], poses[affected]
    difference = path[:, 0].to(checker.departure_start)-checker.departure_start[rr]
    difference[:, 2] = wrapped_angle(difference[:, 2])
    real_start = difference.abs().amax(-1) < 1e-7
    if hasattr(checker, "departure_yaw_command"):
        command_yaw = wrapped_angle(path[:, 0, 2]-checker.departure_yaw_command[rr])
        real_start |= (difference[:, :2].abs().amax(-1) < 1e-7) & (command_yaw.abs() < 1e-7)
    enabled = active[affected]
    class PairScene:
        def clear_pairs(self,owners,points,margin):
            return checker.clear_pairs(owners,points)
    history = SceneContactDeparture(PairScene(),rr,path[:,0],None,path.shape[1],
                                    allow_escape=real_start)
    owner,tick = torch.where(enabled)
    chunk = max(1,4194304//max(1,history.initial_pairs.shape[-1]))
    for begin in range(0,len(owner),chunk):
        oo,tt = owner[begin:begin+chunk],tick[begin:begin+chunk]
        history.observe(oo,tt,path[oo,tt],None,dt)
    accepted = history.sample_acceptance(lengths[affected],dt)
    result[affected] = accepted
    return result


@planning_precision
def monotone_wall_offsets(checker, rows, poses, lengths, normal, *, step=.01, max_shift=1., dt=.02):
    """Outward offsets inherit the prefix maximum; yaw and along-wall motion stay fixed."""
    normal = normal/normal.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    active = torch.arange(poses.shape[1],device=poses.device)[None] < lengths[:,None]
    offsets = poses.new_zeros(poses.shape[:2])
    owner, tick = torch.where(active)
    valid = torch.ones(len(rows),device=rows.device,dtype=torch.bool)
    for _ in range(round(max_shift/step)+1):
        corrected = poses.clone()
        corrected[..., :2] += offsets[...,None]*normal[:,None]
        clear = wall_sample_acceptance(checker, rows, corrected, lengths, dt)
        bad = active & ~clear
        if not bad.any():
            return corrected, offsets, valid
        # Contact grace is evaluated at the unchanged real start. A strict
        # initial rejection cannot be repaired by teleporting reference zero.
        valid &= ~bad[:,0]
        increments = (bad & valid[:,None]).to(offsets)*step
        updated = (offsets+increments).cummax(-1).values
        valid &= updated.amax(-1) <= max_shift+1e-9
        if not (valid[:,None] & bad).any():
            break
        offsets = torch.where(valid[:,None],updated,offsets)
    corrected = poses.clone()
    corrected[..., :2] += offsets[...,None]*normal[:,None]
    clear = wall_sample_acceptance(checker, rows, corrected, lengths, dt)[owner, tick]
    bad_count = torch.zeros(len(rows),device=rows.device,dtype=torch.long)
    bad_count.scatter_add_(0,owner,(~clear).long())
    return corrected, offsets, valid & (bad_count==0)


def freeze_follow_geometry(fsm, checker, rows):
    """Keep the route's stage-entry FK while the panel keeps moving."""
    frozen = fsm.pull_follow_route_geometry
    if frozen is None:
        frozen = copy(checker)
        for name in ('corners', 'height', 'radius', 'departure_start', 'departure_yaw_command'):
            setattr(frozen, name, getattr(checker, name).clone())
        frozen.obstacles = FollowScene(fsm.pull_station_scene, panel_index=fsm.panel_body_idx)
        fsm.pull_follow_route_geometry = frozen
    else:
        for name in ('corners', 'height', 'radius', 'departure_start', 'departure_yaw_command'):
            getattr(frozen, name)[rows] = getattr(checker, name)[rows]
    frozen.margin = frozen.margin.new_tensor(FOLLOW_TARGET_MARGIN)
    pairs, _ = frozen.clear_pairs(rows, frozen.departure_start[rows])
    if not hasattr(fsm, 'pull_follow_panel_initial_bad'):
        count = len(fsm.pull_base_trajectory.length)
        fsm.pull_follow_panel_initial_bad = pairs.new_zeros((count, pairs.shape[-1]))
        fsm.pull_follow_panel_separated = torch.zeros_like(fsm.pull_follow_panel_initial_bad)
        fsm.pull_follow_panel_elapsed = frozen.margin.new_zeros(count)
    fsm.pull_follow_panel_initial_bad[rows] = ~pairs
    fsm.pull_follow_panel_separated[rows] = False
    fsm.pull_follow_panel_elapsed[rows] = 0.


def prepare_follow_wall(fsm, state, rows):
    """Repair the already generated/timed curve once, then certify publication."""
    source = fsm.pull_station_scene
    source.update(state)
    scene = copy(source)
    if scene.room is not None:
        scene.room = copy(scene.room)
        scene.room.ground_z = fsm.env.get_invariant_goal_reference_origin()[:,2].double()
    checker = RobotPoseCollision.from_env(fsm.env,state,FollowScene(scene))
    checker.margin = checker.margin.new_tensor(FOLLOW_MARGIN)
    freeze_follow_geometry(fsm, checker, rows)
    bank = fsm.pull_base_trajectory
    # Retiming can introduce new samples between the corrected vertices. Repair
    # those samples with the same outward rule instead of rejecting a route
    # that still has room for correction. Prefix maxima compose monotonically;
    # their endpoint increments also bound the total shift across refinements.
    from gr00t.rl.robot_control.base_trajectory import wrapped_angle
    total_shift = torch.zeros(fsm.num_envs,device=rows.device,dtype=torch.float64)
    pending = rows
    # One unshifted publication plus at most 100 additional 1cm increments.
    for _ in range(102):
        if not len(pending): break
        poses, lengths = bank.poses[pending].clone(), bank.length[pending].clone()
        fixed, offsets, valid = monotone_wall_offsets(
            checker,pending,poses,lengths,fsm.door_normal[pending,:2],dt=fsm.dt)
        proposed_shift = total_shift[pending]+offsets.amax(-1)
        valid &= proposed_shift <= 1.+1e-9
        # Keep translation/yaw speeds bounded without changing curve yaw.
        delta = fixed[:,1:]-fixed[:,:-1]
        duration = torch.maximum(delta[...,:2].norm(dim=-1)/bank.config.linear_speed_m_s,
            wrapped_angle(delta[...,2]).abs()/bank.config.angular_speed_rad_s)
        valid &= torch.ceil(duration/fsm.dt).long().sum(-1) < bank.capacity
        fsm.fail(pending[~valid],59)
        selected = torch.where(valid)[0]; rr = pending[selected]
        if not len(rr):
            pending = rr
            break
        total_shift[rr] = proposed_shift[selected]
        bank.install(rr,poses[selected,0],fixed[selected,1:],fsm.dt)
        active = torch.arange(bank.capacity,device=rows.device)[None] < bank.length[rr,None]
        owner,tick = torch.where(active)
        clear = wall_sample_acceptance(checker, rr, bank.poses[rr], bank.length[rr], fsm.dt)[owner, tick]
        bad = torch.zeros(len(rr),device=rows.device,dtype=torch.long)
        bad.scatter_add_(0,owner,(~clear).long())
        pending = rr[bad>0]
    fsm.fail(pending,59)
    if not hasattr(fsm,'pull_follow_wall_offset_max'):
        fsm.pull_follow_wall_offset_max = bank.poses.new_zeros(fsm.num_envs)
    fsm.pull_follow_wall_offset_max[rows] = total_shift[rows].to(bank.poses)


def panel_limited_sample(fsm, state, rows):
    """Update the next fixed-curve target every tick; never retreat or wait for settling.

    Door motion can admit the next sample or hold the previously published one.
    Actual clearance remains an independent completion condition. Initial panel
    contact uses one stage-entry clock and cannot be renewed by a new target.
    """
    from gr00t.rl.robot_control.path_acceptance import INITIAL_CONTACT_GRACE_S
    scene = fsm.pull_station_scene
    scene.update(state)
    checker = fsm.pull_follow_route_geometry
    actual = RobotPoseCollision.from_env(fsm.env, state, checker.obstacles)
    actual.margin = actual.margin.new_tensor(FOLLOW_MARGIN)
    bank = fsm.pull_base_trajectory
    index = bank.index[rows].clone()
    ahead = torch.minimum(index+1, bank.length[rows]-1)
    # Target selection reserves10cm horizontally; actual acceptance stays5cm.
    actual_clear = actual.clear(rows, actual.departure_start[rows])
    inherited = (fsm.pull_follow_panel_initial_bad[rows]
                 & ~fsm.pull_follow_panel_separated[rows]
                 & (fsm.pull_follow_panel_elapsed[rows, None] < INITIAL_CONTACT_GRACE_S-1e-9))
    # Only unpublished candidates are checked. A published target is never
    # revalidated, including when holding the route's final sample.
    candidate_pairs = torch.ones_like(inherited)
    candidate_strict = torch.ones(len(rows), device=rows.device, dtype=torch.bool)
    pending = torch.where(ahead > index)[0]
    if len(pending):
        pairs, strict = checker.clear_pairs(rows[pending], bank.poses[rows[pending], ahead[pending]])
        candidate_pairs[pending], candidate_strict[pending] = pairs, strict
    next_allowed = candidate_strict & (candidate_pairs | inherited).all(-1)
    advance = (ahead > index) & next_allowed
    selected = torch.where(advance, ahead, index)
    # index always denotes the last published target, not a speculative future sample.
    bank.index[rows] = selected
    reference = bank.poses[rows, selected].clone()
    # Only a newly published target can end its inherited-contact exemption.
    fsm.pull_follow_panel_separated[rows] |= candidate_pairs & advance[:, None]
    fsm.pull_follow_panel_elapsed[rows] += fsm.dt
    holding = ~advance | (selected >= bank.length[rows]-1)
    velocity = torch.where(holding[:, None], 0., bank.velocities[rows, selected])
    return reference, velocity, holding, actual_clear
