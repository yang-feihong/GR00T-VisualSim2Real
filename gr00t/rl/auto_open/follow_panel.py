"""Moving-panel publication gate, separate from analytic wall-path generation."""
from copy import copy
import torch
from gr00t.rl.robot_control.pose_collision import RobotPoseCollision
from gr00t.rl.robot_control.scene_collision import BoxSceneCollision
from gr00t.rl.robot_control.planning_geometry import _quat_rotate

PANEL_ACTUAL_MARGIN = (.05, .05, .025)
PANEL_TARGET_MARGIN = (.10, .10, .025)


class PanelScene:
    def __init__(self, scene, panel_index):
        self.scene, self.panel_index = scene, panel_index

    def clear(self, rows, corners, margin):
        return self.scene.panel_clear(rows, corners, margin, self.panel_index, distance_margin=True)

    def contact_obstacle_bounds(self, rows):
        from types import SimpleNamespace
        from gr00t.rl.robot_control.contact_regions import authored_obstacle_bounds
        source = self.scene
        panel = SimpleNamespace(room=None, body=source.body,
            mesh_groups=[(i,g) for i,g in source.mesh_groups if i == self.panel_index],
            box_groups=[v for v in source.box_groups if v[0] == self.panel_index])
        return authored_obstacle_bounds(panel, rows)

    def contact_obstacle_bodies(self, rows):
        bounds=self.contact_obstacle_bounds(rows)
        return None if bounds is None else torch.zeros(bounds.shape[:2],device=rows.device,dtype=torch.long)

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
        for index, group in source.mesh_groups:
            if not group.geometries:
                continue
            if index != self.panel_index:
                continue
            selected = all_rows
            append(group, selected)
        for index, center, axes, half in source.box_groups:
            if index != self.panel_index:
                continue
            selected = all_rows
            pose = source.body[:, index, :7]
            world = pose[:, None, :3]+_quat_rotate(pose[:, None, 3:7], center)
            rotation = _quat_rotate(pose[:, None, None, 3:7], axes.transpose(-1,-2)).transpose(-1,-2)
            append(BoxSceneCollision(world, rotation, half), selected)
        return (torch.cat(parts, -1) if parts else strict.new_ones((*strict.shape, 0))), strict


def freeze_panel_geometry(fsm, checker, rows):
    """Keep the route's stage-entry FK while the panel keeps moving."""
    frozen = fsm.pull_follow_panel_geometry
    if frozen is None:
        frozen = copy(checker)
        for name in ('corners', 'height', 'radius', 'departure_start', 'departure_yaw_command'):
            setattr(frozen, name, getattr(checker, name).clone())
        frozen.obstacles = PanelScene(fsm.pull_station_scene, fsm.panel_body_idx)
        fsm.pull_follow_panel_geometry = frozen
    else:
        for name in ('corners', 'height', 'radius', 'departure_start', 'departure_yaw_command'):
            getattr(frozen, name)[rows] = getattr(checker, name)[rows]
    frozen.margin = frozen.margin.new_tensor(PANEL_TARGET_MARGIN)
    from gr00t.rl.robot_control.contact_regions import InitialContactRegions, contact_seed_margin
    from gr00t.rl.robot_control.pose_collision import _PoseContactScene
    adapter = _PoseContactScene(frozen)
    corners = adapter.contact_region_corners(rows, frozen.departure_start[rows])
    pairs, _ = frozen.clear_pairs(rows, frozen.departure_start[rows])
    if not hasattr(fsm, 'pull_follow_panel_initial_bad'):
        count = len(fsm.pull_base_trajectory.length)
        fsm.pull_follow_panel_initial_bad = pairs.new_zeros((count, pairs.shape[-1]))
        fsm.pull_follow_panel_separated = torch.zeros_like(fsm.pull_follow_panel_initial_bad)
        fsm.pull_follow_panel_elapsed = frozen.margin.new_zeros(count)
        fsm.pull_follow_panel_start_corners = corners.new_zeros((count,*corners.shape[1:]))
        bounds = frozen.obstacles.contact_obstacle_bounds(rows)
        fsm.pull_follow_panel_start_bounds = (None if bounds is None else
            bounds.new_full((count,*bounds.shape[1:]),torch.nan))
    fsm.pull_follow_panel_initial_bad[rows] = ~pairs
    fsm.pull_follow_panel_separated[rows] = False
    fsm.pull_follow_panel_elapsed[rows] = 0.
    fsm.pull_follow_panel_start_corners[rows] = corners
    bounds = fsm.pull_follow_panel_start_bounds
    if bounds is not None:
        bounds[rows] = frozen.obstacles.contact_obstacle_bounds(rows)
    # Rebuild only from stored entry snapshots. A later row entry must not
    # move another row's initial spatial patch with the live door panel.
    allowed = fsm.pull_follow_panel_initial_bad.reshape(
        len(fsm.pull_base_trajectory.length),corners.shape[1],-1)
    fsm.pull_follow_panel_regions = InitialContactRegions(allowed,
        fsm.pull_follow_panel_start_corners, frozen.contact_part_bodies, bounds,
        patch_margin=contact_seed_margin(frozen.margin))


def panel_limited_sample(fsm, state, rows):
    """Update the next fixed-curve target every tick; never retreat or wait for settling.

    Door motion can admit the next sample or hold the previously published one.
    Actual clearance remains an independent completion condition. Initial panel
    contact uses one stage-entry clock and cannot be renewed by a new target.
    """
    from gr00t.rl.robot_control.path_acceptance import INITIAL_CONTACT_GRACE_S
    scene = fsm.pull_station_scene
    scene.update(state)
    checker = fsm.pull_follow_panel_geometry
    actual = RobotPoseCollision.from_env(fsm.env, state, checker.obstacles)
    actual.margin = actual.margin.new_tensor(PANEL_ACTUAL_MARGIN)
    bank = fsm.pull_base_trajectory
    index = bank.index[rows].clone()
    ahead = torch.minimum(index+1, bank.length[rows]-1)
    # Target selection reserves10cm horizontally; actual acceptance stays5cm.
    actual_clear = actual.clear(rows, actual.departure_start[rows])
    regions = fsm.pull_follow_panel_regions
    inherited = (fsm.pull_follow_panel_initial_bad[rows]
                 & ~fsm.pull_follow_panel_separated[rows]
                 & (fsm.pull_follow_panel_elapsed[rows, None] < INITIAL_CONTACT_GRACE_S-1e-9))
    # Only unpublished candidates are checked. A published target is never
    # revalidated, including when holding the route's final sample.
    candidate_pairs = torch.ones_like(inherited)
    candidate_strict = torch.ones(len(rows), device=rows.device, dtype=torch.bool)
    separation = torch.zeros_like(inherited)
    pending = torch.where(ahead > index)[0]
    if len(pending):
        owners = rows[pending]
        poses = bank.poses[owners, ahead[pending]]
        pairs, strict = checker.clear_pairs(owners, poses)
        from gr00t.rl.robot_control.pose_collision import _PoseContactScene
        from gr00t.rl.robot_control.contact_regions import CONTACT_SEPARATION_TOLERANCE_M
        world = _PoseContactScene(checker).contact_region_corners(owners, poses)
        local = regions.local_pairs(owners, world)
        # Named contacts outside the entry patch are new collisions even if
        # another convex piece in this region is still carrying initial load.
        candidate_strict[pending] = strict & (pairs | local).all(-1)
        candidate_pairs[pending] = regions.clear(owners,pairs)
        farther = copy(checker)
        farther.margin = checker.margin+CONTACT_SEPARATION_TOLERANCE_M
        clear, _ = farther.clear_pairs(owners,poses)
        separation[pending] = regions.clear(owners,clear)
    next_allowed = candidate_strict & (candidate_pairs | inherited).all(-1)
    advance = (ahead > index) & next_allowed
    selected = torch.where(advance, ahead, index)
    # index always denotes the last published target, not a speculative future sample.
    bank.index[rows] = selected
    reference = bank.poses[rows, selected].clone()
    # Only a newly published target can end its inherited-contact exemption.
    fsm.pull_follow_panel_separated[rows] |= separation & advance[:, None]
    fsm.pull_follow_panel_elapsed[rows] += fsm.dt
    holding = ~advance | (selected >= bank.length[rows]-1)
    velocity = torch.where(holding[:, None], 0., bank.velocities[rows, selected])
    return reference, velocity, holding, actual_clear


def initialize_follow_panel(fsm, state, rows):
    fsm.pull_station_scene.update(state)
    checker = RobotPoseCollision.from_env(fsm.env, state,
        PanelScene(fsm.pull_station_scene, fsm.panel_body_idx))
    freeze_panel_geometry(fsm, checker, rows)
