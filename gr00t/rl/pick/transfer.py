"""GPU pick/place state, carried geometry and existing pregrasp route reuse."""

import torch

from gr00t.rl.robot_control.precision import planning_precision

from gr00t.rl.robot_control.planning_geometry import _quat_rotate
from gr00t.rl.pick.basket import BasketGeometry
from gr00t.rl.scene.batched_geometry import BatchedCompositeGeometry, BatchedSceneGeometry
from gr00t.rl.pick.grasp_clearance import GRASP_CLEARANCE_M
from gr00t.rl.pick.grasp_rules import asset_rule_support, grasp_orientation, placement_profile
from gr00t.rl.pick.scene_object_geometry import bind_rigid_frames
from gr00t.rl.pick.stages import PickStage
from gr00t.rl.pick.task_config import BACK_PRESET, FRONT_PRESET, MIDDLE_PRESET

JOINT_STAGES = (PickStage.PREPARE_BASKET, PickStage.TRANSFER_PRESET, PickStage.RETURN_MIDDLE)
CARRY_STAGES = (PickStage.TRANSFER_PRESET, PickStage.MOVE_TO_PLACE)


@planning_precision
def held_points(state, points):
    inverse = state["ee_orn"].clone()
    inverse[:, 1:] *= -1
    world = _quat_rotate(state["object_state"][:, None, 3:7], points)
    return _quat_rotate(
        inverse[:, None], world + state["object_state"][:, None, :3] - state["ee_pos"][:, None]
    )


def release_ee_height(
    surface, object_bottom_offset, orientation, closing_sweep_points, object_height
):
    """Drop >=4cm and leave settled objects below the entire closing sweep."""
    jaw_bottom = _quat_rotate(orientation[:, None], closing_sweep_points)[..., 2].amin(-1)
    return surface + torch.maximum(
        0.04 - object_bottom_offset, object_height + GRASP_CLEARANCE_M + 0.0002 - jaw_bottom
    )


@planning_precision
def release_pose(state, held, mask, destination, surface, orientation, collision, offsets=None, *, ground_z):
    """Convert desired object landing centre into a safe physical EE release pose."""
    world = _quat_rotate(orientation[:, None], held)
    inverse = state["ee_orn"].clone()
    inverse[:, 1:] *= -1
    center_local = _quat_rotate(inverse, state["object_state"][:, :3] - state["ee_pos"])
    center_offset = _quat_rotate(orientation, center_local)
    bottom = world[..., 2].masked_fill(~mask, torch.inf).amin(-1)
    end = destination - center_offset
    if offsets is not None:
        end[:, :2] += offsets
    if not hasattr(collision, "_release_closing_sweep"):
        fixed, moving = collision._gripper_local_surfaces(end)
        # Reuse the physical jaw rotation from gripper_closing_clearance. A
        # shared local cloud covers every aperture without per-environment work.
        delta = torch.linspace(0, torch.pi / 3, 33, device=end.device, dtype=end.dtype)
        rotation = torch.stack(((delta / 2).cos(), delta * 0, (delta / 2).sin(), delta * 0), -1)
        swept = _quat_rotate(rotation[:, None], moving[None]).flatten(0, 1)
        collision._release_closing_sweep = torch.cat((fixed, swept))
    top = world[..., 2].masked_fill(~mask, -torch.inf).amax(-1)
    end[:, 2] = release_ee_height(
        surface,
        bottom,
        orientation,
        collision._release_closing_sweep,
        torch.where(
            _quat_rotate(orientation, orientation.new_tensor([1, 0, 0]))[:, 2].abs() < 0.7,
            0.0,
            top - bottom,
        ),
    )
    # Apply the same scene-relative 30cm EE pose floor as pregrasp, before
    # endpoint IK, carried-object collision checks and route generation.
    end[:, 2] = torch.maximum(end[:, 2], ground_z + 0.30)
    return end, world


class CarriedCollision:
    """Same roadmap, checking the measured aperture and carried hull together."""

    def __init__(self, collision, points, mask, aperture):
        self.collision, self.points, self.mask, self.aperture = collision, points, mask, aperture

    def gripper_clearance(self, geometry, positions, orientations, **options):
        points, mask, aperture = (
            (geometry.carried_points, geometry.carried_mask, geometry.aperture)
            if isinstance(geometry, CarriedScene)
            else (self.points, self.mask, self.aperture)
        )
        jaws = self.collision.gripper_pose_clearance(
            geometry,
            positions,
            orientations,
            aperture[:, None].expand(positions.shape[:2]),
            **options,
        )
        obj = geometry.rigid_surface_clearance(
            positions, orientations, points, local_point_mask=mask, **options
        )
        return torch.minimum(jaws, obj)


class CarriedScene:
    """Keep row-owned carried hulls aligned through roadmap edge expansion."""

    def __init__(self, scene, points, mask, aperture):
        self.scene, self.carried_points, self.carried_mask, self.aperture = (
            scene,
            points,
            mask,
            aperture,
        )

    def __getattr__(self, name):
        return getattr(self.scene, name)

    def select(self, rows):
        return type(self)(
            self.scene.select(rows),
            self.carried_points[rows],
            self.carried_mask[rows],
            self.aperture[rows],
        )


class TransferRuntime:
    def __init__(self, fsm, controllers):
        self.fsm = fsm
        self.to_basket = controllers[0].episode.get("task_type", "pick_external") == "pick_external"
        ref = fsm.target
        self.basket = fsm.basket or BasketGeometry.from_robot_usd(device=str(fsm.device))
        self.points, self.point_mask = asset_rule_support(
            [c.episode["asset"] for c in controllers], fsm.device
        )
        self.external = ref.new_tensor(
            [c.episode["external_support"]["object_position"] for c in controllers]
        )
        self.external_z = ref.new_tensor(
            [c.episode["external_support"]["support_z"] for c in controllers]
        )
        # Use precisely the existing external height rule on the intended
        # placement, before going to the basket. The choice survives pickup.
        identity = ref.new_zeros(fsm.num_envs, 4)
        identity[:, 0] = 1
        ground = fsm.command_compensation.ground_z
        self.external_top = (
            placement_profile(self.points, self.point_mask, self.external, identity, ground)[
                "preferred_mode"
            ]
            == 0
        )
        self.joint_paths = ref.new_zeros(fsm.num_envs, fsm.arm_path.capacity, 6)
        from gr00t.rl.robot_control.arm_model import read_arm_joint_limits
        from gr00t.rl.utils.b2z1_asset import ROBOT_URDF

        self.physical_limits = ref.new_tensor(
            read_arm_joint_limits(ROBOT_URDF, margin_rad=0).copy()
        )
        self.joint_goal = ref.new_zeros(fsm.num_envs, 6)
        self.place_goal = self.external.clone()
        self.basket_view = BatchedSceneGeometry(
            [self.basket.geometry],
            torch.zeros(fsm.num_envs, device=fsm.device, dtype=torch.long),
            ref.new_zeros(fsm.num_envs, 3),
        )
        self.geometry = None
        self.reset_joints = ref.new_zeros(fsm.num_envs, 6)

    def scene(self, coordinator, state, *, include_target=False):
        base = coordinator._external_scene_geometry(state)
        if self.fsm.basket is None:
            bind_rigid_frames(
                self.basket_view, state["root_states"][:, :3], state["root_states"][:, 3:7]
            )
        self.geometry = (
            BatchedCompositeGeometry((base, self.basket_view)) if self.fsm.basket is None else base
        )
        if not include_target:
            return self.geometry
        if include_target:
            factory = (
                coordinator.basket_geometry
                if self.fsm.basket is not None
                else coordinator.external_geometry
            )
            base, _ = factory.with_target(state)
        if self.fsm.basket is None:
            base = BatchedCompositeGeometry((base, self.basket_view))
        return base

    def preset(self, rows, stage):
        ref = self.external
        if stage == PickStage.RETURN_MIDDLE:
            return ref.new_tensor(MIDDLE_PRESET).expand(len(rows), -1)
        if stage == PickStage.PREPARE_BASKET or self.to_basket:
            return ref.new_tensor(BACK_PRESET).expand(len(rows), -1)
        return torch.where(
            self.external_top[rows, None],
            ref.new_tensor(FRONT_PRESET),
            ref.new_tensor(MIDDLE_PRESET),
        )

    def placement_supported(self, state):
        """Actual intended support, independent of distance from the planned landing point."""
        fsm = self.fsm
        pose = state["object_state"]
        world = _quat_rotate(pose[:, None, 3:7], self.points) + pose[:, None, :3]
        if self.to_basket:
            root = state["root_states"]
            inverse = root[:, 3:7].clone()
            inverse[:, 1:] *= -1
            local = _quat_rotate(inverse[:, None], world - root[:, None, :3])
            lo = local.masked_fill(~self.point_mask[..., None], torch.inf).amin(1)
            hi = local.masked_fill(~self.point_mask[..., None], -torch.inf).amax(1)
            height, normal = self.basket.support((lo[:, :2] + hi[:, :2]) / 2)
            inside = (
                (lo[:, :2] >= self.basket.floor_lower[:2] - 0.002)
                & (hi[:, :2] <= self.basket.floor_upper[:2] + 0.002)
            ).all(-1)
            return inside & (normal > 0.97) & ((lo[:, 2] - height).abs() < 0.015)
        if self.geometry is None:
            return torch.zeros(fsm.num_envs, device=fsm.device, dtype=torch.bool)
        from gr00t.rl.pick.admission_policy import same_support_instance
        from gr00t.rl.scene.support_surfaces import support_rays

        bottom = world[..., 2].masked_fill(~self.point_mask, torch.inf).amin(-1)
        start = pose[:, :3].clone()
        end = start.clone()
        end[:, 2] = fsm.command_compensation.ground_z - 0.20
        hit, normal, _ = support_rays(self.geometry, start, end)
        actual_id = self.geometry.last_hit_support_ids.clone()
        actual_labels = self.geometry.last_hit_types.clone()
        intended_start = self.external.clone()
        intended_start[:, 2] = self.external_z + 0.20
        intended_end = intended_start.clone()
        intended_end[:, 2] = end[:, 2]
        intended_hit, intended_normal, _ = support_rays(self.geometry, intended_start, intended_end)
        intended_id = self.geometry.last_hit_support_ids
        same_support = same_support_instance(
            actual_id, intended_id, actual_labels, self.geometry.last_hit_types,
            hit, intended_hit, normal, intended_normal,
        )
        return (
            ((bottom - hit[:, 2]).abs() < 0.015)
            & (normal[:, 2] > 0.97)
            & same_support
        )


@planning_precision
def plan_preset_batch(state, goal, limits, collision, geometry, dt, *, points, mask,
                      aperture, carrying, capacity, physical_limits=None,
                      allow_goal_adjustment=False):
    """Supply pick presets and measured payload geometry to the shared planner."""
    from gr00t.rl.robot_control.motion_planning import plan_joint_path

    payload = held_points(state, points) if carrying else points
    return plan_joint_path(
        state, goal, limits, collision, geometry, dt,
        points=payload, mask=mask, aperture=aperture, carrying=carrying,
        capacity=capacity, physical_limits=physical_limits,
        route_presets=goal.new_tensor((MIDDLE_PRESET, FRONT_PRESET)),
        clearance_m=GRASP_CLEARANCE_M, allow_goal_adjustment=allow_goal_adjustment,
    )


def plan_place_batch(runtime, coordinator, state, rows):
    """Use the grasp orientation and pregrasp roadmap at a release destination.

    Search a bounded height bank before local alternatives, preserving the
    intended support, carried hull, opening clearance and full reachability.
    """
    fsm = runtime.fsm
    roots = state["root_states"]
    points = held_points(state, runtime.points)
    destination = runtime.external.clone()
    surface = runtime.external_z.clone()
    if runtime.to_basket:
        center = (runtime.basket.floor_lower[:2] + runtime.basket.floor_upper[:2]) / 2
        height, _ = runtime.basket.support(center[None])
        local = roots.new_zeros(fsm.num_envs, 3)
        local[:, :2] = center
        # The basket floor supports the released object; the rim remains
        # collision geometry for the carried-object and opening-path checks.
        local[:, 2] = height
        destination = _quat_rotate(roots[:, 3:7], local) + roots[:, :3]
        surface = destination[:, 2]
    top = torch.ones_like(runtime.external_top) if runtime.to_basket else runtime.external_top
    profile = placement_profile(
        runtime.points,
        runtime.point_mask,
        destination,
        state["object_state"][:, 3:7],
        fsm.command_compensation.ground_z,
    )
    # Placement does not require the object's footprint axes to align to jaws.
    profile["direction_sensitive"] = torch.zeros_like(top)
    orientation, _ = grasp_orientation(state, profile, top)
    runtime.place_goal[rows] = destination[rows].to(runtime.place_goal)
    from gr00t.rl.pick.place_routes import plan_release_search

    local = {key: state[key][rows] for key in ("root_states", "ee_pos", "ee_orn", "object_state")}
    end, world = release_pose(
        local, points[rows], runtime.point_mask[rows], destination[rows], surface[rows],
        orientation[rows], coordinator.controllers[0].collision,
        ground_z=fsm.command_compensation.ground_z[rows],
    )
    path, valid, report = plan_release_search(
        runtime, coordinator, state, rows, orientation, destination, surface, end, world,
    )
    return path, valid, {
        **report, "placement_top_down": top[rows],
        "destination_position_world_m": destination[rows],
        "destination_support_height_world_m": surface[rows],
    }
