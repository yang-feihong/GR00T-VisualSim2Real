"""Original hand/wrist collision meshes at the commanded aperture during passive EE transit."""
import math

import torch

from gr00t.rl.auto_open.joint_grasp import rotate
from gr00t.rl.robot_control.path_acceptance import contact_departure
from gr00t.rl.robot_control.precision import planning_precision


class GripperTransitGeometry:
    """The same immutable original convex parts used by joint grasp planning.

    A single aperture column is a static roadmap query. Multiple columns are
    the exact aperture schedule of an already timed command trajectory.
    """
    supports_query_mask = True
    query_batch_size = 128

    def __init__(self, scene, rows, model, apertures):
        from gr00t.rl.robot_control.convex_mesh_collision import OriginalMeshScene
        self.scene, self.rows, self.model = OriginalMeshScene(scene,model.original_mesh_spec), rows, model
        width = apertures.shape[-1] if apertures.ndim > 1 else 1
        self.apertures = apertures.double().reshape(len(rows), width)

    def select(self, rows):
        return type(self)(self.scene, self.rows[rows], self.model, self.apertures[rows])

    def gripper_clearance(self, geometry, positions, orientations, *, maximum_distance_m,
                          query_mask=None):
        return geometry.clearance(positions, orientations, maximum_distance_m, query_mask)

    @planning_precision
    def clearance(self, positions, orientations, maximum_distance, query_mask):
        active = (torch.ones(positions.shape[:-1], device=positions.device, dtype=torch.bool)
                  if query_mask is None else query_mask)
        owner, sample = torch.where(active)
        result = positions.new_full(positions.shape[:-1], maximum_distance)
        model = self.model
        signs = positions.new_tensor([[x, y, z] for x in (-1, 1)
                                     for y in (-1, 1) for z in (-1, 1)])
        fixed_low, fixed_high = model.fixed_box_corners.amin(-2), model.fixed_box_corners.amax(-2)
        moving_low, moving_high = model.moving_box_corners.amin(-2), model.moving_box_corners.amax(-2)
        fixed_center, fixed_half = (fixed_low+fixed_high)/2, (fixed_high-fixed_low)/2
        moving_center, moving_half = (moving_low+moving_high)/2, (moving_high-moving_low)/2
        for begin in range(0, len(owner), self.query_batch_size):
            oi, si = owner[begin:begin+self.query_batch_size], sample[begin:begin+self.query_batch_size]
            angle = self.apertures[oi, 0 if self.apertures.shape[1] == 1 else si]
            p, q = positions[oi, si], orientations[oi, si]
            turn = model.moving_pose(angle)

            def free(indices, inflation):
                fixed = fixed_center[None, :, None] + signs[None, None] * fixed_half[None, :, None]
                moving = moving_center[None, :, None] + signs[None, None] * moving_half[None, :, None]
                moving = rotate(turn[indices, None, None], moving) + model.pivot
                local = torch.cat((fixed.expand(len(indices),-1,-1,-1), moving), 1)
                world = p[indices, None, None] + rotate(q[indices, None, None], local)
                return self.scene.clear(self.rows[oi[indices]], world, inflation[:,None]).all(-1)

            indices = torch.arange(len(oi), device=oi.device)
            upper = p.new_full((len(oi),), maximum_distance)
            safe = free(indices, upper)
            pending = indices[~safe]
            if len(pending):
                radius = torch.maximum(fixed_half.amax(), moving_half.amax())
                low = -radius.expand(len(pending)).clone()
                high = upper[pending]
                shrink_free = free(pending, low)
                for _ in range(12):
                    mid = (low+high)/2
                    clear = free(pending, mid)
                    low = torch.where(clear, mid, low)
                    high = torch.where(clear, high, mid)
                upper[pending] = torch.where(shrink_free, low, -torch.inf)
            result[oi, si] = upper
        return result


def stow_aperture_commands(previous, opened, closed, immediate, count, dt):
    """Mirror the unchanged task ramp and the shared float32 publication limiter."""
    from gr00t.rl.robot_control.execution import GRIPPER_COMMAND_MAX_SPEED_RAD_S

    previous, opened, closed = (value.float() for value in (previous, opened, closed))
    if not len(previous):
        return closed[:, None].expand(-1, count).clone()
    step = GRIPPER_COMMAND_MAX_SPEED_RAD_S * dt
    # After the 50-frame ramp and a full-stroke catch-up, every command is closed.
    settling = 50 + math.ceil(float((opened-closed).abs().max())/step) + 1
    output = closed[:, None].expand(-1, count).clone()
    for tick in range(min(count, settling)):
        fraction = previous.new_tensor(min((tick+1)/50., 1.))
        target = torch.where(immediate, closed, (1.-fraction)*opened+fraction*closed)
        previous = previous + (target-previous).clamp(-step, step)
        output[:, tick] = previous
    return output


def stow_path_clear(planner, fsm, state, rows, positions, orientations, lengths):
    """Certify published EE references and their closing hand, including final hold.

    The measured start and reference zero share t=0. Holding the last EE pose
    while closure finishes does not create a fresh initial-contact allowance.
    """
    from gr00t.rl.robot_control.execution import GRIPPER_COMMAND_MAX_SPEED_RAD_S
    if not len(rows):
        return torch.empty(0, device=rows.device, dtype=torch.bool)
    dt = float(planner.pregrasp_environment.dt)
    opened, closed = fsm.q_open[rows], fsm.q_closed[rows]
    immediate = ((fsm.stage[rows] == int(fsm.Stage.STOW_ARM_AFTER_PULL)) |
                 (fsm.stage[rows] == int(fsm.Stage.STOW_ARM_AFTER_PUSH)))
    previous = state['gripper_command'][rows, 0]
    finish = 50 + math.ceil(float((opened-closed).abs().max())/
                           (GRIPPER_COMMAND_MAX_SPEED_RAD_S*dt)) + 1
    count = max(positions.shape[1], finish)
    angles = stow_aperture_commands(previous, opened, closed, immediate, count, dt)
    tick = torch.arange(count, device=rows.device)[None]
    index = torch.minimum(tick, (lengths-1).long()[:, None])
    pp = positions.gather(1, index[..., None].expand(-1, -1, 3))
    qq = orientations.gather(1, index[..., None].expand(-1, -1, 4))
    # Check until each row has reached both its last EE reference and closed jaw.
    not_closed = (angles-closed[:, None]).abs() > 1e-7
    closure_end = torch.where(not_closed, tick, -1).amax(-1)+2
    final_lengths = torch.maximum(lengths.long(), closure_end.clamp_max(count)) + 1
    pp = torch.cat((state['ee_pos'][rows, None].to(pp), pp), 1)
    qq = torch.cat((state['ee_orn'][rows, None].to(qq), qq), 1)
    angles = torch.cat((state['gripper_position'][rows, :1], angles), 1)
    planner.retract_scene.update(state)
    geometry = GripperTransitGeometry(planner.retract_scene, rows,
                                     planner.joint_grasp_model, angles)
    active = torch.arange(count+1, device=rows.device)[None] < final_lengths[:, None]
    gap = geometry.clearance(pp, qq, .0061, active)
    clock = (torch.arange(count+1, device=rows.device).to(pp)-1).clamp_min(0)[None]*dt
    return contact_departure(gap, active, dt, sample_times_s=clock, endpoint_clearance_m=.006)
