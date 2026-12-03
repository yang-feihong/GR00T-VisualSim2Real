"""Original gripper collision meshes at the commanded aperture during passive EE transit."""
import math

import torch

from gr00t.rl.robot_control.planning_geometry import _quat_rotate as rotate
from gr00t.rl.robot_control.path_acceptance import contact_departure
from gr00t.rl.robot_control.precision import planning_precision


class GripperTransitGeometry:
    """The same immutable original convex parts used by joint grasp planning.

    A single aperture column is a static roadmap query. Multiple columns are
    the exact aperture schedule of an already timed command trajectory.
    """
    supports_query_mask = True
    # Vertex reconstruction remains bounded by OriginalMeshScene's workspace.
    # Larger pose batches amortize the unchanged original-mesh query launches.
    query_batch_size = 512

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

            fixed = fixed_center[None, :, None] + signs[None, None] * fixed_half[None, :, None]
            moving = moving_center[None, :, None] + signs[None, None] * moving_half[None, :, None]
            moving = rotate(turn[:, None, None], moving) + model.pivot
            local = torch.cat((fixed.expand(len(oi),-1,-1,-1), moving), 1)
            world = p[:, None, None] + rotate(q[:, None, None], local)
            upper = p.new_full((len(oi),), maximum_distance)
            part_clear = self.scene.clear(self.rows[oi], world, upper[:,None])
            pending = torch.where(~part_clear.all(-1))[0]
            if len(pending):
                # Each part already clear at the largest inflation remains
                # clear at every smaller bisection margin for this same pose.
                # Cache that exact result; every unresolved original part still
                # uses the identical mesh query and all twelve iterations.
                parts = torch.where((~part_clear[pending]).any(0))[0]
                scene = self.scene.select_parts(parts)
                pending_world = world[pending][:, parts]
                query = scene.clearance_query(self.rows[oi[pending]],pending_world,maximum_distance)
                def free(inflation):
                    return query(inflation[:,None]).all(-1)
                radius = torch.maximum(fixed_half.amax(), moving_half.amax())
                low = -radius.expand(len(pending)).clone()
                high = upper[pending]
                shrink_free = free(low)
                for _ in range(12):
                    mid = (low+high)/2
                    clear = free(mid)
                    low = torch.where(clear, mid, low)
                    high = torch.where(clear, high, mid)
                upper[pending] = torch.where(shrink_free, low, -torch.inf)
            result[oi, si] = upper
        return result

    @planning_precision
    def positive_clearance(self, positions, orientations, maximum_distance, query_mask):
        """Volume-cover proximity for soft ranking; never a hard certificate."""
        if positions.is_cuda:
            from gr00t.rl.auto_open.gripper_soft_clearance import supports_soft_cover, soft_clearance
            if supports_soft_cover(self.scene.scene):
                return soft_clearance(self,positions,orientations,maximum_distance,query_mask)
        return self.clearance(positions,orientations,maximum_distance,query_mask).clamp_min(0)


def stow_gripper_target(steps, opened, closed, immediate, delay_steps, held):
    """The shared task target before the command buffer's aperture slew."""
    fraction = ((steps-delay_steps).float()/50.).clamp(0.,1.)
    target = torch.where(immediate,closed,(1.-fraction)*opened+fraction*closed)
    return torch.where(steps<=delay_steps,held,target)


def stow_aperture_commands(previous, opened, closed, immediate, count, dt, *, delay_steps=None):
    """Mirror the unchanged task ramp and the shared float32 publication limiter."""
    from gr00t.rl.robot_control.execution import GRIPPER_COMMAND_MAX_SPEED_RAD_S

    previous, opened, closed = (value.float() for value in (previous, opened, closed))
    if not len(previous):
        return closed[:, None].expand(-1, count).clone()
    delay_steps = torch.zeros_like(previous,dtype=torch.long) if delay_steps is None else delay_steps
    held = previous.clone()
    step = GRIPPER_COMMAND_MAX_SPEED_RAD_S * dt
    # After the 50-frame ramp and a full-stroke catch-up, every command is closed.
    settling = int(delay_steps.max()) + 50 + math.ceil(float((opened-closed).abs().max())/step) + 1
    output = closed[:, None].expand(-1, count).clone()
    for tick in range(min(count, settling)):
        target = stow_gripper_target(torch.full_like(delay_steps,tick+1),
                                     opened,closed,immediate,delay_steps,held)
        previous = previous + (target-previous).clamp(-step, step)
        output[:, tick] = previous
    return output


def stow_path_clear(planner, fsm, state, rows, positions, orientations, lengths, *, delay_steps=None, _handle_cost=False):
    """Certify published EE references and their closing hand, including final hold.

    The preceding EE/aperture commands establish the command trajectory's
    initial clearance. Measured tracking state must not replace that origin.
    Initial overlap uses the shared departure deadline and permanent-separation
    rule. Closing timing uses handle distance and the shared exterior-volume cost.
    """
    from gr00t.rl.robot_control.execution import GRIPPER_COMMAND_MAX_SPEED_RAD_S
    if not len(rows):
        empty = torch.empty(0, device=rows.device, dtype=torch.bool)
        return (empty,positions.new_empty(0)) if _handle_cost else empty
    dt = float(planner.planning_environment.dt)
    opened, closed = fsm.q_open[rows], fsm.q_closed[rows]
    immediate = ((fsm.stage[rows] == int(fsm.Stage.STOW_ARM_AFTER_PULL)) |
                 (fsm.stage[rows] == int(fsm.Stage.STOW_ARM_AFTER_PUSH)))
    previous = state['gripper_command'][rows, 0]
    delay_steps = torch.zeros_like(lengths) if delay_steps is None else delay_steps
    finish = int(delay_steps.max()) + 50 + math.ceil(float((opened-closed).abs().max())/
                           (GRIPPER_COMMAND_MAX_SPEED_RAD_S*dt)) + 1
    count = max(positions.shape[1], finish)
    angles = stow_aperture_commands(previous, opened, closed, immediate, count, dt,
                                   delay_steps=delay_steps)
    tick = torch.arange(count, device=rows.device)[None]
    index = torch.minimum(tick, (lengths-1).long()[:, None])
    pp = positions.gather(1, index[..., None].expand(-1, -1, 3))
    qq = orientations.gather(1, index[..., None].expand(-1, -1, 4))
    # Check until each row has reached both its last EE reference and closed jaw.
    not_closed = (angles-closed[:, None]).abs() > 1e-7
    closure_end = torch.where(not_closed, tick, -1).amax(-1)+2
    final_lengths = torch.maximum(lengths.long(), closure_end.clamp_max(count)) + 1
    pp = torch.cat((positions[:, :1], pp), 1)
    qq = torch.cat((orientations[:, :1], qq), 1)
    angles = torch.cat((previous[:, None], angles), 1)
    planner.retract_scene.update(state)
    geometry = GripperTransitGeometry(planner.retract_scene, rows,
                                     planner.joint_grasp_model, angles)
    active = torch.arange(count+1, device=rows.device)[None] < final_lengths[:, None]
    gap = geometry.clearance(pp, qq, .0061, active)
    clock = (torch.arange(count+1, device=rows.device).to(pp)-1).clamp_min(0)[None]*dt
    valid = contact_departure(gap, active, dt, sample_times_s=clock, endpoint_clearance_m=.006)
    if not _handle_cost:
        return valid
    handle = planner._retract_handle_geometry(state,rows,angles)
    handle_gap = handle.positive_clearance(pp,qq,.0301,active)
    penalty = 8.*((.03-handle_gap.clamp_min(0)).clamp_min(0)/.03).square()
    from gr00t.rl.auto_open.gripper_soft_region import RED_REGION_COST_WEIGHT
    exterior = planner._retract_soft_region(state, rows).penalty(pp, qq, angles)
    penalty = penalty + RED_REGION_COST_WEIGHT*exterior
    intervals = (clock[:,1:]-clock[:,:-1]) * (active[:,1:] & active[:,:-1])
    score = (((penalty[:,1:]+penalty[:,:-1])*.5)*intervals).sum(-1)
    return valid,score


def select_stow_closure(planner, fsm, state, rows, positions, orientations, lengths):
    """Select a certified closing schedule using the whole-path soft cost.

    Closing is part of the hand trajectory: a collision-free simultaneous
    schedule can still be worse than withdrawing first and closing farther
    from the handle. The same exterior atlas penalizes room/frame proximity;
    the panel remains excluded from this soft objective.
    """
    delay = torch.zeros_like(lengths)
    scored = hasattr(planner,'_retract_handle_geometry')
    result = stow_path_clear(planner,fsm,state,rows,positions,orientations,lengths,
                            delay_steps=delay,_handle_cost=scored)
    simultaneous,score = result if scored else (result,positions.new_zeros(len(rows)))
    admitted = simultaneous.clone()
    pending = torch.where(~admitted | (score>0))[0]
    delayed = torch.zeros_like(admitted)
    delayed_score = score.new_zeros(len(rows))
    if len(pending):
        candidate_delay = lengths[pending]
        result = stow_path_clear(planner,fsm,state,rows[pending],positions[pending],
            orientations[pending],lengths[pending],delay_steps=candidate_delay,_handle_cost=scored)
        clear,cost = result if scored else (result,score.new_zeros(len(pending)))
        delayed[pending],delayed_score[pending] = clear,cost
        choose = clear & (~simultaneous[pending] | (cost<score[pending]-1e-9))
        delay[pending[choose]] = candidate_delay[choose]
        admitted[pending] |= clear
    return admitted,delay,dict(simultaneous_clear=simultaneous,delayed_clear=delayed,
        simultaneous_soft_cost=score,delayed_soft_cost=delayed_score,closure_delay_steps=delay)
