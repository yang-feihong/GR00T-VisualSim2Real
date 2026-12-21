"""Task-independent conditioning of position requests for a biased EE actuator.

The input model is an injected robot adapter. This module owns raw command
continuity and conditioned-frame antiwindup; it never samples a trajectory,
changes a quaternion, or interprets contact/task completion.
"""

import math

import torch

from gr00t.rl.robot_control.planning_geometry import _quat_rotate
from gr00t.rl.robot_control.motion_math import _quat_rotate_inverse

NUMERICAL_FALLBACKS = ("retain", "withdraw")


def inverse_position(desired, root, filtered, correction, follow):
    inverse = filtered.double() + _quat_rotate_inverse(correction.double(), desired.double()-root.double())
    return torch.where(follow[:, None], desired.double(), inverse)


def bounded_proposal(reference, desired_raw, previous_raw_correction, *, speed, limit, axis, transverse_speed, dt):
    """Bound raw correction independently of the residual feedback state.

    A discontinuous ownership handoff can put the retained output outside the
    correction box relative to the new reference. Unwind it at bounded speed;
    an immediate magnitude clamp would itself produce an output jump.
    """
    proposed=(desired_raw-reference).clamp(-limit,limit)
    delta=(proposed-previous_raw_correction).clamp(-speed*dt,speed*dt)
    transverse=delta-(delta*axis).sum(-1,keepdim=True)*axis
    fraction=(transverse_speed[:,None]*dt/transverse.norm(dim=-1,keepdim=True).clamp_min(1e-12)).clamp_max(1)
    fraction=torch.where((transverse_speed<.02)[:,None],fraction,torch.ones_like(fraction))
    return (previous_raw_correction+fraction*delta).clamp(
        min=previous_raw_correction.clamp_max(-limit),
        max=previous_raw_correction.clamp_min(limit))


def select_conditioned(scores, conditioned_positions, desired, *, tolerance=1e-5,
                       fallback_index=5):
    """Select a regular input, or an explicitly supplied bounded fallback.

    The default candidate 5 retains the previous raw compensation. The caller
    may instead select the final candidate, which withdraws toward zero under
    the same correction bounds. Neither fallback certifies numerical safety.
    """
    safe=torch.isfinite(scores)&(scores<=tolerance)
    costs=(conditioned_positions.double()-desired[:,None].double()).square().sum(-1)
    costs=torch.where(safe,costs,torch.inf)
    chosen=costs.argmin(-1)
    no_safe=~safe.any(-1)
    chosen=torch.where(no_safe,torch.full_like(chosen,fallback_index),chosen)
    # Normal input remains exact; grid search is only numerical protection.
    chosen=torch.where(safe[:,0],torch.zeros_like(chosen),chosen)
    return chosen,no_safe


def backcalculate(integral, conditioned_difference, *, dt, tau, limit):
    proposed=integral+min(dt/tau,1.)*conditioned_difference.to(integral)
    return proposed.clamp(min=integral.clamp_max(-limit),max=integral.clamp_min(limit))


SIGNED_FRACTIONS = (1., .75, .5, .25, .125, 0., -.125, -.25, -.5, -.75, -1.)


def bounded_candidates(previous,proposed,*,speed_m_s,limit_m,axis,transverse_speed,dt,grid_levels=3):
    """Allow bounded withdrawal/search when the retained input became irregular.

    Every candidate respects per-axis slew and caller's transverse limit. The
    magnitude box includes an out-of-bound retained handoff correction, allowing
    continuous withdrawal without increasing its bound. Only correction is searched.
    """
    fractions=previous.new_tensor(SIGNED_FRACTIONS)
    signed=previous[:,None]+fractions[None,:,None]*(proposed-previous)[:,None]
    step=float(speed_m_s)*float(dt)
    if grid_levels<3 or grid_levels%2!=1:raise ValueError('Odd grid with a retained center required')
    coordinates=torch.linspace(-1.,1.,grid_levels,device=previous.device,dtype=previous.dtype)
    grid=torch.cartesian_prod(coordinates,coordinates,coordinates)
    nearby=previous[:,None]+step*grid[None]
    toward_zero=previous+(-previous).clamp(-step,step)
    offsets=torch.cat((signed,nearby,toward_zero[:,None]),1).clamp(
        min=previous[:,None].clamp_max(-limit_m), max=previous[:,None].clamp_min(limit_m))
    delta=offsets-previous[:,None]
    ratio=(step/delta.abs().amax(-1,keepdim=True).clamp_min(1e-12)).clamp_max(1)
    transverse=delta-(delta*axis[:,None]).sum(-1,keepdim=True)*axis[:,None]
    transverse_ratio=(transverse_speed[:,None,None]*dt/transverse.norm(dim=-1,keepdim=True).clamp_min(1e-12)).clamp_max(1)
    ratio=torch.where((transverse_speed<.02)[:,None,None],torch.minimum(ratio,transverse_ratio),ratio)
    offsets=previous[:,None]+ratio*delta
    offsets[:,0]=proposed  # exact original publication on normal rows
    offsets[:,5]=previous
    labels=torch.cat((fractions,previous.new_full((grid_levels**3+1,),-2.)))
    kinds=torch.tensor([0,1,1,1,1,2,3,3,3,3,3]+[4]*(grid_levels**3)+[5],device=previous.device,dtype=torch.int32)
    return offsets,labels,kinds


class CartesianInputConditioner:
    """Map physical position intent into an unchanged robot's command interface.

    ``model_factory(env)`` returns an immutable per-tick robot snapshot with
    ``goals(rows, local_positions, quaternions)`` and ``solve(...)``. Candidates
    have shape [rows, candidates, dimensions]. The model must reproduce the
    actual input clipping, frame transformation, and IK without advancing the
    real actuator or its filters. Only its position input is searched.

    This object belongs to one execution instance. Its model factory may share
    a prewarmed numerical backend; live state and raw command bias are private.
    """

    def __init__(self, count, device, model_factory, *, raw_speed_m_s=0.25,
                 command_mapper=None,
                 numerical_fallback="retain"):
        """Optionally calibrate raw input and its intended internal IK goal.

        command_mapper(model, rows, desired, follow, full_inverse) returns
        (raw_nominal_world, intended_internal_goal_world). Its intentional
        mapping offset is not actuator saturation. The upper desired sample
        remains authoritative and is never rewritten by the callback.
        A mapper exposing map_reference additionally receives the independent
        physical reference, before residual compensation.
        numerical_fallback is an explicit startup policy: "retain" keeps the
        previous input when every tested IK result is irregular; "withdraw"
        reduces raw compensation toward zero within the existing input bounds.
        Both preserve the no-safe-candidate diagnostic and caller-owned timing.
        """
        if not math.isfinite(raw_speed_m_s) or raw_speed_m_s <= 0:
            raise ValueError("Raw position correction speed must be positive")
        if numerical_fallback not in NUMERICAL_FALLBACKS:
            raise ValueError(f"Unknown numerical fallback: {numerical_fallback!r}")
        self.model_factory = model_factory
        self.command_mapper = command_mapper
        self.raw_speed_m_s = float(raw_speed_m_s)
        self.numerical_fallback = numerical_fallback
        self.raw_correction = torch.zeros(count, 3, device=device, dtype=torch.float64)
        self.model = None
        self.model_step = None
        self.model_environment = None
        self.diagnostics = {}
        self._effective_clip_step = None
        self._effective_clip_position = None
        self._effective_clip_rows = None

    def publish(self, execution, rows, requested, orientation, env, *, fresh):
        """Condition an already-published reference; keep its timing and pose."""
        fresh_rows = rows[fresh]
        self.raw_correction[fresh_rows] = 0
        if len(fresh_rows):
            reset = getattr(self.command_mapper, 'reset', None)
            if reset is not None:
                reset(fresh_rows)
        if self.model_environment is not env or self.model_step != env.global_steps:
            self.model = self.model_factory(env)
            self.model_environment = env
            self.model_step = env.global_steps
            self._effective_clip_step = None
        model = self.model
        reference = execution.origin[rows] + execution.reference[rows]
        residual = execution.feedback.offset[rows].double().clone()
        desired = reference + residual
        raw_dtype = getattr(env, "teleop_raw_ee_goal_cart", requested).dtype
        quaternion = execution.command_orientation[rows].to(env.teleop_world_ee_goal_orn_quat.dtype)
        selector = getattr(model, "follow_mask", None)
        if selector is None:
            _, _, _, follow = model.goals(rows, requested[:, None], quaternion[:, None])
        else:
            follow = selector(rows, requested[:, None])
        inverse = inverse_position(
            desired, model.root[rows], model.filtered_position[rows],
            model.correction[rows], follow[:, 0],
        )
        intended_goal = desired
        if self.command_mapper is not None:
            reference_mapper = getattr(self.command_mapper, 'map_reference', None)
            if reference_mapper is None:
                inverse, intended_goal = self.command_mapper(
                    model, rows, desired, follow[:, 0], inverse)
            else:
                inverse, intended_goal = reference_mapper(
                    model, rows, reference, desired, follow[:, 0], inverse)
        previous = execution.handoff_previous(rows, reference, self.raw_correction[rows]).clone()
        cfg = execution.feedback.config
        proposal = bounded_proposal(
            reference, inverse, previous, speed=self.raw_speed_m_s,
            limit=cfg.correction_limit_m, axis=execution.feedback.axis[rows].double(),
            transverse_speed=execution.transverse_speed[rows], dt=float(env.dt),
        )
        contact = execution.residual_conditioner
        constrain = getattr(contact, 'constrain_raw_proposal', None)
        allowed = getattr(contact, 'raw_candidates_allowed', None)
        if constrain is not None:
            proposal = constrain(execution, rows, env, proposal, previous, self.raw_speed_m_s)
        offsets, labels, kinds = bounded_candidates(
            previous, proposal, speed_m_s=self.raw_speed_m_s,
            limit_m=cfg.correction_limit_m, axis=execution.feedback.axis[rows].double(),
            transverse_speed=execution.transverse_speed[rows], dt=float(env.dt),
        )
        offsets = execution.handoff_candidates(rows, offsets, previous)
        input_origin = env.get_goal_reference_origin()[rows].double()
        center = env.get_goal_center_offset_local()[rows].double()
        frame = execution.input_quaternion[rows]

        def evaluate(selected_rows, refs, candidates, origin, offset, rotation, q):
            count, length = candidates.shape[:2]
            world = refs[:, None] + candidates
            local = (
                _quat_rotate_inverse(
                    rotation[:, None].expand(count, length, 4).reshape(-1, 4),
                    (world - origin[:, None]).reshape(-1, 3),
                ).reshape(count, length, 3) - offset[:, None]
            ).to(raw_dtype)
            targets, scores, goals = model.solve(
                selected_rows, local, q[:, None].expand(count, length, 4),
            )
            return local, targets, scores, goals

        local, targets, scores, goals = evaluate(
            rows, reference, offsets, input_origin, center, frame, quaternion,
        )
        if allowed is not None:
            admissible = allowed(execution, rows, env, offsets, previous)
            scores = scores.masked_fill(~admissible, torch.inf)
        chosen, no_safe = select_conditioned(
            scores, goals[0], intended_goal,
            fallback_index=scores.shape[1]-1 if self.numerical_fallback == "withdraw" else 5,
        )
        batch = torch.arange(len(rows), device=rows.device)
        if allowed is not None:
            chosen = torch.where(no_safe & ~admissible[batch, chosen], 5, chosen)
        output = local[batch, chosen].clone()
        correction = offsets[batch, chosen].clone()
        selected_score = scores[batch, chosen].clone()
        selected_targets = targets[batch, chosen].clone()
        selected_goals = [value[batch, chosen].clone() for value in goals]
        selected_labels = labels[chosen].clone()
        selected_kinds = kinds[chosen].clone()
        if bool(no_safe.any()):
            retry = torch.nonzero(no_safe, as_tuple=False).flatten()
            selected_rows = rows[retry]
            dense, dense_labels, dense_kinds = bounded_candidates(
                previous[retry], proposal[retry], speed_m_s=self.raw_speed_m_s,
                limit_m=cfg.correction_limit_m,
                axis=execution.feedback.axis[selected_rows].double(),
                transverse_speed=execution.transverse_speed[selected_rows],
                dt=float(env.dt), grid_levels=17,
            )
            dense = execution.handoff_candidates(selected_rows, dense, previous[retry])
            dl, dt, ds, dg = evaluate(
                selected_rows, reference[retry], dense, input_origin[retry],
                center[retry], frame[retry], quaternion[retry],
            )
            if allowed is not None:
                dense_admissible = allowed(execution, selected_rows, env, dense, previous[retry])
                ds = ds.masked_fill(~dense_admissible, torch.inf)
            dc, unhandled = select_conditioned(
                ds, dg[0], intended_goal[retry],
                fallback_index=ds.shape[1]-1 if self.numerical_fallback == "withdraw" else 5,
            )
            db = torch.arange(len(retry), device=rows.device)
            if allowed is not None:
                dc = torch.where(unhandled & ~dense_admissible[db, dc], 5, dc)
            output[retry] = dl[db, dc]
            correction[retry] = dense[db, dc]
            selected_score[retry] = ds[db, dc]
            selected_targets[retry] = dt[db, dc]
            for destination, value in zip(selected_goals, dg):
                destination[retry] = value[db, dc]
            selected_labels[retry] = dense_labels[dc]
            selected_kinds[retry] = dense_kinds[dc]
            no_safe[retry] = unhandled
        execution.finish_handoff(rows, inverse, reference+correction)
        self.raw_correction[rows] = correction
        if cfg.integral_gain > 0:
            difference = selected_goals[0].double() - intended_goal
            execution.feedback.integral[rows] = backcalculate(
                execution.feedback.integral[rows], difference, dt=float(env.dt),
                tau=cfg.anti_windup_s, limit=cfg.correction_limit_m,
            )
        limit_integral = getattr(contact, 'limit_integral', None)
        if limit_integral is not None:
            limit_integral(execution, rows, env)
        execution.command[rows] = reference + correction - execution.origin[rows]
        execution.requested_local[rows] = output.double()
        values = {
            "conditioned_residual_bias_world": residual,
            "raw_command_correction_world": correction,
            "conditioned_requested_position": desired,
            "model_conditioned_position": selected_goals[0],
            "model_conditioned_quaternion": selected_goals[1],
            "model_public_position": selected_goals[2],
            "model_joint_target": selected_targets,
            "model_jacobian": model.J[rows],
            "ik_guard_fraction": selected_labels,
            "ik_guard_candidate_kind": selected_kinds,
            "ik_guard_proposed_kkt": scores[:, 0],
            "ik_guard_selected_kkt": selected_score,
            "ik_guard_no_safe_candidate": no_safe,
            "ik_guard_applied": (correction != proposal).any(-1),
        }
        if self.command_mapper is not None:
            values['input_mapping_intended_goal_world'] = intended_goal
        if cfg.derivative_gain_s > 0:
            values['tracking_error_derivative_world'] = execution.feedback.error_derivative[rows]
            values['requested_derivative_correction_world'] = execution.feedback.derivative_requested[rows]
        for name, value in values.items():
            if name not in self.diagnostics:
                self.diagnostics[name] = torch.zeros(
                    len(execution.rows), *value.shape[1:], device=value.device,
                    dtype=value.dtype,
                )
            self.diagnostics[name][rows] = value
        return output

    def accept_dispatched_local(self, execution, rows, local_position, dt):
        """Return clipping to the physical frame; retain the actual raw bias."""
        if self.model is None:
            return
        difference = local_position.double() - execution.requested_local[rows]
        changed = difference.abs().amax(-1) > 0
        if not bool(changed.any()):
            return
        selected_rows = rows[changed]
        local = local_position[changed]
        q = execution.orientation_reference[selected_rows].to(
            self.model.env.teleop_world_ee_goal_orn_quat.dtype,
        )
        candidates = torch.stack((execution.requested_local[selected_rows].to(local), local), 1)
        position, _, _, _ = self.model.goals(
            selected_rows, candidates, q[:, None].expand(len(selected_rows), 2, 4),
        )
        # Observation uses the final physical goal, including an additional
        # downstream clip. Keep the publication forecast unchanged for audit.
        # Allocate/update this override only when an input actually changed.
        if self._effective_clip_step != self.model_step:
            if self._effective_clip_position is None:
                self._effective_clip_position = torch.zeros_like(
                    self.diagnostics['model_conditioned_position'])
                self._effective_clip_rows = torch.zeros_like(execution.ready)
            self._effective_clip_rows.zero_()
            self._effective_clip_step = self.model_step
        self._effective_clip_position[selected_rows] = position[:, 1]
        self._effective_clip_rows[selected_rows] = True
        cfg = execution.feedback.config
        if cfg.integral_gain > 0:
            execution.feedback.integral[selected_rows] = backcalculate(
                execution.feedback.integral[selected_rows],
                position[:, 1].double() - position[:, 0].double(),
                dt=dt, tau=cfg.anti_windup_s, limit=cfg.correction_limit_m,
            )
        self.raw_correction[selected_rows] += _quat_rotate(
            execution.input_quaternion[selected_rows], difference[changed],
        )

        limit_integral = getattr(execution.residual_conditioner, 'limit_integral', None)
        if limit_integral is not None:
            limit_integral(execution, selected_rows, self.model.env)

    def effective_position_world(self, execution, rows):
        """Last dispatched goal in the physical domain used by motion gates.

        Raw public u remains the dataset action. With a nonidentity actuator
        transform, u is not the physical position target seen by the actuator.
        This accessor neither advances the model nor changes its state.
        """
        if not len(rows):
            return execution.command[rows] + execution.origin[rows]
        if 'model_conditioned_position' not in self.diagnostics:
            raise RuntimeError('Effective position observation requires a published EE command')
        position = self.diagnostics['model_conditioned_position'][rows]
        if self._effective_clip_position is not None and self._effective_clip_step == self.model_step:
            position = torch.where(self._effective_clip_rows[rows, None],
                                   self._effective_clip_position[rows], position)
        return position
