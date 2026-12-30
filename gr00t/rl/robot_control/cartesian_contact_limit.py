"""Do not grow position compensation into measured gripper reaction forces.

Constrains compensation only, never the caller's timed reference. Each loaded
body contributes its own halfspace; opposing finger reactions must not cancel.
"""
import math
import torch
from gr00t.rl.robot_control.cartesian_contact_projection import project_contact_increment


class ContactCompensationLimit:
    def __init__(self, force_provider, *, minimum_force_N=5.):
        if not math.isfinite(minimum_force_N) or minimum_force_N <= 0:
            raise ValueError('Positive finite contact threshold required')
        self.force_provider = force_provider
        self.minimum_force_N = minimum_force_N
        self.target_direction = None

    def normals(self, execution, rows, env):
        forces = self.force_provider(env, execution.state, rows, torch.float64)
        forces = torch.where(torch.isfinite(forces).all(-1, keepdim=True), forces, 0.)
        forces = execution.vector_from_world(rows, forces)
        magnitude = forces.norm(dim=-1, keepdim=True)
        normals = torch.where(magnitude >= self.minimum_force_N,
                              forces / magnitude.clamp_min(1e-12), 0.)
        if self.target_direction is not None:
            direction = self.target_direction[rows]
            opposed = (forces * direction[:, None]).sum(-1).amin(-1) <= -self.minimum_force_N
            # Do not rotate a rejected forward increment into another direction
            # that still advances compensation toward the blocked target.
            target_normal = torch.where(opposed[:, None], -direction, 0.)
            normals = torch.cat((normals, target_normal[:, None]), 1)
        return normals

    def project(self, execution, rows, env, delta, previous, speed):
        normals = self.normals(execution, rows, env)
        loaded = normals.norm(dim=-1).amax(-1) > .5
        selected = delta.clone()
        if bool(loaded.any()):
            chosen = rows[loaded]
            selected[loaded] = project_contact_increment(
                delta[loaded], normals[loaded], speed_step=speed * float(env.dt),
                axis=execution.feedback.axis[chosen],
                transverse_step=execution.transverse_speed[chosen] * float(env.dt),
                transverse_limited=execution.transverse_speed[chosen] < .02,
                previous=previous[loaded],
                correction_limit_m=execution.feedback.config.correction_limit_m)
        return selected

    def apply(self, execution, rows, previous, reference, corrected, env):
        f = execution.feedback
        if 'ee_pos' in execution.state and hasattr(execution, 'origin'):
            if self.target_direction is None:
                self.target_direction = torch.zeros_like(execution.origin)
            error = reference.double() - (execution.domain_from_world(rows, execution.state['ee_pos'][rows])-execution.origin[rows])
            self.target_direction[rows] = error / error.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        loaded = self.normals(execution, rows, env).norm(dim=-1).amax(-1) > .5
        if not bool(loaded.any()):
            return corrected
        delta = self.project(execution, rows, env, f.offset[rows]-previous,
                             previous, f.config.correction_speed_m_s)
        selected = torch.where(loaded[:, None], previous + delta, f.offset[rows])
        difference = selected - f.offset[rows]
        if f.config.integral_gain > 0:
            # Remove the rejected increment immediately, and any inward
            # backlog left by slew saturation or downstream anti-windup.
            integral = f.integral[rows] + difference
            integral_delta = self.project(execution, rows, env, integral-previous,
                                           previous, f.config.correction_speed_m_s)
            f.integral[rows] = torch.where(loaded[:, None], previous+integral_delta, integral)
        f.offset[rows] = selected
        changed = (difference != 0).any(-1)
        return torch.where(changed[:, None], reference + selected, corrected)

    def constrain_raw_proposal(self, execution, rows, env, proposal, previous, speed):
        loaded = self.normals(execution, rows, env).norm(dim=-1).amax(-1) > .5
        if not bool(loaded.any()):
            return proposal
        projected = previous + self.project(execution, rows, env, proposal-previous, previous, speed)
        return torch.where(loaded[:, None], projected, proposal)

    def raw_candidates_allowed(self, execution, rows, env, offsets, previous):
        normals = self.normals(execution, rows, env)
        dot = ((offsets-previous[:, None])[:, :, None] * normals[:, None]).sum(-1)
        return (dot >= -1e-12).all(-1)

    def limit_integral(self, execution, rows, env):
        f = execution.feedback
        if f.config.integral_gain <= 0:
            return
        loaded = self.normals(execution, rows, env).norm(dim=-1).amax(-1) > .5
        if not bool(loaded.any()):
            return
        previous = f.offset[rows]
        delta = self.project(execution, rows, env, f.integral[rows]-previous,
                             previous, f.config.correction_speed_m_s)
        f.integral[rows] = torch.where(loaded[:, None], previous+delta, f.integral[rows])
