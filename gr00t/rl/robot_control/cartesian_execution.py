"""Cartesian feedback at the EE publication boundary, independent of tasks.

The caller owns every reference sample and its timestamp. This adapter maps
references/measurements into a small, fixed world-oriented frame and maps only
position correction back to the low-level input frame. It cannot pace a path.
"""

import torch

from gr00t.rl.robot_control.cartesian_motion import CartesianMotionFeedback
from gr00t.rl.robot_control.motion_math import _quat_rotate_inverse
from gr00t.rl.robot_control.planning_geometry import _quat_rotate


class CartesianFeedbackExecution:
    def __init__(self, count, device, *, config=None, input_conditioner=None,
                 residual_conditioner=None, feedback=None):
        self.rows = torch.arange(count, device=device)
        self.feedback = (feedback if feedback is not None else
                         CartesianMotionFeedback(count, device, config=config))
        self.origin = torch.zeros(count, 3, device=device, dtype=torch.float64)
        self.reference = torch.zeros_like(self.origin)
        self.command = torch.zeros_like(self.origin)
        self.dispatched_command = torch.zeros_like(self.origin)
        self.requested_local = torch.zeros_like(self.origin)
        self.input_quaternion = torch.zeros(count, 4, device=device, dtype=torch.float64)
        self.orientation_reference = torch.zeros_like(self.input_quaternion)
        self.orientation_reference[:, 0] = 1
        self.dispatched_ready = torch.zeros(count, device=device, dtype=torch.bool)
        self.ready = torch.zeros(count, device=device, dtype=torch.bool)
        self.available = torch.zeros_like(self.ready)
        self.observation_pending = torch.ones_like(self.ready)
        self.reference_local = torch.zeros(count, 3, device=device, dtype=torch.float64)
        self.token = torch.full((count,), -1, device=device, dtype=torch.int64)
        self.publish_count = torch.zeros(count, device=device, dtype=torch.int32)
        self.axis = torch.zeros(count, 3, device=device)
        self.axis[:, 2] = -1
        self.transverse_speed = torch.full((count,), .02, device=device)
        self.state = None
        self.input_conditioner = input_conditioner
        self.residual_conditioner = residual_conditioner

    def prepare(self, state, token):
        """Start a control tick; token identifies a caller-owned motion instance."""
        self.state = state
        self.observation_pending |= self.token != token
        self.token.copy_(token)
        self.publish_count.zero_()
        self.transverse_speed.fill_(.02)

    def restart(self, rows):
        """Restart motion observation, retaining the continuous EE inverse bias."""
        self.observation_pending[rows] = True

    def disable(self, rows):
        """Joint commands pass through unchanged and invalidate EE history."""
        self.ready[rows] = False
        self.available[rows] = False
        self.observation_pending[rows] = True
        self.dispatched_ready[rows] = False

    def held_targets(self, rows, incoming):
        """Continue an implicit local hold without reintegrating our last command."""
        physical = torch.where(self.available[rows, None], self.reference_local[rows], incoming.double())
        return physical, physical

    def publish(self, rows, position, orientation, env, *, physical=None):
        """Correct an already-timed local command without changing orientation.

        Optional physical is authoritative when a legacy command path still
        contains an inherited inverse bias. The middleware owns compensation;
        a caller's inherited command correction must not be added a second time.
        All local inputs use the same goal-reference frame/center convention.
        """
        if self.state is None:
            raise RuntimeError('Cartesian feedback requires prepare(state, token) before publication')
        actual_world = self.state['ee_pos'][rows].double()
        fresh = ~self.ready[rows]
        new_rows = rows[fresh]
        self.origin[new_rows] = actual_world[fresh]
        if len(new_rows):
            self.feedback.begin(new_rows, torch.zeros_like(actual_world[fresh]),
                                self.state['ee_orn'][new_rows],
                                axis=self.axis[new_rows],
                                transverse_speed=self.transverse_speed[new_rows])
        restarted = rows[~fresh & self.observation_pending[rows]]
        if len(restarted):
            self.feedback.begin(restarted,
                self.state['ee_pos'][restarted].double() - self.origin[restarted],
                self.state['ee_orn'][restarted], axis=self.axis[restarted],
                transverse_speed=self.transverse_speed[restarted], preserve_correction=True)
        self.ready[rows] = True
        self.observation_pending[rows] = False
        goal_origin = env.get_goal_reference_origin()[rows].double()
        goal_q = env.get_goal_reference_quat()[rows].double()
        center = env.get_goal_center_offset_local()[rows].double()
        frame_shift = goal_origin - self.origin[rows]
        reference_local = position if physical is None else physical
        reference = frame_shift + _quat_rotate(goal_q, reference_local.double() + center)
        actual = actual_world - self.origin[rows]
        self.feedback.axis[rows] = self.axis[rows]
        self.feedback.transverse_speed[rows] = self.transverse_speed[rows]
        previous = (self.feedback.offset[rows].clone()
                    if self.residual_conditioner is not None else None)
        corrected = self.feedback.command(rows, reference, actual, float(env.dt))
        if self.residual_conditioner is not None:
            corrected = self.residual_conditioner.apply(
                self, rows, previous, reference, corrected, env)
        self.reference[rows] = reference
        self.command[rows] = corrected
        self.reference_local[rows] = reference_local.double()
        self.available[rows] = True
        self.publish_count[rows] += 1
        correction_local = _quat_rotate_inverse(goal_q, self.feedback.offset[rows].double())
        requested = (reference_local.double() + correction_local).to(position.dtype)
        self.requested_local[rows] = requested.double()
        self.input_quaternion[rows] = goal_q
        self.orientation_reference[rows] = orientation.double()
        self.dispatched_ready[rows] = False
        if self.input_conditioner is not None:
            return self.input_conditioner.publish(
                self, rows, requested, orientation, env, fresh=fresh,
            )
        return requested

    def accept_dispatched_local(self, rows, local_position, dt):
        """Back-calculate the actual downstream input clipping once per tick.

        Compare in the publication input frame, before physics moves that frame.
        A moving body frame or world-coordinate quantization is not actuator
        saturation. Both commands here cross the identical float32 boundary.
        """
        if self.input_conditioner is not None:
            return self.input_conditioner.accept_dispatched_local(self, rows, local_position, dt)
        difference = local_position.double() - self.requested_local[rows]
        clipped = difference.abs().amax(-1) > 0
        rows = rows[clipped]
        if not len(rows) or self.feedback.config.integral_gain == 0:
            return
        difference = _quat_rotate(self.input_quaternion[rows], difference[clipped])
        cfg = self.feedback.config
        previous = self.feedback.integral[rows]
        integral = previous + min(dt / cfg.anti_windup_s, 1.) * difference.to(
            self.feedback.integral)
        # Existing internal slew saturation may leave a bounded backlog on a
        # different axis. External clipping cannot truncate that unrelated state
        # or increase any backlog beyond its existing bound.
        lower = previous.clamp_max(-cfg.correction_limit_m)
        upper = previous.clamp_min(cfg.correction_limit_m)
        self.feedback.integral[rows] = integral.clamp(min=lower, max=upper)

    def record_dispatched_world(self, rows, world_position):
        """Observe the same processed EE command that the dataset records."""
        self.dispatched_command[rows] = world_position.double() - self.origin[rows]
        self.dispatched_ready[rows] = True

    def observe_dispatched_response(self, rows, state, dt):
        """Update an optional response model once after the real physics tick.

        Task motion gates may observe zero or several times; they must not
        advance a controller's dynamic model. The runtime owns this callback.
        """
        observe_response = getattr(self.feedback, 'observe_response', None)
        if observe_response is not None:
            observe_response(rows, self.dispatched_command[rows],
                             state['ee_pos'][rows].double()-self.origin[rows],
                             self.dispatched_ready[rows], dt)

    def requested_position_correction_world(self, rows):
        """Total position correction, independent of the feedback algorithm.

        This is the middleware request before downstream clipping. A caller
        recording that request must not reconstruct it from an integrator:
        feedforward or input conditioning may also contribute to the command.
        Actual dispatched commands remain available separately.
        """
        return self.command[rows] - self.reference[rows]

    def annotate_reference(self, state, rows):
        """Expose physical intent to every planner, including pure functions.

        The existing ee_goal_* channels retain the actual low-level commands.
        A validity mask makes joint/model/terminal rows explicit without
        confusing their measured pose or dispatched command with EE intent.
        """
        state['ee_reference_cart_world'] = self.origin + self.reference
        state['ee_reference_orn_quat_world'] = self.orientation_reference.clone()
        valid = torch.zeros_like(self.available)
        valid[rows] = True
        state['ee_reference_valid'] = valid

    def observe(self, rows, actual_world, reference_world, dt, actual_q=None, reference_q=None):
        """Report physical motion; only the caller may interpret a stall."""
        if self.input_conditioner is not None:
            command = self.input_conditioner.effective_position_world(self, rows).double() - self.origin[rows]
        else:
            command = torch.where(self.dispatched_ready[rows, None],
                                  self.dispatched_command[rows], self.command[rows])
        return self.feedback.observe(rows, actual_world.double() - self.origin[rows],
            reference_world.double() - self.origin[rows], dt, actual_q, reference_q,
            command_position=command)
