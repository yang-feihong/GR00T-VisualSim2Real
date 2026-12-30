"""Cartesian feedback at the EE publication boundary, independent of tasks.

The caller owns every reference sample and its timestamp. Coordinated plans
retain HI references and HI feedback history. World task references use a small
world-oriented feedback frame; conversion adapters serve geometry and audit.
This adapter cannot pace a path.
Raw-to-expert ownership changes additionally blend the dispatched pose without
altering the caller's references or their timestamps.
"""

import torch

from gr00t.rl.robot_control.cartesian_motion import CartesianMotionFeedback
from gr00t.rl.robot_control.motion_math import _quat_rotate_inverse, _quat_conjugate, _quat_multiply
from gr00t.rl.robot_control.planning_geometry import _quat_rotate, _slerp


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
        self.command_orientation = self.orientation_reference.clone()
        self.orientation_reference_hi = self.orientation_reference.clone()
        self.handoff_pending = torch.zeros(count, device=device, dtype=torch.bool)
        self.handoff_active = torch.zeros_like(self.handoff_pending)
        self.handoff_first = torch.zeros_like(self.handoff_pending)
        self.handoff_anchor = torch.zeros_like(self.origin)
        self.handoff_angular_speed_rad_s = 1.25
        self.handoff_orientation_hi = self.command_orientation.clone()
        self.dispatched_ready = torch.zeros(count, device=device, dtype=torch.bool)
        self.ready = torch.zeros(count, device=device, dtype=torch.bool)
        self.available = torch.zeros_like(self.ready)
        self.bypassed = torch.zeros_like(self.ready)
        self.observation_pending = torch.ones_like(self.ready)
        self.reference_local = torch.zeros(count, 3, device=device, dtype=torch.float64)
        self.token = torch.full((count,), -1, device=device, dtype=torch.int64)
        self.publish_count = torch.zeros(count, device=device, dtype=torch.int32)
        self.axis = torch.zeros(count, 3, device=device)
        self.axis[:, 2] = -1
        self.transverse_speed = torch.full((count,), .02, device=device)
        self.state = None
        self.height_invariant = torch.zeros_like(self.ready)
        self.env = None
        self.input_conditioner = input_conditioner
        self.residual_conditioner = residual_conditioner

    def _domain_mask(self, rows, values):
        return self.height_invariant[rows].reshape(len(rows), *([1]*(values.ndim-1)))

    def domain_from_world(self, rows, values):
        """Measurement/geometry adapter; never changes a native reference."""
        if not bool(self.height_invariant[rows].any()):
            return values.double()
        origin = self.env.get_goal_reference_origin()[rows].double()
        q = self.env.get_goal_reference_quat()[rows].double()
        center = self.env.get_goal_center_offset_local()[rows].double()
        for _ in range(values.ndim-2):
            origin, q, center = origin[:, None], q[:, None], center[:, None]
        local = _quat_rotate(_quat_conjugate(q), values.double()-origin)-center
        return torch.where(self._domain_mask(rows, values), local, values.double())

    def domain_to_world(self, rows, values):
        if not bool(self.height_invariant[rows].any()):
            return values.double()
        origin = self.env.get_goal_reference_origin()[rows].double()
        q = self.env.get_goal_reference_quat()[rows].double()
        center = self.env.get_goal_center_offset_local()[rows].double()
        for _ in range(values.ndim-2):
            origin, q, center = origin[:, None], q[:, None], center[:, None]
        world = origin + _quat_rotate(q.expand(*values.shape[:-1],4), values.double()+center)
        return torch.where(self._domain_mask(rows, values), world, values.double())

    def vector_from_world(self, rows, values):
        if not bool(self.height_invariant[rows].any()):
            return values.double()
        q = self.env.get_goal_reference_quat()[rows].double()
        for _ in range(values.ndim-2):
            q = q[:, None]
        local = _quat_rotate_inverse(q.expand(*values.shape[:-1],4).reshape(-1,4),
            values.double().reshape(-1,3)).reshape_as(values)
        return torch.where(self._domain_mask(rows, values), local, values.double())

    def vector_to_world(self, rows, values):
        if not bool(self.height_invariant[rows].any()):
            return values.double()
        q = self.env.get_goal_reference_quat()[rows].double()
        for _ in range(values.ndim-2):
            q = q[:, None]
        return torch.where(self._domain_mask(rows, values), _quat_rotate(q, values.double()), values.double())

    def reference_world(self, rows):
        """World geometry for planning/audit, not an execution setpoint."""
        return self.domain_to_world(rows, self.origin[rows]+self.reference[rows])

    def reference_orientation_world(self, rows):
        if not bool(self.height_invariant[rows].any()):
            return self.orientation_reference[rows]
        world = _quat_multiply(self.env.get_goal_reference_quat()[rows].double(),
            self.orientation_reference_hi[rows])
        return torch.where(self.height_invariant[rows,None],world,self.orientation_reference[rows])

    def command_world(self, rows):
        return self.domain_to_world(rows, self.origin[rows]+self.command[rows])

    def prepare(self, state, token):
        """Start a control tick; token identifies a caller-owned motion instance."""
        self.state = state
        self.observation_pending |= self.token != token
        self.token.copy_(token)
        self.publish_count.zero_()
        self.bypassed.zero_()
        self.transverse_speed.fill_(.02)

    def restart(self, rows):
        """Restart motion observation, retaining the continuous EE feedback correction."""
        self.observation_pending[rows] = True

    def disable(self, rows):
        """Joint commands pass through unchanged and invalidate EE history."""
        self.ready[rows] = False
        self.available[rows] = False
        self.observation_pending[rows] = True
        self.dispatched_ready[rows] = False

    def bypass(self, rows):
        """Raw controller owns these rows, including holds, for this tick.

        A later expert publication must start fresh rather than reuse correction
        history from before the model took ownership. Its output
        starts from the last dispatched raw command, independently of reference.
        """
        self.bypassed[rows] = True
        self.handoff_pending[rows] = True
        self.handoff_active[rows] = False
        self.disable(rows)

    def prepare_handoff(self, rows, orientation, dt):
        first = self.handoff_pending[rows].clone()
        self.handoff_first[rows] = first
        self.handoff_active[rows] |= first
        self.handoff_pending[rows] = False
        self.command_orientation[rows] = orientation.double()
        active = self.handoff_active[rows]
        if not bool(active.any()):
            return
        selected = rows[active]
        # Actual post-clipping input, rather than measurement or model intent.
        previous_world = self.state.get('ee_goal_cart_world')
        if previous_world is None:
            # A reference-domain change can occur without a raw-controller
            # state channel. Continue our last published input, never measured FK.
            previous_world = self.env.get_goal_reference_origin().double()+_quat_rotate(
                self.env.get_goal_reference_quat().double(),
                self.requested_local+self.env.get_goal_center_offset_local().double())
        self.handoff_anchor[selected] = self.domain_from_world(selected, previous_world[selected])
        previous_q = self.state.get('ee_goal_orn_quat_world', self.orientation_reference)[selected].double()
        target_q = orientation[active].double()
        native_continuation = self.height_invariant[selected] & ~first[active]
        if bool(native_continuation.any()):
            # The previous native orientation moves with XY/yaw. Holding its
            # old world quaternion here would quietly restore world tracking
            # during the ownership blend.
            moving_previous = _quat_multiply(self.env.get_goal_reference_quat()[selected].double(),
                self.handoff_orientation_hi[selected])
            previous_q = torch.where(native_continuation[:,None], moving_previous, previous_q)
        previous_q = previous_q / previous_q.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        target_q = target_q / target_q.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        chord = torch.minimum((previous_q-target_q).norm(dim=-1),
                              (previous_q+target_q).norm(dim=-1))
        angle = 4*torch.asin((chord/2).clamp(0, 1))
        fraction = (self.handoff_angular_speed_rad_s*dt/angle.clamp_min(1e-12)).clamp_max(1)
        fraction = torch.where(first[active], 0., fraction)
        self.command_orientation[selected] = _slerp(previous_q, target_q, fraction)
        self.handoff_orientation_hi[selected] = _quat_multiply(
            _quat_conjugate(self.env.get_goal_reference_quat()[selected].double()),
            self.command_orientation[selected])

    def handoff_previous(self, rows, reference, previous):
        return torch.where(self.handoff_active[rows, None],
                           self.handoff_anchor[rows]-reference, previous)

    def handoff_candidates(self, rows, offsets, previous):
        # The very first expert output holds the last actual model command.
        return torch.where(self.handoff_first[rows, None, None], previous[:, None], offsets)

    def finish_handoff(self, rows, desired, selected):
        position_ready = (selected-desired).abs().amax(-1) <= 1e-7
        target_q = self.orientation_reference[rows]
        sent_q = self.command_orientation[rows]
        orientation_ready = torch.minimum((target_q-sent_q).norm(dim=-1),
                                           (target_q+sent_q).norm(dim=-1)) <= 1e-7
        done = position_ready & orientation_ready & ~self.handoff_first[rows]
        self.handoff_active[rows] &= ~done

    def held_targets(self, rows, incoming):
        """Continue an implicit local hold without reintegrating our last command."""
        physical = torch.where(self.available[rows, None], self.reference_local[rows], incoming.double())
        return physical, physical

    def publish(self, rows, position, orientation, env, *, physical=None, height_invariant=False):
        """Correct an already-timed local command; preserve upper pose references.

        Orientation passes through except during raw-to-expert output blending;
        that transition uses command history, never orientation tracking error.

        Optional physical is authoritative when a legacy command path still
        contains an inherited feedback correction. The middleware owns compensation;
        a caller's inherited command correction must not be added a second time.
        All local inputs use the same goal-reference frame/center convention.
        """
        if self.state is None:
            raise RuntimeError('Cartesian feedback requires prepare(state, token) before publication')
        self.env = env
        changed = self.ready[rows] & (self.height_invariant[rows] != height_invariant)
        # A change of reference domain retains raw output continuity, but not
        # an integrator expressed in the previous domain.
        switching = rows[changed]
        if len(switching):
            self.disable(switching)
            self.handoff_pending[switching] = True
        self.height_invariant[rows] = height_invariant
        actual_position = self.domain_from_world(rows, self.state['ee_pos'][rows])
        fresh = ~self.ready[rows]
        new_rows = rows[fresh]
        self.origin[new_rows] = torch.where(self.height_invariant[new_rows,None],
            0., actual_position[fresh])
        if len(new_rows):
            self.feedback.begin(new_rows, actual_position[fresh]-self.origin[new_rows],
                                self.state['ee_orn'][new_rows],
                                axis=self.vector_from_world(new_rows, self.axis[new_rows]),
                                transverse_speed=self.transverse_speed[new_rows])
        restarted = rows[~fresh & self.observation_pending[rows]]
        if len(restarted):
            self.feedback.begin(restarted,
                self.domain_from_world(restarted, self.state['ee_pos'][restarted]) - self.origin[restarted],
                self.state['ee_orn'][restarted], axis=self.vector_from_world(restarted, self.axis[restarted]),
                transverse_speed=self.transverse_speed[restarted], preserve_correction=True)
        self.prepare_handoff(rows, orientation, float(env.dt))
        self.ready[rows] = True
        self.observation_pending[rows] = False
        goal_q = env.get_goal_reference_quat()[rows].double()
        reference_local = position if physical is None else physical
        if height_invariant:
            reference = reference_local.double()
        else:
            goal_origin = env.get_goal_reference_origin()[rows].double()
            center = env.get_goal_center_offset_local()[rows].double()
            reference = goal_origin-self.origin[rows]+_quat_rotate(goal_q,reference_local.double()+center)
        actual = actual_position - self.origin[rows]
        self.feedback.axis[rows] = self.vector_from_world(rows, self.axis[rows]).to(self.feedback.axis)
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
        correction_local = torch.where(self.height_invariant[rows,None], self.feedback.offset[rows].double(), correction_local)
        requested = (reference_local.double() + correction_local).to(position.dtype)
        self.requested_local[rows] = requested.double()
        identity = torch.zeros_like(goal_q); identity[:,0] = 1
        self.input_quaternion[rows] = torch.where(self.height_invariant[rows,None], identity, goal_q)
        self.orientation_reference[rows] = orientation.double()
        self.orientation_reference_hi[rows] = _quat_multiply(_quat_conjugate(goal_q),orientation.double())
        self.dispatched_ready[rows] = False
        if self.input_conditioner is not None:
            return self.input_conditioner.publish(
                self, rows, requested, orientation, env, fresh=fresh,
            )
        active = self.handoff_active[rows]
        if bool(active.any()):
            desired_position = self.origin[rows]+self.command[rows]
            delta = (desired_position-self.handoff_anchor[rows]).clamp(
                -self.feedback.config.correction_speed_m_s*float(env.dt),
                self.feedback.config.correction_speed_m_s*float(env.dt))
            delta = torch.where(self.handoff_first[rows, None], 0., delta)
            selected_position = torch.where(active[:, None], self.handoff_anchor[rows]+delta, desired_position)
            self.command[rows] = selected_position-self.origin[rows]
            correction_local = _quat_rotate_inverse(self.input_quaternion[rows], self.command[rows]-reference)
            requested = (reference_local.double()+correction_local).to(position.dtype)
            self.requested_local[rows] = requested.double()
            self.finish_handoff(rows, desired_position, selected_position)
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
        self.dispatched_command[rows] = self.domain_from_world(rows, world_position) - self.origin[rows]
        self.dispatched_ready[rows] = True

    def observe_dispatched_response(self, rows, state, dt):
        """Update an optional response model once after the real physics tick.

        Task motion gates may observe zero or several times; they must not
        advance a controller's dynamic model. The runtime owns this callback.
        """
        observe_response = getattr(self.feedback, 'observe_response', None)
        if observe_response is not None:
            observe_response(rows, self.dispatched_command[rows],
                             self.domain_from_world(rows, state['ee_pos'][rows])-self.origin[rows],
                             self.dispatched_ready[rows], dt)

    def requested_position_correction_world(self, rows):
        """Total position correction, independent of the feedback algorithm.

        This is the middleware request before downstream clipping. A caller
        recording that request must not reconstruct it from an integrator:
        feedforward or input conditioning may also contribute to the command.
        Actual dispatched commands remain available separately.
        """
        difference = self.command[rows] - self.reference[rows]
        if not bool(self.height_invariant[rows].any()):
            return difference
        return self.vector_to_world(rows, difference)

    def annotate_reference(self, state, rows):
        """Expose physical intent to every planner, including pure functions.

        The existing ee_goal_* channels retain the actual low-level commands.
        A validity mask makes joint/model/terminal rows explicit without
        confusing their measured pose or dispatched command with EE intent.
        """
        state['ee_reference_cart_world'] = self.reference_world(self.rows)
        state['ee_reference_orn_quat_world'] = self.reference_orientation_world(self.rows)
        state['ee_reference_cart_hi'] = self.reference_local.clone()
        state['ee_reference_orn_quat_hi'] = self.orientation_reference_hi.clone()
        state['ee_reference_height_invariant'] = self.height_invariant.clone()
        valid = torch.zeros_like(self.available)
        valid[rows] = True
        state['ee_reference_valid'] = valid

    def observe(self, rows, actual_world, reference_world, dt, actual_q=None, reference_q=None):
        """Report physical motion; only the caller may interpret a stall."""
        if self.input_conditioner is not None:
            command = self.domain_from_world(rows, self.input_conditioner.effective_position_world(self, rows)) - self.origin[rows]
        else:
            command = torch.where(self.dispatched_ready[rows, None],
                                  self.dispatched_command[rows], self.command[rows])
        return self.feedback.observe(rows, self.domain_from_world(rows, actual_world) - self.origin[rows],
            torch.where(self.height_invariant[rows,None], self.reference[rows], reference_world.double() - self.origin[rows]), dt, actual_q, reference_q,
            command_position=command)
