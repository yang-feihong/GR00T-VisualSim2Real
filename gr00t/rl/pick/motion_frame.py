"""Native height-invariant pick/place references, with world views for geometry.

Paths attach to XY/yaw, not trunk height/roll/pitch. World conversion is an
adapter for collision queries, measured states and audit, never the command
round trip. External references retain their original world coordinates.
"""
import torch

from gr00t.rl.robot_control.motion_math import _quat_multiply, _quat_conjugate
from gr00t.rl.robot_control.planning_geometry import _quat_rotate
from gr00t.rl.robot_control.motion_targets import PaddedPathBank


class PickMotionFrame:
    def __init__(self, env, following):
        self.env, self.following = env, following

    def pose(self, rows, *, dtype=None):
        # Explicitly use the existing invariant frame even if the low-level
        # controller is temporarily in its trunk-follow input mode.
        origin = getattr(self.env, 'get_invariant_goal_reference_origin',
                         self.env.get_goal_reference_origin)()[rows]
        q = self.env.get_goal_reference_quat()[rows]
        if dtype is not None:
            # Geometry callers retain double precision through frame rotation;
            # command callers still use the simulator/control dtype.
            origin, q = origin.to(dtype=dtype), q.to(dtype=dtype)
        w, x, y, z = q.unbind(-1)
        yaw = torch.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
        zero = torch.zeros_like(yaw)
        rotation = torch.stack(((yaw/2).cos(), zero, zero, (yaw/2).sin()), -1)
        return origin, rotation

    def command_position(self, rows, position):
        origin, rotation = self.pose(rows)
        goal_origin = self.env.get_goal_reference_origin()[rows]
        goal_rotation = self.env.get_goal_reference_quat()[rows]
        inverse = _quat_conjugate(goal_rotation)
        relative = _quat_multiply(inverse, rotation)
        return (_quat_rotate(inverse, origin - goal_origin)
                + _quat_rotate(relative, position)
                - self.env.get_goal_center_offset_local()[rows])

    def point(self, rows, values, *, to_world=False, following=None):
        origin, rotation = self.pose(rows, dtype=values.dtype)
        mask = self.following(rows) if following is None else following
        for _ in range(values.ndim - 2):
            origin, rotation, mask = origin[:, None], rotation[:, None], mask[:, None]
        result = (origin + _quat_rotate(rotation, values) if to_world
                  else _quat_rotate(_quat_conjugate(rotation), values - origin))
        return torch.where(mask[..., None], result.to(values), values)

    def vector(self, rows, values, *, to_world=False, following=None):
        _, rotation = self.pose(rows, dtype=values.dtype)
        mask = self.following(rows) if following is None else following
        for _ in range(values.ndim - 2):
            rotation, mask = rotation[:, None], mask[:, None]
        result = (_quat_rotate(rotation, values) if to_world
                  else _quat_rotate(_quat_conjugate(rotation), values))
        return torch.where(mask[..., None], result.to(values), values)

    def orientation(self, rows, values, *, to_world=False, following=None):
        _, rotation = self.pose(rows, dtype=values.dtype)
        if not to_world:
            rotation = rotation.clone()
            rotation[:, 1:] *= -1
        mask = self.following(rows) if following is None else following
        for _ in range(values.ndim - 2):
            rotation, mask = rotation[:, None], mask[:, None]
        result = _quat_multiply(rotation, values)
        return torch.where(mask[..., None], result.to(values), values)

    def rigid_state(self, rows, values, *, to_world=False):
        result = values.clone()
        result[..., :3] = self.point(rows, values[..., :3], to_world=to_world)
        result[..., 3:7] = self.orientation(rows, values[..., 3:7], to_world=to_world)
        result[..., 7:10] = self.vector(rows, values[..., 7:10], to_world=to_world)
        result[..., 10:13] = self.vector(rows, values[..., 10:13], to_world=to_world)
        return result

    def control_state(self, state, rows):
        result = dict(state)
        result['ee_pos'] = self.point(rows, state['ee_pos'])
        result['ee_orn'] = self.orientation(rows, state['ee_orn'])
        result['object_state'] = self.rigid_state(rows, state['object_state'])
        return result


class PickPathBank(PaddedPathBank):
    """Store body-task paths natively; retain explicit world query adapters."""
    def __init__(self, num_envs, capacity, device, frame):
        super().__init__(num_envs, capacity, device)
        self.frame = frame
        self.following = torch.zeros(num_envs, device=device, dtype=torch.bool)

    def install_tensor(self, rows, positions, orientations, lengths):
        # Planners query world collision/IK geometry once at publication. The
        # resulting reference is retained locally throughout its execution.
        self.following[rows] = self.frame.following(rows)
        native_position = self.frame.point(rows, positions)
        native_orientation = self.frame.orientation(rows, orientations)
        self.install_native_tensor(rows, native_position, native_orientation, lengths, self.following[rows])

    def install_native_tensor(self, rows, positions, orientations, lengths, following):
        """Publish an already-native reference without a lossy world round trip."""
        self.following[rows] = following
        super().install_tensor(rows, positions, orientations, lengths)
        native_position, native_orientation = positions, orientations
        from gr00t.rl.data_collection.planning import record_trajectory
        record_trajectory(rows=rows, label='native_execution_reference', channels={
            'ee_position_reference_m': native_position,
            'ee_orientation_reference_wxyz': native_orientation,
            'reference_is_height_invariant': self.following[rows, None].expand(-1, positions.shape[1]),
        }, lengths=lengths, accepted=torch.ones_like(lengths, dtype=torch.bool))

    def native_current(self, rows, *, advance=False):
        return super().current(rows, advance=advance)

    def world_at(self, rows, index):
        return (self.frame.point(rows, self.positions[rows, index], to_world=True,
                                 following=self.following[rows]),
                self.frame.orientation(rows, self.orientations[rows, index], to_world=True,
                                       following=self.following[rows]))

    def current(self, rows, *, advance):
        position, orientation = self.native_current(rows, advance=advance)
        return (self.frame.point(rows, position, to_world=True, following=self.following[rows]),
                self.frame.orientation(rows, orientation, to_world=True, following=self.following[rows]))

    def sample_at(self, rows, index):
        position, orientation = super().sample_at(rows, index)
        return (self.frame.point(rows, position, to_world=True, following=self.following[rows]),
                self.frame.orientation(rows, orientation, to_world=True, following=self.following[rows]))
