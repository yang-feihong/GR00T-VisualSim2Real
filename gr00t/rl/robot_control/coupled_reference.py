"""Compile coordinated plans to native HI commands before execution.

World poses are planning geometry. A published coordinated trajectory contains
HI positions (including the actuator center convention) and HI orientations;
execution never reprojects a stored world target against the measured base.
"""
import torch

from gr00t.rl.robot_control.motion_math import _quat_conjugate, _quat_multiply, _yaw_quat
from gr00t.rl.robot_control.planning_geometry import _quat_rotate
from gr00t.rl.robot_control.motion_targets import PaddedPathBank


def compile_hi_reference(base_poses, ground_z, center, positions_world, orientations_world):
    """Use planned XY/yaw, never measured execution-time XY/yaw.

    base_poses is [B,T,3], ground_z [B] or [B,T], and center [B,3].
    All subtraction and rotation precedes the float32 command boundary.
    """
    base = base_poses.double()
    if base.shape != positions_world.shape or orientations_world.shape != (*base.shape[:2], 4):
        raise ValueError('Base and EE plan samples must have the same timeline')
    ground = ground_z.double()
    if ground.ndim == 1:
        ground = ground[:, None].expand(base.shape[:2])
    origin = torch.cat((base[..., :2], ground[..., None]), -1)
    inverse = _quat_conjugate(_yaw_quat(base[..., 2]))
    position = _quat_rotate(inverse, positions_world.double()-origin)-center.double()[:, None]
    orientation = _quat_multiply(inverse, orientations_world.double())
    return position.float(), orientation.float()


class CoupledPosePathBank(PaddedPathBank):
    """Only HI execution references; the base timeline owns the sample clock."""
    reference_frame = 'height_invariant'

    def install_plan(self, rows, base_poses, ground_z, center, positions_world,
                     orientations_world, lengths):
        position, orientation = compile_hi_reference(
            base_poses, ground_z, center, positions_world, orientations_world)
        self.install_tensor(rows, position, orientation, lengths)

    def install_tensor(self, rows, positions, orientations, lengths):
        """Install already-compiled HI references, never world geometry."""
        super().install_tensor(rows, positions, orientations, lengths)
        from gr00t.rl.data_collection.planning import record_trajectory
        record_trajectory(rows=rows, label='coupled_hi_execution_reference', channels={
            'ee_position_hi_command_m': positions,
            'ee_orientation_hi_wxyz': orientations,
        }, lengths=lengths, accepted=torch.ones_like(lengths, dtype=torch.bool))

    def at(self, rows, index):
        index = torch.minimum(index.long(), (self.length[rows]-1).long())
        torch._assert_async((self.length[rows] > 0).all(), 'Coupled path has not been planned')
        return self.positions[rows, index], self.orientations[rows, index]
