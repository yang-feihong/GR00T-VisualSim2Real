"""Shared robot initialization gate, independent of manipulation task."""
import torch

from gr00t.rl.robot_control.acceptance import TensorStabilityWindow


class InitialRobotStability:
    """Require quiet base and a quiet world-frame EE for ten consecutive ticks."""

    required_frames = 10

    def __init__(self, num_envs, device):
        self.rows = torch.arange(num_envs, device=device)
        self.streak = torch.zeros(num_envs, device=device, dtype=torch.long)
        self.pose_window = TensorStabilityWindow(
            num_envs, device, window_size=15,
            max_position_span_m=0.005, max_orientation_span_rad=0.003,
        )

    def clear(self, rows):
        """Forget the robot's history only when that robot is reset."""
        if not len(rows):
            return
        self.streak[rows] = 0
        self.pose_window.clear(rows)

    def update(self, state):
        root = state['root_states']
        linear = root[:, 7:10].norm(dim=-1)
        angular = root[:, 10:13].norm(dim=-1)
        arm_stable, position_span, orientation_span = self.pose_window.update(state, self.rows)
        stable = (torch.isfinite(root).all(-1) & (linear < 0.05)
                  & (angular < 0.05) & arm_stable)
        self.streak = torch.where(stable, self.streak + 1, torch.zeros_like(self.streak))
        return self.streak >= self.required_frames, self.streak, dict(
            linear_speed_m_s=linear, angular_speed_rad_s=angular,
            position_span_m=position_span, orientation_span_rad=orientation_span,
            instantaneous_stable=stable,
        )
