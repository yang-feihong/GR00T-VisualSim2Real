"""Shared robot initialization gate, independent of manipulation task."""
import torch
from dataclasses import dataclass


@dataclass(frozen=True)
class RobotInitializationPolicy:
    warmup_steps: int = 300
    attempts: int = 4
    max_checks: int = 8


INITIALIZATION_POLICY = RobotInitializationPolicy()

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


def settle_robot_initialization(runner, *, collision_check, reset_rows=None,
                               max_steps=INITIALIZATION_POLICY.warmup_steps,
                               max_reinitializations=INITIALIZATION_POLICY.attempts-1):
    """Shared stability/collision admission; retry both timeout and collision failures.

    Task adapters supply geometry and reset mechanics only. Accepted partners
    retain their history when failed rows are reset. Exhaustion is never success.
    """
    import time
    start=time.perf_counter()
    runner.env._set_teleop_arm_control_mode('joint')
    initial=runner.get_control_state()
    state=runner.get_control_state()
    rows=torch.arange(len(state['root_states']),device=state['root_states'].device)
    stability=InitialRobotStability(len(rows),state['root_states'].device)
    attempts=[];total_steps=0
    for attempt in range(max_reinitializations+1):
        for step in range(max_steps+1):
            ready,_,metrics=stability.update(state)
            if bool(ready.all()) or step==max_steps:
                break
            runner.step_once(sleep=False)
            state=runner.get_control_state()
        total_steps+=step
        clear=collision_check(runner.env,state)
        if clear is None:
            raise ValueError('Initialization collision adapter returned no certificate')
        unstable=~ready
        ready &= clear
        rejected=rows[~ready]
        attempts.append(dict(policy_steps=step,collision_rejected_env_ids=rows[~clear].cpu().tolist(),
            unstable_env_ids=rows[unstable].cpu().tolist(),supported_pose_checked=True))
        if not len(rejected) or attempt==max_reinitializations or reset_rows is None:
            break
        reset_rows(runner,rejected,attempt,max_reinitializations)
        stability.clear(rejected)
        state=runner.get_control_state()
    root=state['root_states']
    return state,dict(scope='Shared robot stability and measured-pose collision admission',
        ready=bool(ready.all()),extra_policy_steps=total_steps,initialization_attempts=attempts,
        max_policy_steps_per_attempt=max_steps,max_reinitializations=max_reinitializations,
        host_wall_s=time.perf_counter()-start,unresolved_env_ids=rows[~ready].cpu().tolist(),
        initial_root_states=initial['root_states'].cpu().tolist(),settled_root_states=root.cpu().tolist(),
        linear_speed_max_m_s=float(metrics['linear_speed_m_s'].max()),
        angular_speed_max_rad_s=float(metrics['angular_speed_rad_s'].max()),
        EE_position_span_max_m=float(metrics['position_span_m'].max()),
        EE_position_span_limit_m=float(stability.pose_window.max_position_span_m),
        EE_orientation_span_max_rad=float(metrics['orientation_span_rad'].max()))
