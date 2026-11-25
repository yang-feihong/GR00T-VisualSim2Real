"""GPU-only batched preset planning, ported from visual_wholebody 37f05e7.

The CUDA solver preserves the spline, candidate ordering, bounded L-BFGS-B,
clearance criteria and retiming. Each environment owns a CUDA block; samples
are parallel within blocks. No CPU solver or per-environment Python loop.
Status: -1 invalid request, 0 clear, 1 escape, 2 executable best_effort.
"""

import math

import torch

from gr00t.rl.robot_control.precision import planning_precision, published_tensor
from gr00t.rl.robot_control.preset_cuda.runtime import preset_cuda


@planning_precision
def plan_preset_batch(state, goal, limits, dt, *, aperture, capacity):
    """Plan, assess, optimize and sample all requests on the input CUDA device.

    Immutable geometry is loaded once at initialization. Runtime states,
    objective values and optimizer state never leave the GPU. Oversized paths
    are rejected per owner, never compressed to fit storage.
    """
    if not math.isfinite(dt) or dt <= 0 or capacity < 2:
        raise ValueError("Preset playback requires positive dt and capacity >= 2")
    start = state["arm_joint_positions"]
    count = len(start)
    if start.device.type != 'cuda':
        raise ValueError('Collection preset planning requires CUDA; CPU fallback is disabled')
    if start.shape != (count,6) or goal.shape != start.shape or aperture.shape != (count,):
        raise ValueError('Expected [N,6] start/goal and [N] aperture')
    if goal.device != start.device or aperture.device != start.device:
        raise ValueError('Preset inputs must already reside on the same CUDA device')
    with torch.cuda.device(start.device):
        planner = preset_cuda(start.device)
        commands, lengths, valid, overflow, status, report, _ = planner.plan(
            start.contiguous(), goal.contiguous(), -aperture.contiguous(), dt, capacity)
    commands = published_tensor(commands)
    from gr00t.rl.robot_control.kinematics import b2z1_gripper_pose_and_jacobian
    from legged_gym.utils.ee_steady_inverse_gpu import _matrix_to_quaternion_wxyz

    roots = state['root_states'][:,None].expand(-1,capacity,-1)
    positions, rotations, _ = b2z1_gripper_pose_and_jacobian(
        roots[...,:3].reshape(-1,3), roots[...,[4,5,6,3]].reshape(-1,4), commands.reshape(-1,6))
    path = (positions.reshape(count,capacity,3),
            _matrix_to_quaternion_wxyz(rotations).reshape(count,capacity,4), lengths)
    return commands, path, valid, {
        'preset_status': status,
        'best_effort': status==2,
        'duration_s': report[:,0],
        'planning_ms': report[:,1],
        'start_clearance_m': report[:,2],
        'minimum_body_clearance_m': report[:,3],
        'recovery_fraction': report[:,4],
        'max_speed_rad_s': report[:,5],
        'max_acceleration_rad_s2': report[:,6],
        'contact_release_s': report[:,7],
        'recontact_after_release': report[:,8].bool(),
        'objective_evaluations': report[:,9].long(),
        'trajectory_capacity_exceeded': overflow,
        'candidate_feasible': valid[:,None],
        'initial_joint_margin_rad': torch.minimum(start-limits[:,0],limits[:,1]-start).amin(-1),
        'goal_joint_rad': goal,
    }
