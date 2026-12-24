"""Actual-order numerical inverse continuation for a Cartesian search seed."""
import torch
from gr00t.rl.robot_control.pose_planning import solve_pose_targets


@torch.no_grad()
def reference_continuation(p,q,roots,measured_joints,limits,*,reverse=False):
    # Every environment is solved together. The loop transports the inverse
    # seed across time, not across environments. It creates no Cartesian or
    # joint-space motion; all request poses/endpoints remain untouched.
    positions=p.flip(1)if reverse else p
    orientations=q.flip(1)if reverse else q
    seed=measured_joints
    joints=[];position_error=[];orientation_error=[];achieved_p=[];achieved_q=[]
    for sample in range(p.shape[1]):
        inverse=solve_pose_targets(positions[:,sample],orientations[:,sample],
            base_position_world=roots[:,:3],base_orientation_world_xyzw=roots[:,[4,5,6,3]],
            initial_arm_joint_positions=seed,joint_limits=limits)
        seed=inverse.arm_joint_positions
        joints.append(seed)
        achieved_p.append(inverse.command_position_world)
        achieved_q.append(inverse.command_orientation_world_wxyz)
        position_error.append(inverse.position_error.norm(dim=-1))
        orientation_error.append(inverse.orientation_error.norm(dim=-1))
    result=(torch.stack(joints,1),torch.stack(position_error,1),torch.stack(orientation_error,1),
            torch.stack(achieved_p,1),torch.stack(achieved_q,1))
    return tuple(value.flip(1)for value in result)if reverse else result
