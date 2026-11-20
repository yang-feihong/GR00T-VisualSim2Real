"""One endpoint IK gate for abstract stance candidates and fitted grasps."""
import torch
from gr00t.rl.robot_control.pose_planning import PLANNING_POSITION_TOLERANCE_M


def endpoint_inverse(positions,orientations,roots,joints,limits):
    from gr00t.rl.robot_control.pose_planning import solve_pose_grid
    result=solve_pose_grid(positions[:,None],orientations[:,None],roots,joints,limits)
    seed=result.arm_joint_positions[:,0]
    within=(seed>=limits[:,0]).all(-1)&(seed<=limits[:,1]).all(-1)
    reachable=within&(result.position_error[:,0].norm(dim=-1)<=PLANNING_POSITION_TOLERANCE_M)
    reachable &= result.orientation_error[:,0].norm(dim=-1)<=1e-4
    return reachable,seed
