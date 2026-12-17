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
    failed=(~reachable).nonzero().flatten()
    if len(failed):
        # Additional configurations are inverse seeds only, never commands.
        # Keep the shared solver and prefer a nearby successful branch.
        from gr00t.rl.robot_control.ee_pose_nodes import _halton
        low,high=limits[:,0],limits[:,1]
        middle=(low+high)/2
        neutral=joints[failed].clone()
        neutral[:,3:]=middle[3:]
        bank=torch.stack([_halton(8,b,positions) for b in (2,3,5,7,11,13)],-1)
        bank=low+bank*(high-low)
        candidates=torch.cat((neutral[None],middle.expand(1,len(failed),-1),
                              bank[:,None].expand(-1,len(failed),-1)),0)
        alternative=solve_pose_grid(positions[failed,None],orientations[failed,None],
            roots[failed][None].expand(len(candidates),-1,-1),candidates,limits)
        solutions=alternative.arm_joint_positions[:,:,0]
        good=((solutions>=low)&(solutions<=high)).all(-1)
        good &= alternative.position_error[:,:,0].norm(dim=-1)<=PLANNING_POSITION_TOLERANCE_M
        good &= alternative.orientation_error[:,:,0].norm(dim=-1)<=1e-4
        cost=(solutions-joints[failed]).square().sum(-1).masked_fill(~good,torch.inf)
        selected=cost.argmin(0)
        owner=torch.arange(len(failed),device=joints.device)
        found=good.any(0)
        seed[failed[found]]=solutions[selected[found],owner[found]]
        reachable[failed]=found
    return reachable,seed
