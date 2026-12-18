"""Doorway goal semantics over the shared joint base/arm optimizer."""
import math
import torch
from gr00t.rl.robot_control.pose_collision import RobotPoseCollision,rotate_z
from gr00t.rl.robot_control.precision import planning_precision

EXIT_GOAL_CLEARANCE_M=.10
COMMAND_GOAL_RESERVE_M=.001

def crossing_clearance(corners_world, plane_origin, forward, *, active=None):
    """Signed clearance of the last point of the entire collision envelope."""
    depth=((corners_world[..., :2] - plane_origin[:, None, None, :2])
           * forward[:, None, None, :2]).sum(-1)
    if active is not None:depth=depth.masked_fill(~active[...,None],float('inf'))
    return depth.amin((-1,-2))


@planning_precision
def traversal_candidates(local_corners, plane_origin, forward, away_sign,
                         *, lateral_offset=None, collider_mask=None):
    """Straight goals first; paired left/right turns have identical search budgets.

    Every goal clears the doorway plane by 10cm with the precise middle preset,
    including the arm, gripper and feet. Turning never assumes a fixed rear X.
    """
    specs = [(extra, 0., 0.) for extra in (0., .15, .30, .50, .80, 1.2, 1.8)]
    sides = [0] * len(specs)
    for side in (1, -1):
        for lateral, angle in ((.25, 15), (.5, 30), (.75, 45), (1., 60), (1.5, 75)):
            for extra in (0., .2, .5, .8):
                specs.append((extra, side*lateral, side*math.radians(angle)))
                sides.append(side)
    parameters = local_corners.new_tensor(specs)
    yaw = torch.atan2(forward[:, 1], forward[:, 0])[:, None] + parameters[None, :, 2]
    rotated = rotate_z(local_corners[:, None].expand(-1, yaw.shape[1], -1, -1, -1), yaw[:, :, None, None])
    depth = (rotated[..., :2] * forward[:, None, None, None, :2]).sum(-1)
    if collider_mask is not None:depth=depth.masked_fill(~collider_mask[:,None,:,None],float('inf'))
    rear = depth.amin((-1,-2))
    # Reserve 1mm for publication to command precision at translated env origins.
    depth = EXIT_GOAL_CLEARANCE_M + COMMAND_GOAL_RESERVE_M - rear + parameters[None, :, 0]
    tangent = torch.stack((-forward[:, 1], forward[:, 0]), -1)
    offset = torch.zeros_like(away_sign) if lateral_offset is None else lateral_offset
    lateral = parameters[None, :, 1] + offset[:, None]
    xy = (plane_origin[:, None, :2] + depth[..., None]*forward[:, None, :2]
          + lateral[..., None]*tangent[:, None])
    return torch.cat((xy, yaw[..., None]), -1), torch.tensor(sides, device=yaw.device)



def passage_side_allowed(poses,owners,task):
    """Allow an initially forbidden prefix until the route first recovers.

    This is a task-side constraint, not a collision exemption. Recovery ends
    the allowance permanently, and the destination must satisfy the original
    rule. Dense routes pad with their terminal pose.
    """
    relative=poses[...,:2]-task['plane'][owners,None,:2]
    forward=task['forward'][owners,:2];tangent=torch.stack((-forward[:,1],forward[:,0]),-1)
    depth=(relative*forward[:,None]).sum(-1)
    side=(relative*tangent[:,None]).sum(-1)*task['away'][owners,None]
    baseline=torch.minimum(task['offset'][owners]*task['away'][owners],torch.zeros_like(task['offset'][owners]))
    strict=task['pull'][owners,None]|(depth<=0.)|(side>=baseline[:,None]-1e-6)
    recovered=strict.cummax(-1).values
    inherited=~strict[:,:1]&~recovered
    finite=torch.isfinite(poses).all(-1)
    return (strict|inherited)&finite&strict[:,-1:]


def plan_traversal(env,state,rows,scene,plane,forward,away,pull,*,target,lateral_offset,ground_z,capacity=4096):
    from gr00t.rl.auto_open.joint_trajectory import make_request,plan_joint_routes
    from gr00t.rl.robot_control.scene_collision import SelectedScene
    from gr00t.rl.robot_control.locomotion_geometry import GroundClipScene,locomotion_state,clip_boxes
    local=locomotion_state(env,state,rows)
    local['dof_pos']=local['dof_pos'].clone();local['dof_pos'][:,env.arm_joint_ids]=target.to(local['dof_pos'])
    middle=RobotPoseCollision.from_env(env,local,GroundClipScene(SelectedScene(scene,rows),ground_z))
    corners=middle.corners.clone();corners[...,2]+=local['root_states'][:,None,None,2]
    corners,empty,_=clip_boxes(corners,ground_z)
    corners[...,2]-=local['root_states'][:,None,None,2]
    # Keep the sampled goal inside the permitted side after FP32 publication.
    # The task boundary used by full acceptance remains the original offset.
    candidate_offset=lateral_offset+away*COMMAND_GOAL_RESERVE_M
    goals,sides=traversal_candidates(corners,plane,forward,away,lateral_offset=candidate_offset,collider_mask=~empty)
    allowed=pull[:,None]|(sides==0)[None]|(sides[None]==away[:,None])
    if forward.shape[-1]==2:forward=torch.cat((forward,forward.new_zeros(len(rows),1)),-1)
    task=dict(plane=plane,forward=forward,away=away,pull=pull,offset=lateral_offset)
    request=make_request(env,state,rows,scene,goals,allowed,phase='traversal',ground_z=ground_z,
                         target=target,task=task,capacity=capacity)
    result=plan_joint_routes(request)
    result.report['candidate_permitted']=allowed
    result.report['exit_goal_candidates_world_xy_yaw_rad']=goals
    return result
