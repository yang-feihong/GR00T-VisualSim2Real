"""EE avoidance, then one middle reset once the front space is clear.

The reset is an existing preset action, not a planned joint trajectory. Its
internal motion is deliberately outside this planner. The gate checks a simple
front-space envelope; after the reset, the arm holds middle for the base route.
"""
import torch


def front_space_clear(f,poses,owners):
    """One coarse robot-relative front volume; no preset-motion sampling."""
    from gr00t.rl.robot_control.robot_collision_model import arm_mask
    from gr00t.rl.robot_control.motion_math import _yaw_from_wxyz
    from gr00t.rl.robot_control.planning_geometry import _quat_rotate
    from gr00t.rl.robot_control.pose_collision import rotate_z
    from gr00t.rl.robot_control.scene_collision import DistanceScene
    model=f.model;roots=f.state['root_states'][owners]
    joints=f.state['dof_pos'][owners].double().clone()
    joints[:,f.env.arm_joint_ids]=f.target[owners].double()
    center,axes=model.local_boxes(joints)
    signs=center.new_tensor([[x,y,z]for x in(-1,1)for y in(-1,1)for z in(-1,1)])
    corners=center[:,:,None]+torch.einsum('nbij,bkj->nbki',axes,signs[None]*model.half[:,None])
    arm=corners[:,arm_mask(model,f.env)]
    low=arm.amin((1,2));high=arm.amax((1,2))
    # Cover the middle arm's front space and a small forward reserve. This is
    # a spatial availability gate, not an approximation of its joint sequence.
    low[:,0]=torch.minimum(low[:,0],low.new_zeros(len(low)))
    high[:,0]=high[:,0].clamp_min(.45)+.10
    half=(high-low)/2;local=(high+low)[:,None]/2+signs[None]*half[:,None]
    local=_quat_rotate(roots[:,None,3:7].double(),local)
    local=rotate_z(local,-_yaw_from_wxyz(roots[:,3:7]).double()[:,None])
    cloud=rotate_z(local[:,None].expand(-1,poses.shape[1],-1,-1),poses[...,2,None].double())
    shift=torch.cat((poses[...,:2].double(),roots[:,None,2:3].expand(-1,poses.shape[1],-1).double()),-1)
    cloud=cloud+shift[:,:,None]
    rows=owners[:,None].expand(-1,poses.shape[1]).reshape(-1)
    clear=DistanceScene(f.fullscene).clear(rows,cloud.reshape(-1,1,8,3),cloud.new_tensor([.05,.05,.025])).all(-1)
    return clear.reshape(len(owners),poses.shape[1])


def reference(f, poses, guide, length, owners):
    from types import SimpleNamespace
    from .joint_trajectory import ee_paths,trajectory_roots
    from .ee_avoidance import realize
    from gr00t.rl.robot_control.ee_commands import inherit_ee_path_start
    roots=f.state['root_states'][owners]
    p,q=ee_paths(roots,SimpleNamespace(poses=poses,length=length,capacity=poses.shape[1]),guide)
    start,start_q=(value[owners] for value in f.traversal_ee_start)
    p,q=inherit_ee_path_start(p,q,start,start_q,torch.ones_like(owners,dtype=torch.bool))
    rr=trajectory_roots(roots,poses)
    p,q,joints,valid,detail=realize(p,q,rr,guide,length,f.q0[owners],
        f.env.dof_pos_limits[f.env.arm_joint_ids],float(f.env.dt))
    return p,q,joints,valid,detail


def earliest_reset(clear,lengths):
    """First front-clear tick strictly before base arrival; otherwise no reset."""
    tick=torch.arange(clear.shape[1],device=clear.device)[None]
    allowed=clear&(tick<lengths[:,None]-1)
    first=tick.expand_as(clear).masked_fill(~allowed,clear.shape[1]).amin(-1)
    return torch.where(first<clear.shape[1],first,-1)


def base_arrival_tick(poses,lengths):
    """First tick of the final stationary base suffix, excluding arm settling."""
    from gr00t.rl.robot_control.pose_collision import wrapped_angle
    delta=poses[:,1:]-poses[:,:-1]
    moving=(delta[...,:2].norm(dim=-1)>1e-6)|(wrapped_angle(delta[...,2]).abs()>1e-6)
    tick=torch.arange(delta.shape[1],device=poses.device)[None]+1
    moving &= tick<lengths[:,None]
    return tick.expand_as(moving).masked_fill(~moving,0).amax(-1)


def certify(f,poses,guide,length,owners,geometry):
    clear=front_space_clear(f,poses,owners)
    arrival=base_arrival_tick(poses,length)
    switch=earliest_reset(clear,arrival+1)
    # The EE inverse is needed only before reset; unused later guide samples
    # cannot reject an otherwise valid preset-and-hold traversal.
    prefix_length=torch.where(switch>0,switch,torch.ones_like(switch))
    p,q,guide,ee_valid,detail=reference(f,poses,guide,prefix_length,owners)
    ee_valid |= switch==0
    tick=torch.arange(guide.shape[1],device=guide.device)[None]
    commands=torch.where((tick>=switch[:,None])[...,None],f.target[owners,None].to(guide),guide)
    tail=64
    poses=torch.cat((poses,poses[:,-1:].expand(-1,tail,-1)),1)
    commands=torch.cat((commands,commands[:,-1:].expand(-1,tail,-1)),1)
    p=torch.cat((p,p[:,-1:].expand(-1,tail,-1)),1);q=torch.cat((q,q[:,-1:].expand(-1,tail,-1)),1)
    valid,certificate,out=geometry(f,poses,commands,length+tail,owners,
        realized_commands=True,preset_start=switch)
    valid &= ee_valid&(switch>=0)
    for stage in certificate['stages']:stage['valid'] &= valid
    certificate.update(front_space_clear=clear,preset_start_tick=switch,
        base_arrival_tick=arrival,ee_reference_valid=ee_valid,ee_validation=detail,
        preset_process='existing reset action; internal joint sequence not planned or certified')
    out.update(ee_positions=p,ee_orientations=q,preset_start_tick=switch)
    return valid,certificate,out
