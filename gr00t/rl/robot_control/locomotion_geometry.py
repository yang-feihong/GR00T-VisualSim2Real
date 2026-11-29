"""Default standing-leg prediction and ground-clipped locomotion geometry.

Partially intersecting OBBs use a conservative upright enclosing box whose
bottom is exactly ground. Untouched boxes preserve their exact original OBB.
All-below-ground parts are empty for collision queries, not moved upward.
Measured actuator state and arm/gripper joints are never normalized.
"""
import torch


def locomotion_state(env, state, rows):
    """Use effective runtime leg defaults only in the passive planning snapshot."""
    local = {key: state[key][rows] for key in ('root_states', 'dof_pos')}
    if len(env.arm_joint_ids) == local['dof_pos'].shape[-1]:
        return local  # Arm-only models have no locomotion joints.
    model = getattr(env, '_shared_robot_collision_model', None)
    if model is None:
        from gr00t.rl.robot_control.robot_collision_model import RobotCollisionModel
        model = RobotCollisionModel(list(env.dof_names), env.device)
        env._shared_robot_collision_model = model
    leg_ids = getattr(model, '_locomotion_leg_joint_ids', None)
    if leg_ids is None:
        from gr00t.rl.robot_control.robot_collision_model import arm_mask
        joint_count = local['dof_pos'].shape[-1]
        changed = torch.eye(joint_count, device=rows.device, dtype=torch.bool)
        affected = model.affected_colliders(changed)
        nonarm = torch.ones(joint_count, device=rows.device, dtype=torch.bool)
        nonarm[env.arm_joint_ids] = False
        legs = affected[nonarm].any(0) & ~arm_mask(model, env)
        leg_ids = torch.where((affected & legs[None]).any(-1))[0]
        model._locomotion_leg_joint_ids = leg_ids
    if not len(leg_ids):
        return local
    # This tensor already includes checkpoint/CLI overrides. Never read the
    # unoverridden configuration template or hard-code B2 joint angles here.
    defaults = env.default_dof_pos
    if defaults.ndim == 1:
        defaults = defaults[None]
    defaults = defaults.expand(len(rows), -1) if len(defaults) == 1 else defaults[rows]
    local['dof_pos'] = local['dof_pos'].clone()
    local['dof_pos'][:, leg_ids] = defaults[:, leg_ids].to(local['dof_pos'])
    return local

def clip_boxes(corners,ground):
    ground=ground.to(corners)[:,None]
    low=corners[...,2].amin(-1);high=corners[...,2].amax(-1)
    empty=high<=ground
    cut=(low<ground)&~empty
    edge=corners[:,:,4,:2]-corners[:,:,0,:2]
    other=corners[:,:,2,:2]-corners[:,:,0,:2]
    edge=torch.where((edge.norm(dim=-1)<1e-8)[...,None],other,edge)
    u=edge/edge.norm(dim=-1,keepdim=True).clamp_min(1e-30)
    v=torch.stack((-u[...,1],u[...,0]),-1)
    a=(corners[...,:2]*u[:,:,None]).sum(-1);b=(corners[...,:2]*v[:,:,None]).sum(-1)
    signs=corners.new_tensor([[x,y,z] for x in(-1,1)for y in(-1,1)for z in(-1,1)])
    aa=(a.amin(-1)[...,None]+a.amax(-1)[...,None])/2+signs[:,0]*(a.amax(-1)-a.amin(-1))[...,None]/2
    bb=(b.amin(-1)[...,None]+b.amax(-1)[...,None])/2+signs[:,1]*(b.amax(-1)-b.amin(-1))[...,None]/2
    zlow=torch.maximum(low,ground);zhigh=torch.maximum(high,ground+1e-9)
    zz=(zlow+zhigh)[...,None]/2+signs[:,2]*(zhigh-zlow)[...,None]/2
    xy=aa[...,None]*u[:,:,None]+bb[...,None]*v[:,:,None]
    box=torch.cat((xy,zz[...,None]),-1)
    return torch.where((cut|empty)[...,None,None],box,corners),empty,cut

class GroundClipScene:
    def __init__(self,source,ground):self.source=source;self.geometry_source=source;self.ground=ground
    def clear(self,rows,corners,margin):
        box,empty,_=clip_boxes(corners,self.ground[rows]);return self.source.clear(rows,box,margin)|empty
    def clear_pairs(self,rows,corners,margin,**kw):
        box,empty,_=clip_boxes(corners,self.ground[rows]);result=self.source.clear_pairs(rows,box,margin,**kw)
        if isinstance(result,tuple):
            pairs,strict=result;return pairs|empty[...,None],strict|empty
        return result|empty[...,None]
    def clear_distance_margin(self,rows,corners,margin,*,return_pairs=False):
        box,empty,_=clip_boxes(corners,self.ground[rows]);result=self.source.clear_distance_margin(rows,box,margin,return_pairs=return_pairs)
        if not return_pairs:return result|empty
        if isinstance(result,tuple):
            pairs,strict=result;return pairs|empty[...,None],strict|empty
        return result|empty[...,None]
