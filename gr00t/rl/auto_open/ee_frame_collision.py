"""Original hand convex / canonical frame checks, plus separate body OBB screening."""
from dataclasses import dataclass
import torch
from gr00t.rl.robot_control.insertion_math import quat_rotate


@dataclass(frozen=True)
class CanonicalFrame:
    # DoorSpawnerCfg's collision frame has x center -.02 and half-depth .05.
    center_x_m: float = -.02
    depth_m: float = .10
    opening_height_m: float = 1.75  # Lower end of the shared catalog domain.
    side_span_m: float = 2.0  # Finite proxy beyond either jamb, outside EE workspace.
    top_span_m: float = 1.0

    def __post_init__(self):
        import math
        if not all(math.isfinite(x) for x in self.__dict__.values()) or min(self.depth_m,self.opening_height_m,self.side_span_m,self.top_span_m)<=0:
            raise ValueError('Frame dimensions must be finite and positive')


def canonical_frame_boxes(widths,tangent_sign,config=CanonicalFrame()):
    """Three static AABBs in the hinge-origin canonical frame, [N,3,3]."""
    if (widths<=0).any() or not torch.isfinite(widths).all() or not ((tangent_sign==1)|(tangent_sign==-1)).all():
        raise ValueError('Positive widths and +/-1 tangent signs required')
    c=widths.new_zeros((len(widths),3,3));h=torch.zeros_like(c)
    c[:,:,0]=config.center_x_m;h[:,:,0]=config.depth_m/2
    c[:,0,1]=-config.side_span_m/2
    c[:,1,1]=widths+config.side_span_m/2
    c[:,:2,2]=config.opening_height_m/2
    h[:,:2,1]=config.side_span_m/2;h[:,:2,2]=config.opening_height_m/2
    c[:,2,1]=widths/2;c[:,2,2]=config.opening_height_m+config.top_span_m/2
    h[:,2,1]=widths/2;h[:,2,2]=config.top_span_m/2
    c[:,:,1]*=tangent_sign[:,None]
    return c,h


def hand_frame_clear(positions,orientations,hand_centers,hand_axes,hand_halves,frame_centers,frame_halves):
    """[N,Q] clear mask. All hand boxes must clear all fixed frame AABBs.

    Separating axis theorem uses all 15 axes, so rotated fingers are not
    rejected merely because their enclosing world AABB overlaps a jamb.
    Axis rows in hand_axes are the three local OBB unit directions.
    Touching is permitted; positive-volume overlap is rejected. No margin.
    """
    n,q,_=positions.shape
    clear=torch.isfinite(positions).all(-1)&torch.isfinite(orientations).all(-1)
    eye=torch.eye(3,device=positions.device,dtype=positions.dtype)
    for part in range(hand_centers.shape[1]):
        center=positions+quat_rotate(orientations,hand_centers[:,part,None])
        basis=quat_rotate(orientations[:,:,None],hand_axes[:,part,None])
        half=hand_halves[:,part,None,:]
        extent=(basis.abs()*half[...,None]).sum(-2)
        for fi in range(frame_centers.shape[1]):
            delta=frame_centers[:,fi,None]-center;frame_half=frame_halves[:,fi,None]
            overlap=(delta.abs()<extent+frame_half-1e-9).all(-1)
            owners,queries=torch.where(overlap&clear)
            if not len(owners):continue
            axes=basis[owners,queries];a_half=hand_halves[owners,part];b_half=frame_halves[owners,fi]
            d=delta[owners,queries]
            axes_b=eye[None].expand(len(owners),-1,-1)
            cross=torch.cross(axes[:,:,None].expand(-1,-1,3,-1),axes_b[:,None].expand(-1,3,-1,-1),dim=-1).flatten(1,2)
            candidates=torch.cat((axes,axes_b,cross),dim=1)
            length=candidates.norm(dim=-1);directions=candidates/length.clamp_min(1e-12)[...,None]
            radius_a=(torch.einsum('nki,nji->nkj',directions,axes).abs()*a_half[:,None]).sum(-1)
            radius_b=(directions.abs()*b_half[:,None]).sum(-1)
            separation=(directions*d[:,None]).sum(-1).abs()>=radius_a+radius_b-1e-9
            separated=(separation&(length>1e-10)).any(-1)
            clear[owners,queries]&=separated
    return clear


def station_body_margin(reference):
    """Exactly the runtime approach/gap effective margin, in world axes."""
    from gr00t.rl.robot_control.pose_collision import approach_pose_collision_margin,ROUTE_SAMPLING_RESOLUTION_M
    return approach_pose_collision_margin(reference)+reference.new_tensor(
        [ROUTE_SAMPLING_RESOLUTION_M/2,ROUTE_SAMPLING_RESOLUTION_M/2,0.])


def body_frame_clear(model,roots,joints,arm_ids,joint_names,frame_centers,frame_halves):
    """Stationary dog, including legs/feet, excluding the runtime arm mask.

    Uses measured root roll/pitch and the same robot collider boxes. FK only;
    no inverse kinematics, gripper search or arm collision is performed here.
    """
    from types import SimpleNamespace
    from gr00t.rl.robot_control.robot_collision_model import arm_mask
    env=SimpleNamespace(dof_names=joint_names,arm_joint_ids=arm_ids,device=roots.device)
    keep=~arm_mask(model,env)
    center,axes=model.local_boxes(joints)
    center,axes=center.to(roots),axes.to(roots)
    # RobotCollisionModel stores axes as columns; SAT helper takes rows.
    half=model.half.to(roots)[None].expand(len(roots),-1,-1)
    margin=station_body_margin(roots)
    return hand_frame_clear(roots[:,None,:3],roots[:,None,3:7],center[:,keep],
        axes[:,keep].transpose(-1,-2),half[:,keep],frame_centers,frame_halves+margin)[...,0]


def footprint_sector_clear(centers,axes,halves,widths,sign_x,sign_y,margin_xy):
    """XY box projections versus the complete closed-to-90deg leaf sector.

    Projected OBB + world-axis clearance is a zonotope. Clip each boundary
    edge to the opening quadrant, then minimize its hinge distance analytically.
    No angular sampling holes and no IK. Panel half-thickness is in margin_xy.
    """
    signs=torch.stack((sign_x,sign_y),-1)[:,None]
    c=centers[...,:2]*signs
    g=axes[...,:2]*halves[...,None]
    extra=torch.diag(margin_xy).expand(*g.shape[:2],2,2)
    g=torch.cat((g,extra),-2)*signs[:,:,None]
    flip=(g[...,1]<0)|((g[...,1]==0)&(g[...,0]<0))
    g=torch.where(flip[...,None],-g,g)
    order=torch.atan2(g[...,1],g[...,0]).argsort(-1)
    g=g.gather(-2,order[...,None].expand_as(g))
    total=g.sum(-2);prefix=torch.cat((torch.zeros_like(g[...,:1,:]),2*g.cumsum(-2)),-2)[...,:-1,:]
    vertices=torch.cat((c[...,None,:]-total[...,None,:]+prefix,c[...,None,:]+total[...,None,:]-prefix),-2)
    edge=vertices.roll(-1,-2)-vertices
    cross=edge[...,0]*(-vertices[...,1])-edge[...,1]*(-vertices[...,0])
    contains_hinge=(cross>=-1e-10).all(-1)
    lower=torch.zeros_like(cross);upper=torch.ones_like(cross);valid=torch.ones_like(cross,dtype=torch.bool)
    for dim in (0,1):
        a,d=vertices[...,dim],edge[...,dim]
        parallel=d.abs()<1e-12
        valid &= ~parallel | (a>=-1e-10)
        boundary=-a/torch.where(parallel,torch.ones_like(d),d)
        lower=torch.where(d>1e-12,torch.maximum(lower,boundary),lower)
        upper=torch.where(d< -1e-12,torch.minimum(upper,boundary),upper)
    valid &= lower<=upper+1e-10
    t=(-(vertices*edge).sum(-1)/edge.square().sum(-1).clamp_min(1e-20))
    t=torch.maximum(lower,torch.minimum(upper,t))
    closest=vertices+t[...,None]*edge
    intersects=(valid & (closest.square().sum(-1)<=widths[:,None,None].square()+1e-10)).any(-1)|contains_hinge
    return ~intersects


def body_sweep_clear(model,roots,joints,arm_ids,joint_names,widths,tangent_sign,hinge_sign,config=CanonicalFrame()):
    """Whole non-arm dog outside the full 0..90deg swept region plus 5cm."""
    from types import SimpleNamespace
    from gr00t.rl.robot_control.robot_collision_model import arm_mask
    keep=~arm_mask(model,SimpleNamespace(dof_names=joint_names,arm_joint_ids=arm_ids,device=roots.device))
    center,axes=model.local_boxes(joints);center,axes=center.to(roots),axes.to(roots)
    center=roots[:,None,:3]+quat_rotate(roots[:,None,3:7],center[:,keep])
    axes=quat_rotate(roots[:,None,None,3:7],axes[:,keep].transpose(-1,-2))
    half=model.half.to(roots)[None,keep].expand(len(roots),-1,-1)
    margin=station_body_margin(roots)
    # A 4cm-thick panel is enclosed by the ideal swept sector expanded 2cm
    # in each world XY axis, before the shared 5cm dog clearance is applied.
    clear=footprint_sector_clear(center,axes,half,widths,-hinge_sign*tangent_sign,tangent_sign,margin[:2]+.02)
    zextent=(axes[...,2].abs()*half).sum(-1)
    vertical=(center[...,2]+zextent+margin[2]>=0)&(center[...,2]-zextent-margin[2]<=config.opening_height_m)
    return (clear|~vertical).all(-1)


def hand_mesh_frame_clear(positions,orientations,geometry,frame_centers,frame_halves):
    """Direct original hand convex parts against the actual analytic frame solids."""
    n,q,_=positions.shape
    result=torch.empty((n,q),device=positions.device,dtype=torch.bool)
    spec=geometry.mesh_spec
    signs=positions.new_tensor([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])
    local=geometry.centers[:,:,None]+torch.einsum('npai,npva->npvi',geometry.axes,
        signs[None,None]*geometry.halves[:,:,None])
    vertices=spec.from_carriers(local,geometry.mesh_coefficients)
    eye=torch.eye(3,device=positions.device,dtype=positions.dtype)
    for start in range(0,n*q,128):
        flat=torch.arange(start,min(start+128,n*q),device=positions.device);owners=flat//q;queries=flat%q
        world=positions[owners,queries,None,None]+quat_rotate(orientations[owners,queries,None,None],vertices[owners])
        pairs=spec.box_pairs(world,frame_centers[owners],eye[None,None].expand(len(flat),frame_centers.shape[1],3,3),frame_halves[owners],affine_topology=True)
        result[owners,queries]=pairs.all((-1,-2))
    return result
