"""Whole-robot geometry gates for a folded native-door approach."""
import torch
from gr00t.rl.robot_control.kinematics import quaternion_xyzw_to_matrix, oriented_boxes_overlap
from gr00t.rl.robot_control.precision import planning_precision, planning_tensor


@planning_precision
def robot_corners(geometry,joints,root_position,root_quaternion_xyzw):
    center,axes=planning_tensor(geometry.local_boxes(joints))
    signs=torch.tensor([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)],device=joints.device,dtype=joints.dtype)
    corners=center[:,:,None]+torch.einsum('rbij,bkj->rbki',axes,signs[None]*geometry.half.to(center)[:,None])
    rotation=quaternion_xyzw_to_matrix(root_quaternion_xyzw)
    return torch.einsum('rij,rbkj->rbki',rotation,corners)+root_position[:,None,None]


def arm_body_clear(geometry,joints,return_contacts=False):
    """Reject arm self-overlap, exempting fixed assemblies and joint neighbours."""
    center,axes=geometry.local_boxes(joints)
    if not hasattr(geometry,'_native_self_pairs'):
        parent=list(range(len(geometry.names)))
        def find(i):
            while parent[i]!=i:i=parent[i]
            return i
        for child,(owner,joint_index,axis,first,second) in enumerate(geometry.joints,1):
            if joint_index<0:parent[find(child)]=find(owner)
        neighbours=set()
        for child,(owner,joint_index,axis,first,second) in enumerate(geometry.joints,1):
            if find(child)!=find(owner):neighbours.add(tuple(sorted((find(child),find(owner)))))
        bodies=geometry.body_indices.tolist();pairs=[]
        for a,body_a in enumerate(bodies):
            for b in range(a+1,len(bodies)):
                body_b=bodies[b]
                if not any(geometry.names[i].startswith(('link','gripper')) for i in (body_a,body_b)):continue
                first,last=find(body_a),find(body_b)
                if first==last or tuple(sorted((first,last))) in neighbours:continue
                pairs.append((a,b))
        if not pairs:raise ValueError('native_approach_self_collision_pairs_missing')
        geometry._native_self_pairs=torch.tensor(pairs,device=joints.device,dtype=torch.long).T
    a,b=geometry._native_self_pairs
    hit=oriented_boxes_overlap(center[:,a],axes[:,a],geometry.half[a],center[:,b],axes[:,b],geometry.half[b])
    clear=~hit.any(-1)
    if return_contacts:
        return clear,hit,geometry._native_self_pairs
    return clear


def route_clear(geometry,scene,joints,roots,quaternions):
    corners=robot_corners(geometry,joints,roots,quaternions)
    names=[geometry.names[i] for i in geometry.body_indices.tolist()]
    legs=torch.tensor([name.startswith(('FL_','FR_','RL_','RR_')) for name in names],device=joints.device)
    margins=torch.tensor([[.10,.10,.025] if leg else [.025,.025,.025] for leg in legs.tolist()],device=joints.device,dtype=joints.dtype)
    clear=scene.clear(corners,margin=margins[None].expand(len(joints),-1,-1)).all(-1)
    clear&=(corners[:,geometry.nonfoot,:,2].amin((-1,-2))>=.005)
    return clear&arm_body_clear(geometry,joints)
