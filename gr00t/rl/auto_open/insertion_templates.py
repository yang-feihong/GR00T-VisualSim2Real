"""Batched Cartesian and joint-FK insertion proposals before roadmap search."""
import math
import torch
from gr00t.rl.robot_control.insertion_math import _matrix_quat, _nlerp
from gr00t.rl.robot_control.pose_planning import solve_pose_targets
from gr00t.rl.robot_control.kinematics import b2z1_gripper_pose_and_jacobian
from gr00t.rl.robot_control.path_acceptance import contact_departure

def insertion_templates(local,end,eq,limits,g,*,dt=.02):
    device=end.device;start=local['ee_pos'].double();sq=local['ee_orn'].double();end,eq=end.double(),eq.double();j=local['arm_joint_positions'].double();root=local['root_states'].double();n=len(start)
    inv=solve_pose_targets(end,eq,base_position_world=root[:,:3],base_orientation_world_xyzw=root[:,[4,5,6,3]],initial_arm_joint_positions=j,joint_limits=limits)
    target=inv.arm_joint_positions;u=torch.linspace(0,1,33,device=device,dtype=start.dtype);v=u[None,:,None]
    paths=[];qs=[]
    paths.append(start[:,None]*(1-v)+end[:,None]*v);qs.append(_nlerp(sq[:,None],eq[:,None],u[None]))
    normal=local['panel_normal'].double();tangent=local['panel_tangent'].double()
    for dist in (.04,.08,.14):
        for side in (0.,-.08,.08):
            mid=end+dist*normal+side*tangent
            a=(u*2).clamp_max(1)[None,:,None];b=(u*2-1).clamp_min(0)[None,:,None]
            pp=start[:,None]*(1-a)+mid[:,None]*a+(end-mid)[:,None]*b
            qq=_nlerp(sq[:,None],eq[:,None],(u*2).clamp_max(1)[None]);paths.append(pp);qs.append(qq)
    for elbow in (0.,-.3,.3):
        for wrist_delay in (False,True):
            f=v.expand(n,33,6).clone()
            if wrist_delay:f[:,:,3:]=(u*1.6-.6).clamp(0,1)[None,:,None]
            jj=j[:,None]*(1-f)+target[:,None]*f
            jj[:,:,1]+=elbow*torch.sin(math.pi*u)[None]
            jj[:,:,2]-=elbow*torch.sin(math.pi*u)[None]
            joints=jj.flatten(0,1);rr=root[:,None].expand(-1,33,-1).reshape(-1,root.shape[-1])
            pp,rot,_=b2z1_gripper_pose_and_jacobian(rr[:,:3],rr[:,[4,5,6,3]],joints);pp=pp.reshape(n,33,3);qq=_matrix_quat(rot).reshape(n,33,4)
            # Preserve commanded start and exact goal; fade FK residuals smoothly.
            pp+=(start-pp[:,0])[:,None]*(1-v)+(end-pp[:,-1])[:,None]*v
            pp[:,0]=start;pp[:,-1]=end;qq[:,0]=sq;qq[:,-1]=eq
            paths.append(pp);qs.append(qq)
    p=torch.cat(paths);q=torch.cat(qs);owner=torch.arange(n,device=device).repeat(len(paths))
    gap=g.select(owner).clearance(p,q,.0031)
    feasible=contact_departure(gap,torch.ones_like(gap,dtype=torch.bool),dt,endpoint_clearance_m=.003)
    lengths=(p[:,1:]-p[:,:-1]).norm(dim=-1).sum(-1);lengths=lengths.masked_fill(~feasible,torch.inf)
    score=lengths.reshape(len(paths),n).T
    order=score.argsort(dim=-1,stable=True)
    return p.reshape(len(paths),n,33,3).transpose(0,1),q.reshape(len(paths),n,33,4).transpose(0,1),order,feasible.reshape(len(paths),n).T


def certified_insertion_path(cache,state,rows,local,end,endq,limits,joint_ids,geometry,
                             scene,cad_scene,wall,config,dt,frame_edge,wall_front,panel_index):
    """Two ranked templates then roadmap, all through the same dense certificate."""
    from gr00t.rl.auto_open.task_route_geometry import insertion_search_geometry
    from gr00t.rl.auto_open.pull_insert_planning import certify_insertion_route,plan_insertion_route
    proxy=insertion_search_geometry(geometry,cad_scene,endq,panel_index)
    p,q,order,feasible=insertion_templates(local,end,endq,limits,proxy,dt=dt)
    n=len(rows);capacity=cache.max_samples
    output=dict(positions=local['ee_pos'][:,None].double().expand(-1,capacity,-1).clone(),
        orientations=local['ee_orn'][:,None].double().expand(-1,capacity,-1).clone(),
        lengths=torch.ones(n,device=rows.device,dtype=torch.long),
        valid=torch.zeros(n,device=rows.device,dtype=torch.bool))
    for key in ('capacity_rejected','residual_rejected','collision_rejected','wall_rejected'):
        output[key]=torch.zeros(n,device=rows.device,dtype=torch.bool)
    output['pretime_positions']=output['positions'].clone()
    output['pretime_orientations']=output['orientations'].clone()
    output['pretime_lengths']=output['lengths'].clone()
    found_routes=torch.zeros(n,device=rows.device,dtype=torch.bool)
    attempts=torch.zeros(n,device=rows.device,dtype=torch.long)
    selected=torch.full_like(attempts,-1)
    def admit(owners,pp,qq,ll):
        pp,qq,ll,overflow=cache._sample(pp,qq,ll)
        cert=certify_insertion_route(pp,qq,ll,overflow,end[owners],endq[owners],
            geometry.select(owners),scene,wall,state,rows[owners],joint_ids,limits,
            config,dt,cache,frame_edge[owners],wall_front[owners])
        for key in output:output[key][owners]=cert[key]
        return cert['valid']
    batch=torch.arange(n,device=rows.device)
    for rank in range(2):
        index=order[:,rank]
        owners=torch.where(~output['valid'] & feasible[batch,index])[0]
        if not len(owners):continue
        attempts[owners]+=1
        found_routes[owners]=True
        good=admit(owners,p[owners,index[owners]],q[owners,index[owners]],
            torch.full_like(owners,p.shape[2]))
        selected[owners[good]]=index[owners[good]]
    pending=torch.where(~output['valid'])[0]
    if len(pending):
        sub={key:value[pending] for key,value in local.items()}
        pp,qq,ll,found=plan_insertion_route(sub,end[pending],endq[pending],limits,proxy.select(pending),dt)
        found_routes[pending]|=found
        owners=pending[found]
        if len(owners):
            good=admit(owners,pp[found],qq[found],ll[found])
            selected[owners[good]]=16
    return output,attempts,selected,found_routes
