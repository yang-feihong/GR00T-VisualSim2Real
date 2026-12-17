from types import SimpleNamespace as NS
import torch


def test_branch_recovery_reuses_full_path_geometry_and_preserves_start(monkeypatch):
    from gr00t.rl.auto_open import joint_grasp as module, joint_grasp_endpoint, grasp_kinematics, ee_initial_route
    from gr00t.rl.robot_control import pose_planning
    n,width=2,4
    inherited_seeds=[]
    def inverse_start(p,q,**kw):
        assert not kw["initial_arm_joint_positions"].any()
        joints=p.new_zeros(len(p),6);joints[:,:3]=p
        inherited_seeds.append(joints.clone())
        return NS(arm_joint_positions=joints)
    monkeypatch.setattr(pose_planning,"solve_pose_targets",inverse_start)
    start=torch.tensor([[.3,0.,.9],[.4,0.,.9]],dtype=torch.float64)
    end=start+torch.tensor([.1,0.,0.],dtype=start.dtype)
    q=torch.tensor([[1.,0.,0.,0.]],dtype=start.dtype).expand(n,-1)
    def endpoints(model,scene,lever,rows,center,orn,*args):
        return (end[:,None].expand(-1,7,-1),q[:,None].expand(-1,7,-1),
                start.new_zeros(n,7),torch.ones(n,7,dtype=torch.bool),
                torch.ones(n,7,dtype=torch.bool),start.new_ones(n,7))
    monkeypatch.setattr(joint_grasp_endpoint,'solve_grasp_endpoints',endpoints)
    monkeypatch.setattr(grasp_kinematics,'endpoint_inverse',lambda p,q,*args:(
        torch.ones(len(p),dtype=torch.bool),p.new_zeros(len(p),6)))
    def route(p,q,end,end_q,initial,opened,closed,**kwargs):
        u=torch.linspace(0,1,width,dtype=p.dtype)[None,:,None]
        pp=torch.lerp(p[:,None],end[:,None],u)
        return pp,q[:,None].expand(-1,width,-1),p.new_zeros(len(p),width),torch.full((len(p),),width)
    monkeypatch.setattr(ee_initial_route,'GRASP_ROUTE_CANDIDATE_COUNT',1)
    monkeypatch.setattr(ee_initial_route,'initial_grasp_route',route)
    def branch(p,q,end,end_q,roots,joints,goal,initial,opened,closed,**kwargs):
        torch.testing.assert_close(joints[:,:3],p)
        return (*route(p,q,end,end_q,initial,opened,closed),joints[:,None].expand(-1,width,-1))
    monkeypatch.setattr(ee_initial_route,'configuration_grasp_route',branch)
    def inverse(p,*args,**kwargs):
        return torch.full((len(p),),kwargs.get('sample_seeds') is not None,dtype=torch.bool),{}
    monkeypatch.setattr(pose_planning,'validate_pose_path',inverse)
    queries=[]
    def geometry(model,scene,rows,p,q,a,*args,query_mask,**kwargs):
        queries.append(query_mask.clone())
        clear=torch.ones_like(query_mask);clear[1,1]=False
        return clear,{}
    monkeypatch.setattr(module,'grasp_route_geometry',geometry)
    root=start.new_zeros(n,13);root[:,3]=1.
    state=dict(ee_pos=start,ee_orn=q,ee_goal_cart_world=start,ee_goal_orn_quat_world=q,
        gripper_command=start.new_zeros(n,1),root_states=root,dof_pos=start.new_zeros(n,6))
    plan=module.plan_joint_grasp(state,torch.tensor([4,1]),None,NS(room=None),end,end,
        start.new_ones(n),start.new_ones(n),start.new_full((n,),-1.),start.new_zeros(n),q,
        torch.arange(6),start.new_tensor([[-3.,3.]]*6),capacity=width,state_rows=torch.arange(n),
        door_normal=start.new_tensor([[1.,0.,0.]]).expand(n,-1),panel_body_index=0)
    assert len(inherited_seeds)==1
    assert plan.valid.tolist()==[True,False]
    assert plan.diagnostics['branch_route_attempts'].tolist()==[1,1]
    assert plan.diagnostics['selected_route'].tolist()==[1,-1]
    assert queries[0].tolist()==[[True,True,True,False]]*2
    torch.testing.assert_close(plan.positions[0,0],start[0])


def test_fk_fallback_continues_command_branch_without_a_measured_waypoint(monkeypatch):
    from gr00t.rl.auto_open.ee_initial_route import configuration_grasp_route
    from gr00t.rl.robot_control import kinematics
    def forward(position,orientation,joints):
        return position+joints[:,:3],torch.eye(3,dtype=position.dtype)[None].expand(len(position),-1,-1),None
    monkeypatch.setattr(kinematics,'b2z1_gripper_pose_and_jacobian',forward)
    start=torch.tensor([[.3,0.,.9]],dtype=torch.float64)
    end=start+torch.tensor([[.1,0.,0.]],dtype=torch.float64)
    q=torch.tensor([[1.,0.,0.,0.]],dtype=torch.float64)
    roots=torch.zeros(1,13,dtype=torch.float64);roots[:,3]=1
    command_joints=torch.zeros(1,6,dtype=torch.float64);command_joints[:,:3]=start
    goal=command_joints.clone();goal[:,0]+=.1
    p,qq,a,length,seeds=configuration_grasp_route(start,q,end,q,roots,command_joints,goal,
        torch.zeros(1,dtype=torch.float64),torch.full((1,),-1.,dtype=torch.float64),
        torch.zeros(1,dtype=torch.float64),dt=.02,capacity=512)
    assert length.item()<=512
    torch.testing.assert_close(p[:,0],start.to(p))
    assert (p[0,:length[0],0]>=.3-1e-7).all() and (p[0,:length[0],0]<=.4+1e-7).all()
    assert (p[0,1:length[0],0]>=p[0,:length[0]-1,0]).all()
    torch.testing.assert_close(seeds[:,0],command_joints.to(seeds))
