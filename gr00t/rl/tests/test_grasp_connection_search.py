from types import SimpleNamespace as NS
import torch
import pytest
from gr00t.rl.auto_open import grasp_connection_search as module

@pytest.fixture(autouse=True)
def isolate_connection_certificates(monkeypatch):
    from gr00t.rl.auto_open import gripper_soft_objective
    monkeypatch.setattr(gripper_soft_objective,'published_body_gaps',
        lambda model,lever,rows,p,q,a,length:p.new_full((*p.shape[:2],2),.08))



@pytest.mark.parametrize("local_departure", [False, True])
def test_sampled_connections_keep_boundaries_joint_limits_and_published_witness(monkeypatch,local_departure):
    from gr00t.rl.robot_control import kinematics
    def fk(root,quat,joints):
        return root+joints[:,:3],torch.eye(3,dtype=root.dtype)[None].expand(len(root),-1,-1),torch.eye(6,dtype=root.dtype)[None].expand(len(root),-1,-1)
    monkeypatch.setattr(kinematics,'b2z1_gripper_pose_and_jacobian',fk)
    inverse_targets=[]
    def inverse(p,q,roots,seeds,limits):
        inverse_targets.append(p.clone())
        value=seeds.clone();value[:,:3]=p-roots[:,:3]
        return torch.ones(len(p),dtype=torch.bool),value
    monkeypatch.setattr(module,'endpoint_inverse',inverse)
    monkeypatch.setattr(module.pose_planning,'solve_pose_targets',lambda p,q,**kw:NS(arm_joint_positions=kw['initial_arm_joint_positions']))
    class Lever:
        def gaps(self,rows,model,p,q,angles,**kw):
            moving=-angles*.05-.02;zero=torch.zeros_like(p)
            return moving*0,moving,zero,zero
    start=torch.tensor([[.1,0.,.5],[.1,.1,.5]],dtype=torch.float64)
    end=start+torch.tensor([[.05,0.,0.],[.5,0.,0.]]);q=torch.tensor([[1.,0.,0.,0.]],dtype=start.dtype).expand(2,-1)
    roots=torch.zeros(2,13,dtype=start.dtype);roots[:,3]=1
    joints=torch.zeros(2,6,dtype=start.dtype);joints[:,:3]=start
    goal=joints.clone();goal[:,:3]=end
    owner,eligible,seeds,values=module.configuration_connection_bank(start,q,end,q,roots,joints,goal,
        torch.full((2,),-.8),torch.full((2,),-1.),torch.full((2,),-.2),
        torch.tensor([[-1.,1.]]*6,dtype=start.dtype),dt=.02,capacity=1024,
        model=None,lever=Lever(),rows=torch.tensor([4,1]),local_departure=local_departure)
    p,qq,a,length,guide=values
    # Short correction proposals stay local; a long reach keeps the original
    # broad corridor coverage, without a contact-state or episode branch.
    capture=inverse_targets[0].reshape(2,-1,3)
    offset=(capture-(start if local_departure else end)[:,None]).norm(dim=-1).amax(-1)
    if local_departure:
        assert (offset>.07).all()  # start-anchored full neighborhood even near goal
    else:
        assert offset[0]<.015 and offset[1]>.07
    assert len(owner)==2*module.MAX_CONNECTION_CANDIDATES and eligible.all()
    torch.testing.assert_close(p[:,0],start[owner].to(p));torch.testing.assert_close(qq[:,0],q[owner].to(qq))
    torch.testing.assert_close(p[torch.arange(len(p)),length-1],end[owner].to(p))
    for i,l in enumerate(length):
        l=int(l);assert l<=1024
        assert (guide[i,:l].abs()<=1).all()
        assert guide[i,:l].diff(dim=0).abs().max()<=.020001
        torch.testing.assert_close(p[i,:l],guide[i,:l,:3].to(p),atol=2e-7,rtol=0)
        assert a[i,0]==torch.tensor(-.8).to(a) and a[i,l-1]==torch.tensor(-.2).to(a)
        from gr00t.rl.robot_control.execution import GRIPPER_COMMAND_MAX_SPEED_RAD_S
        assert a[i,:l].diff().abs().max()<=GRIPPER_COMMAND_MAX_SPEED_RAD_S*.02+1e-6


def test_connection_recovery_cannot_bypass_dense_inverse_gate(monkeypatch):
    from gr00t.rl.auto_open import joint_grasp
    n,width=2,4
    owner=torch.tensor([0,0]);eligible=torch.ones(2,dtype=torch.bool);seeds=torch.zeros(2,6)
    p=torch.zeros(n,width,3);q=torch.tensor([1.,0.,0.,0.]).expand(n,width,4).clone()
    a=torch.zeros(n,width);length=torch.full((n,),width);guide=torch.zeros(n,width,6)
    monkeypatch.setattr(module,'configuration_connection_bank',lambda *a,**kw:(owner,eligible,seeds,(p,q,a0,length,guide)))
    a0=a
    calls=[]
    def inverse(*args,**kw):
        calls.append(kw['checked_mask'].clone())
        return torch.full((len(args[0]),),len(calls)==1,dtype=torch.bool),{}
    monkeypatch.setattr(module,'check_configuration_witness',inverse)
    geometries=[]
    def geometry(*args,**kw):
        geometries.append(kw['query_mask'].clone());return torch.ones_like(kw['query_mask']),{}
    monkeypatch.setattr(joint_grasp,'grasp_route_geometry',geometry)
    xyz=torch.zeros(1,3);orn=torch.tensor([[1.,0.,0.,0.]]);root=torch.zeros(1,13);root[:,3]=1
    result=module.search_configuration_connections(xyz,orn,xyz,orn,root,torch.zeros(1,6),torch.zeros(1,6),
        torch.zeros(1),-torch.ones(1),torch.zeros(1),torch.tensor([[-1.,1.]]*6),
        dt=.02,capacity=width,model=None,lever=None,scene=None,rows=torch.tensor([0]),
        center=xyz,axis=xyz,half=torch.ones(1),radius=torch.ones(1),panel_index=1)
    assert len(calls)==5 and len(geometries)==1
    assert not result[4].any() and result[5]['geometry_routes'].item()==0


def test_ranking_cannot_reaccept_a_dense_geometry_rejection(monkeypatch):
    from gr00t.rl.auto_open import joint_grasp,gripper_soft_region
    n,width=2,4
    p=torch.zeros(n,width,3,dtype=torch.float64);p[1,:,0]=.1
    q=p.new_tensor([1.,0.,0.,0.]).expand(n,width,4).clone()
    a=p.new_zeros(n,width);length=torch.full((n,),width);guide=p.new_zeros(n,width,6)
    monkeypatch.setattr(module,'configuration_connection_bank',lambda *args,**kw:(
        torch.tensor([0,0]),torch.ones(2,dtype=torch.bool),p.new_zeros(2,6),(p,q,a,length,guide)))
    monkeypatch.setattr(module,'check_configuration_witness',lambda pp,*args,**kw:(torch.ones(len(pp),dtype=torch.bool),{}))
    calls=[]
    def geometry(*args,**kw):
        calls.append(kw['query_mask']);clear=torch.ones_like(kw['query_mask'])
        if len(calls)==2:clear[0,1]=False
        return clear,{}
    monkeypatch.setattr(joint_grasp,'grasp_route_geometry',geometry)
    class Soft:
        def __init__(self,*args,**kw):self.rows=args[2]
        def distance(self,p,q,a):return p.new_full(p.shape[:2],.08)
    monkeypatch.setattr(gripper_soft_region,'GripperSoftRegion',Soft)
    xyz=p.new_zeros(1,3);orn=p.new_tensor([[1.,0.,0.,0.]]);root=p.new_zeros(1,13);root[:,3]=1
    result=module.search_configuration_connections(xyz,orn,xyz,orn,root,p.new_zeros(1,6),p.new_zeros(1,6),
        p.new_zeros(1),-p.new_ones(1),p.new_zeros(1),p.new_tensor([[-1.,1.]]*6),
        dt=.02,capacity=width,model=None,lever=None,scene=None,rows=torch.tensor([0]),
        center=xyz,axis=xyz,half=p.new_ones(1),radius=p.new_ones(1),panel_index=1)
    assert result[4].item() and result[5]['selected'].item()==1
    assert len(calls)==2 and result[5]['geometry_routes'].item()==1
    torch.testing.assert_close(result[0],p[1:2])


def test_valid_fk_witness_is_preserved_instead_of_changing_inverse_branch(monkeypatch):
    from gr00t.rl.robot_control import kinematics
    def fk(root,quat,joints):
        return root+joints[:,:3],torch.eye(3,dtype=root.dtype)[None].expand(len(root),-1,-1),None
    monkeypatch.setattr(kinematics,'b2z1_gripper_pose_and_jacobian',fk)
    calls=[]
    def forbidden(*args,**kw):calls.append(1);raise AssertionError('A verified witness must not be re-solved')
    monkeypatch.setattr(module.pose_planning,'solve_pose_targets',forbidden)
    root=torch.zeros(2,3,dtype=torch.float64);orientation=torch.tensor([[0.,0.,0.,1.]],dtype=root.dtype).expand(2,-1)
    joints=torch.tensor([[.1,.2,.3,0.,0.,0.],[.2,.1,.4,0.,0.,0.]],dtype=root.dtype)
    p=joints[:,:3].clone();p[:,0]+=.00006
    q=torch.tensor([[1.,0.,0.,0.]],dtype=root.dtype).expand(2,-1)
    result=module.configuration_witness_fk(p,q,base_position_world=root,base_orientation_world_xyzw=orientation,
        initial_arm_joint_positions=joints,joint_limits=root.new_tensor([[-1.,1.]]*6))
    assert not calls and result.exact.all()
    torch.testing.assert_close(result.arm_joint_positions,joints,rtol=0,atol=0)
    assert result.position_error.norm(dim=-1).max()<=.000061


def test_witness_fast_path_never_waives_joint_limits_or_orientation_precision(monkeypatch):
    from gr00t.rl.robot_control import kinematics
    from legged_gym.utils.ee_steady_inverse_gpu import BatchedSteadyEeInverseResult
    def fk(root,quat,joints):
        return root+joints[:,:3],torch.eye(3,dtype=root.dtype)[None].expand(len(root),-1,-1),None
    monkeypatch.setattr(kinematics,'b2z1_gripper_pose_and_jacobian',fk)
    calls=[]
    def original(p,q,**kw):
        calls.append(len(p));j=kw['initial_arm_joint_positions']
        return BatchedSteadyEeInverseResult(command_position_world=j[:,:3],
            command_orientation_world_wxyz=q,arm_joint_positions=j,arm_position_targets=j.clone(),
            position_error=p*0,orientation_error=p*0,exact=torch.zeros(len(p),dtype=torch.bool))
    monkeypatch.setattr(module.pose_planning,'solve_pose_targets',original)
    root=torch.zeros(3,3,dtype=torch.float64);body=root.new_tensor([[0.,0.,0.,1.]]).expand(3,-1)
    joints=root.new_zeros(3,6);joints[:,0]=root.new_tensor([.1,1.1,.3])
    p=joints[:,:3].clone();q=root.new_tensor([[1.,0.,0.,0.]]).expand(3,-1).clone()
    q[2]=root.new_tensor([.99995,0.,0.,.0099998])
    result=module.configuration_witness_fk(p,q,base_position_world=root,base_orientation_world_xyzw=body,
        initial_arm_joint_positions=joints,joint_limits=root.new_tensor([[-1.,1.]]*6))
    assert calls==[] and result.exact.tolist()==[True,False,False]


def test_local_search_preserves_legacy_coverage_for_only_unresolved_rows(monkeypatch):
    calls=[]
    def bank(start,start_q,end,end_q,roots,joints,goal,initial,opened,closed,limits,**kw):
        calls.append(kw)
        legacy=kw.get('corridor_scale')==1.
        n=len(start);width=kw['capacity']
        p=start[:,None].expand(n,width,3).clone()+(.5 if legacy else 0.)
        q=start_q[:,None].expand(n,width,4).clone();a=start.new_zeros(n,width)
        lengths=torch.full((n,),width,dtype=torch.long)
        found=torch.ones(n,dtype=torch.bool) if legacy else (torch.tensor([True,False]) if n==2 else torch.zeros(n,dtype=torch.bool))
        count=torch.full((n,),16 if legacy else 8,dtype=torch.long)
        detail={k:count.clone() for k in ['attempts','inverse_routes','geometry_routes','inverse_queries','geometry_queries']}
        detail['selected']=torch.full((n,),3 if legacy else 2,dtype=torch.long)
        return p,q,a,lengths,found,detail
    monkeypatch.setattr(module,'_search_configuration_bank',bank)
    p=torch.zeros(2,3);q=torch.tensor([[1.,0.,0.,0.]]).expand(2,-1)
    root=torch.zeros(2,13);joints=torch.zeros(2,6);angles=torch.zeros(2)
    out=module.search_configuration_connections(p,q,p,q,root,joints,joints,
        angles,-torch.ones(2),angles,torch.tensor([[-1.,1.]]*6),dt=.02,capacity=4,
        model=None,lever=None,scene=None,rows=torch.tensor([4,1]),center=p,axis=p,
        half=torch.ones(2),radius=torch.ones(2),panel_index=1)
    assert len(calls)==4 and all(c['rows'].tolist()==[1] for c in calls[1:])
    assert calls[-1]['continuous_clock'] is False
    assert out[4].all() and (out[0][0]==0).all() and (out[0][1]==.5).all()
    assert out[5]['attempts'].tolist()==[8,40]
    assert out[5]['selected'].tolist()==[2,module.MAX_CONNECTION_CANDIDATES+3]


def test_departure_retry_preserves_existing_successes(monkeypatch):
    calls=[]
    def fake(start,*args,rows,**kw):
        calls.append((rows.tolist(),kw.get('local_departure',False)))
        turn=len(calls);n=len(start)
        valid=torch.tensor([True,False,False]) if turn==1 else (torch.tensor([True,False]) if turn==2 else torch.tensor([True]))
        stats={k:torch.ones(n,dtype=torch.long) for k in ('attempts','inverse_routes','geometry_routes','inverse_queries','geometry_queries','selected')}
        return torch.full((n,2,3),float(turn)),torch.full((n,2,4),float(turn)),torch.full((n,2),float(turn)),torch.full((n,),2),valid,stats
    monkeypatch.setattr(module,'_search_configuration_bank',fake)
    p=torch.zeros(3,3);q=torch.zeros(3,4);root=torch.zeros(3,13);j=torch.zeros(3,6);a=torch.zeros(3)
    result=module.search_configuration_connections(p,q,p,q,root,j,j,a,a,a,torch.zeros(6,2),dt=.02,capacity=2,model=None,lever=None,scene=None,rows=torch.tensor([7,2,9]),center=p,axis=p,half=a,radius=a,panel_index=1)
    assert calls==[([7,2,9],False),([2,9],True),([9],False)]
    assert result[4].all()
    assert result[0][:,0,0].tolist()==[1.,2.,3.]
    assert result[5]['selected'].tolist()==[1,17,25]
    assert result[5]['attempts'].tolist()==[1,2,3]


def test_expansion_preserves_row_owners_and_selected_joint_witness(monkeypatch):
    calls=[]
    def fake(start,*args,rows,**kw):
        turn=len(calls)+1;n=len(start);calls.append((rows.tolist(),kw.get('corridor_scale'),kw.get('local_departure',False)))
        valid=torch.zeros(n,dtype=torch.bool);valid[0]=True
        stats={k:torch.ones(n,dtype=torch.long) for k in ('attempts','inverse_routes','geometry_routes','inverse_queries','geometry_queries','selected')}
        stats['joint_witness']=torch.full((n,2,6),float(turn))
        return torch.full((n,2,3),float(turn)),torch.full((n,2,4),float(turn)),torch.full((n,2),float(turn)),torch.full((n,),2),valid,stats
    monkeypatch.setattr(module,'_search_configuration_bank',fake)
    p=torch.zeros(4,3);q=torch.zeros(4,4);root=torch.zeros(4,13);j=torch.zeros(4,6);a=torch.zeros(4)
    result=module.search_configuration_connections(p,q,p,q,root,j,j,a,a,a,torch.zeros(6,2),dt=.02,capacity=2,model=None,lever=None,scene=None,rows=torch.tensor([7,2,9,4]),center=p,axis=p,half=a,radius=a,panel_index=1)
    assert calls==[([7,2,9,4],None,False),([2,9,4],None,True),([9,4],2.,False),([4],1.,False)]
    assert result[4].all() and result[0][:,0,0].tolist()==[1.,2.,3.,4.]
    assert result[5]['joint_witness'][:,0,0].tolist()==[1.,2.,3.,4.]
    assert result[5]['selected'].tolist()==[1,17,25,9]
