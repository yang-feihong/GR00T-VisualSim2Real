"""Release duration, per-environment iterate selection and original certificates."""
from types import SimpleNamespace as NS
import pytest
import torch

from gr00t.rl.auto_open.joint_route_guidance import smooth_execution_seconds, ReleaseGuide


@pytest.mark.parametrize('distance,turn,peak',[(0.,0.,0.),(1.,0.,0.),(0.,1.,0.),
    (0.,0.,.4),(1.,1.,.4)])
@pytest.mark.parametrize('dt',[.01,.02,.04])
def test_duration_matches_concurrent_motion_rates(distance,turn,peak,dt):
    from gr00t.rl.auto_open.grasp_routes import EE_TRANSLATION_SPEED_M_S, EE_ROTATION_STEP_RAD
    from gr00t.rl.robot_control.execution import GRIPPER_COMMAND_MAX_SPEED_RAD_S
    u=torch.linspace(0,1,65,dtype=torch.float64)
    p=torch.stack((u*distance,u*0,u*0),-1)[None].requires_grad_()
    q=torch.stack(((u*turn/2).cos(),u*0,(u*turn/2).sin(),u*0),-1)[None].requires_grad_()
    a=(-peak*(1-(2*u-1).abs()))[None].requires_grad_()
    actual=smooth_execution_seconds(p,q,a,dt)
    expected=((distance/EE_TRANSLATION_SPEED_M_S)**4+(turn/(EE_ROTATION_STEP_RAD/dt))**4+
              (2*peak/GRIPPER_COMMAND_MAX_SPEED_RAD_S)**4)**.25
    torch.testing.assert_close(actual,torch.tensor([expected],dtype=actual.dtype))
    flipped=q.detach().clone();flipped[:,1::2]*=-1
    torch.testing.assert_close(smooth_execution_seconds(p,flipped,a,dt),actual)
    actual.sum().backward()
    assert all(torch.isfinite(v.grad).all() for v in (p,q,a))


def test_certificate_preserves_sparse_owners_and_skips_overflow(monkeypatch):
    from gr00t.rl.auto_open import joint_route_guidance as module
    roots=torch.zeros(3,13);roots[:,0]=torch.tensor([71.,22.,73.])
    guide=ReleaseGuide(None,None,None,None,torch.tensor([7,2,7]),-torch.ones(3),torch.zeros(3),
        .02,roots,torch.zeros(3,6),torch.tensor([[-3.,3.]]*6))
    calls=[]
    def mesh(model,scene,nonhandle,rows,p,q,a,length,dt):
        calls.append(('mesh',rows.tolist()))
        return rows==7
    def inverse(p,q,length,roots,*args,**kwargs):
        calls.append(('inverse',roots[:,0].tolist()))
        return torch.ones(len(p),dtype=torch.bool),{}
    monkeypatch.setattr(module,'release_path_clear',mesh)
    monkeypatch.setattr(module,'certify_continuous_ik',lambda *a,**kw:(inverse(*a,**kw)[0],None,{}))
    p=torch.zeros(3,4,3);q=torch.zeros(3,4,4);a=torch.zeros(3,4)
    valid=guide.certify(p,q,a,torch.tensor([4,4,5]),owners=torch.tensor([2,1,0]))
    assert valid.tolist()==[True,False,False]
    assert calls==[('mesh',[7,2]),('inverse',[73.])]
    assert guide.inverse_checked.tolist()==[False,False,True]
    assert guide.certificate_attempts.tolist()==[1,1,1]




@pytest.mark.parametrize('reject',[None,'mesh','inverse','overflow'])
def test_release_initializers_do_not_override_full_certificates(monkeypatch,reject):
    from gr00t.rl.auto_open import ee_release as module, ee_gradient_route, retract_guidance
    from gr00t.rl.robot_control import ee_commands, ee_planning
    rows=torch.tensor([7,2,5]);n=len(rows)
    q=torch.tensor([[1.,0.,0.,0.]],dtype=torch.float64).expand(8,-1)
    state=dict(gripper_command=torch.zeros(8,1),dof_pos=torch.zeros(8,6),root_states=torch.zeros(8,13))
    state.update(ee_pos=torch.zeros(8,3),ee_orn=q)
    scene=NS(update=lambda state:None)
    planner=NS(planning_environment=NS(dt=.02),joint_grasp_model=None,joint_grasp_lever=scene,
        retract_scene=scene,joint_grasp_scene=scene,arm_joint_ids=torch.arange(6),
        joint_limits=torch.tensor([[-3.,3.]]*6),gpu_stage_constants={'geometry':{'panel_body_idx':1}})
    fsm=NS(q_open=-torch.ones(8),q_closed=torch.zeros(8),release_restore_path=NS(capacity=512))
    monkeypatch.setattr(ee_commands,'previous_ee_target',lambda *args:(torch.zeros(n,3),q[rows]))
    monkeypatch.setattr(ee_commands,'ee_command_route_state',lambda *args:dict(root_states=state['root_states'][rows]))
    monkeypatch.setattr(module,'GripperTransitGeometry',lambda *args:None)
    monkeypatch.setattr(retract_guidance,'with_retract_guidance',lambda state,*args:state)
    p=torch.zeros(n,2,3,dtype=torch.float64);p[:,1,0]=.1;qq=q[rows,None].expand(-1,2,-1)
    monkeypatch.setattr(ee_planning,'plan_ee_path',lambda *args,**kwargs:
        (p,qq,torch.full((n,),2),torch.tensor([True,False,True])))
    monkeypatch.setattr(module,'aperture_comfort',lambda p,q,a,*args,**kwargs:(a,{}))
    initializers={}
    def aperture_seed(p,q,a,*args,**kwargs):
        initializers['original']=args[-1].clone()
        candidate=a.clone();candidate[:,1:-1]-=.1
        return candidate,torch.tensor([True,True,False])
    monkeypatch.setattr(module,'release_aperture_seed',aperture_seed)
    calls=[]
    def optimized(p,q,a,length,owners,*args,**kwargs):
        guide=kwargs['guide'];calls.append(owners.tolist())
        guide.main_objective_evaluations=20
        guide.aperture_objective_evaluations=8
        assert not hasattr(guide,'eligible')
        # A disconnected DP has no certified backtracking solution to retain.
        torch.testing.assert_close(a[2],initializers['original'][2])
        guide.mesh_valid[:]=True;guide.inverse_checked[:]=True;guide.inverse_valid[:]=True
        length=length.clone()
        if reject=='mesh':guide.mesh_valid[0]=False
        if reject=='inverse':guide.inverse_valid[1]=False
        if reject=='overflow':length[2]=p.shape[1]+1
        return p,q,a,length
    monkeypatch.setattr(ee_gradient_route,'optimize_route',optimized)
    def duplicate(*args,**kwargs):raise AssertionError('duplicate certification outside iterate selection')
    monkeypatch.setattr(module,'release_path_clear',duplicate)
    result=module.plan_release_route(planner,fsm,state,rows,p[:,1],q[rows])
    expected=[True,True,True]
    if reject is not None:expected[{'mesh':0,'inverse':1,'overflow':2}[reject]]=False
    assert calls==[[7,2,5]] and result[4].tolist()==expected
    assert scene._ee_release_last_metrics['route_found']==[True,False,True]
    assert scene._ee_release_last_metrics['configured']==[True,True,False]
    assert set(scene._ee_release_last_metrics)=={'route_found','configured','fits_capacity',
        'mesh_clear','inverse_checked','inverse_valid','admitted',
        'main_objective_evaluations','aperture_objective_evaluations'}
    assert scene._ee_release_last_metrics['main_objective_evaluations']==20
    assert scene._ee_release_last_metrics['aperture_objective_evaluations']==8
