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


@pytest.mark.parametrize('transit',[False,True])
def test_certificate_preserves_sparse_owners_and_skips_overflow(monkeypatch,transit):
    from gr00t.rl.auto_open import joint_route_guidance as module, route_collision_acceptance, jaw_transit_acceptance
    roots=torch.zeros(3,13);roots[:,0]=torch.tensor([71.,22.,73.])
    guide=ReleaseGuide(None,None,None,None,torch.tensor([7,2,7]),-torch.ones(3),torch.zeros(3),
        .02,roots,torch.zeros(3,6),torch.tensor([[-3.,3.]]*6))
    calls=[]
    def mesh(model,scene,lever,rows,p,q,a,length,dt,**kwargs):
        calls.append(('mesh',rows.tolist()))
        return (rows!=7).long()
    def inverse(p,q,length,roots,*args,**kwargs):
        calls.append(('inverse',roots[:,0].tolist()))
        return torch.ones(len(p),dtype=torch.bool),{}
    monkeypatch.setattr(route_collision_acceptance,'collision_counts',mesh)
    def transits(model,lever,rows,p,q,a,length):
        assert rows.tolist()==[7]
        return torch.tensor([[int(transit),0]],device=p.device)
    monkeypatch.setattr(jaw_transit_acceptance,'jaw_transit_counts',transits)
    monkeypatch.setattr(module,'red_handle_rejection_counts',lambda guide,p,q,a,length,**kw:torch.zeros_like(length))
    monkeypatch.setattr(module,'certify_continuous_ik',lambda p,q,*a,**kw:(inverse(p,q,*a,**kw)[0],NS(arm_joint_positions=p.new_zeros(len(p),p.shape[1],6)),{}))
    p=torch.zeros(3,4,3);q=torch.zeros(3,4,4);q[...,0]=1;a=torch.zeros(3,4)
    valid=guide.certify(p,q,a,torch.tensor([4,4,5]),owners=torch.tensor([2,1,0]))
    assert valid.tolist()==[not transit,False,False]
    assert calls==([('mesh',[7,2])] if transit else [('mesh',[7,2]),('inverse',[73.])])
    assert guide.inverse_checked.tolist()==[False,False,not transit]
    assert guide.certificate_attempts.tolist()==[1,1,1]




@pytest.mark.parametrize('reject',[None,'mesh','inverse','overflow'])
def test_release_initializers_do_not_override_full_certificates(monkeypatch,reject):
    from gr00t.rl.auto_open import ee_release, ee_endpoint_route as shared, ee_route_initialization
    from gr00t.rl.robot_control import pose_planning
    rows=torch.tensor([7,2,5]);n=len(rows)
    q=torch.tensor([[1.,0.,0.,0.]],dtype=torch.float64).expand(8,-1)
    command=torch.tensor([[.3,.2,.8]],dtype=torch.float64).expand(8,-1)
    state=dict(gripper_command=torch.zeros(8,1),dof_pos=torch.zeros(8,6),root_states=torch.zeros(8,13),
               ee_pos=torch.zeros(8,3),ee_orn=q)
    monkeypatch.setattr(shared,'previous_ee_target',lambda state,r:(command[r],q[r]))
    scene=NS(update=lambda state:None)
    planner=NS(planning_environment=NS(dt=.02),joint_grasp_model=None,joint_grasp_lever=scene,
        retract_scene=scene,arm_joint_ids=torch.arange(6),joint_limits=torch.tensor([[-3.,3.]]*6),
        gpu_stage_constants={'geometry':{'panel_body_idx':1}})
    fsm=NS(q_open=-torch.ones(8),q_closed=torch.zeros(8),release_restore_path=NS(capacity=128))
    end=command[rows].clone();end[:,0]+=.1
    calls=[]
    def initialize(model,scene,lever,r,start,start_q,target,target_q,*args,**kwargs):
        assert torch.equal(r,rows) and torch.equal(start,command[rows])
        u=torch.linspace(0,1,65,dtype=start.dtype)[None,:,None]
        p=torch.lerp(start[:,None],target[:,None],u)
        return p,start_q[:,None].expand(-1,65,-1),p.new_zeros(n,65),p.new_zeros(n,65,6),p.new_zeros(n,6),p.new_full((n,),.2),{}
    monkeypatch.setattr(ee_route_initialization,'initialize_route',initialize)
    monkeypatch.setattr(pose_planning,'solve_pose_grid',lambda p,*a,**kw:NS(arm_joint_positions=p.new_zeros(n,65,6)))
    class Guide:
        def __init__(self,*args):
            self.mesh_valid=torch.ones(n,dtype=torch.bool);self.inverse_checked=self.mesh_valid.clone();self.inverse_valid=self.mesh_valid.clone()
            self.release_phase_samples=torch.full((n,),16)
        def certify(self,p,q,a,length):
            calls.append('final_certificate')
            result=torch.ones(n,dtype=torch.bool)
            if reject=='mesh':self.mesh_valid[0]=False;result[0]=False
            if reject=='inverse':self.inverse_valid[1]=False;result[1]=False
            return result
    monkeypatch.setattr(shared,'ReleaseGuide',Guide)
    def optimize(p,q,a,length,r,*args,**kwargs):
        calls.append(r.tolist());guide=kwargs['guide']
        assert guide.in_place_release and not hasattr(guide,'eligible')
        guide.main_objective_evaluations=20;guide.aperture_objective_evaluations=8
        guide.selected_objective_evaluation=torch.zeros(n,dtype=torch.long)
        scene._ee_gradient_last_metrics={}
        length=length.clone()
        if reject=='overflow':length[2]=p.shape[1]+1
        return p,q,a,length
    monkeypatch.setattr(shared,'optimize_route',optimize)
    result=ee_release.plan_release_route(planner,fsm,state,rows,end,q[rows])
    expected=[True,True,True]
    if reject is not None:expected[{'mesh':0,'inverse':1,'overflow':2}[reject]]=False
    assert calls==[[7,2,5],'final_certificate'] and result[4].tolist()==expected
    assert scene._ee_release_last_metrics['main_objective_evaluations']==20
    assert scene._ee_release_last_metrics['aperture_objective_evaluations']==8
