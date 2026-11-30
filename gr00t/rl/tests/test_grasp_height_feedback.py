"""Only world Z changes after the first single inner-pad handle contact."""
from types import SimpleNamespace
import pytest
import torch
from gr00t.rl.auto_open.grasp_feedback import GraspHeightFeedback
from gr00t.rl.robot_control.planning_geometry import _quat_rotate as rotate


def fixture(count=1,device='cpu'):
    d=torch.float64
    fixed=torch.tensor([[[.08,-.02,0.],[.12,-.02,0.],[.10,.02,0.]]],dtype=d,device=device)
    def moving(a):return torch.stack(((a/2).cos(),a*0,(a/2).sin(),a*0),-1)
    def surface(normal):
        return SimpleNamespace(query=lambda p:(p.new_zeros(len(p)),p.new_tensor(normal).expand(len(p),3)))
    model=SimpleNamespace(fixed_triangles=fixed,moving_triangles=fixed.clone(),
        pivot=fixed.new_tensor([0.,0.,.06]),moving_pose=moving,
        fixed=surface([0.,0.,1.]),moving=surface([0.,0.,-1.]))
    state=dict(ee_pos=fixed.new_tensor([[.02,-.01,.8]]).expand(count,-1).clone(),
        ee_orn=fixed.new_tensor([[1.,0.,0.,0.]]).expand(count,-1).clone(),
        gripper_position=fixed.new_full((count,1),-.4))
    return GraspHeightFeedback(count,device),model,state


def contacts(model,state):
    point=state['ee_pos'].new_tensor([.1,0.,0.]).expand(len(state['ee_pos']),-1)
    fixed=state['ee_pos']+rotate(state['ee_orn'],point)
    moving=state['ee_pos']+rotate(state['ee_orn'],rotate(model.moving_pose(state['gripper_position'][:,0]),point)+model.pivot)
    return torch.stack((fixed,moving),1),point


def test_fixed_contact_holds_tcp_world_height_and_never_reanchors():
    f,m,s=fixture();points,_=contacts(m,s);rows=torch.tensor([0]);p=s['ee_pos']+s['ee_pos'].new_tensor([[.1,.2,.3]])
    q=m.moving_pose(p.new_tensor([.25]))
    result=f.apply(rows,s,p,q,torch.tensor([[True,False]]),points,m)
    torch.testing.assert_close(result[:,:2],p[:,:2]);assert result[0,2]==s['ee_pos'][0,2]
    # Contact loss/bilateral contact does not reset the latched reference.
    height=result[0,2].clone();s['ee_pos'][:,2]+=.02
    for present in ([[False,False]],[[True,True]],[[False,True]]):
        out=f.apply(rows,s,p,q,torch.tensor(present),points,m)
        assert out[0,2]==height and f.side.item()==1


def test_moving_contact_keeps_material_point_height_as_actual_jaw_closes():
    f,m,s=fixture();points,local=contacts(m,s);rows=torch.tensor([0]);anchor=points[0,1,2].clone()
    p=s['ee_pos']+s['ee_pos'].new_tensor([[.1,.2,.3]]);q=m.moving_pose(p.new_tensor([.2]))
    before=p.clone();first=f.apply(rows,s,p,q,torch.tensor([[False,True]]),points,m)
    for actual in (-.4,-.2,0.):
        s['gripper_position'][:]=actual
        out=f.apply(rows,s,p,q,torch.tensor([[False,True]]),points,m)
        world=out+rotate(q,rotate(m.moving_pose(s['gripper_position'][:,0]),local)+m.pivot)
        torch.testing.assert_close(world[:,2],anchor[None],atol=1e-12,rtol=0)
        torch.testing.assert_close(out[:,:2],p[:,:2])
    assert not torch.equal(out[:,2],first[:,2])
    torch.testing.assert_close(p,before)


def test_no_takeover_for_no_contact_bilateral_or_outer_surface():
    for present in ([[False,False]],[[True,True]]):
        f,m,s=fixture();points,_=contacts(m,s);p=s['ee_pos']+.2
        torch.testing.assert_close(f.apply(torch.tensor([0]),s,p,s['ee_orn'],torch.tensor(present),points,m),p)
        assert f.side.item()==0
    for side in (0,1):
        f,m,s=fixture();points,_=contacts(m,s);p=s['ee_pos']+.2
        mesh=m.fixed if side==0 else m.moving
        normal=[0.,0.,-1.] if side==0 else [0.,0.,1.]
        mesh.query=lambda p:(p.new_zeros(len(p)),p.new_tensor(normal).expand(len(p),3))
        present=torch.tensor([[side==0,side==1]])
        torch.testing.assert_close(f.apply(torch.tensor([0]),s,p,s['ee_orn'],present,points,m),p)
        assert f.side.item()==0


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_sparse_batched_owners_reset_and_world_vertical(device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    f,m,s=fixture(4,device);rows=torch.tensor([3,1,0],device=device)
    # Tilted tool: compensation must still alter world Z only.
    s['ee_orn']=m.moving_pose(s['ee_pos'].new_full((4,),.3))
    points,_=contacts(m,s);p=s['ee_pos'][rows]+.2;q=s['ee_orn'][rows]
    out=f.apply(rows,s,p,q,torch.tensor([[True,False],[False,True],[False,False]],device=device),points[rows],m)
    assert f.side.tolist()==[0,2,0,1]
    torch.testing.assert_close(out[:,:2],p[:,:2]);assert out[0,2]==s['ee_pos'][3,2]
    f.begin(rows[1:2]);assert f.side.tolist()==[0,0,0,1]


def test_lost_moving_contact_holds_last_published_height_despite_jaw_and_nominal_z():
    f,m,s=fixture();points,_=contacts(m,s);rows=torch.tensor([0]);p=s['ee_pos']+.2;q=s['ee_orn']
    result=f.apply(rows,s,p,q,torch.tensor([[False,True]]),points,m)
    height=result[:,2].clone()
    for angle in (-.3,-.1,0.):
        s['gripper_position'][:]=angle;s['ee_pos'][:,2]+=.01;p[:,2]+=.05
        for present in ([[False,False]],[[True,False]]):
            out=f.apply(rows,s,p,q,torch.tensor(present),points,m)
            torch.testing.assert_close(out[:,2],height)
            torch.testing.assert_close(out[:,:2],p[:,:2])
            assert f.side.item()==2


def test_one_inner_contact_and_other_outer_contact_is_still_single_inner():
    f,m,s=fixture();points,_=contacts(m,s);p=s['ee_pos']+.2
    m.moving.query=lambda p:(p.new_zeros(len(p)),p.new_tensor([0.,0.,1.]).expand(len(p),3))
    out=f.apply(torch.tensor([0]),s,p,s['ee_orn'],torch.tensor([[True,True]]),points,m)
    assert f.side.item()==1
    torch.testing.assert_close(out[:,2],s['ee_pos'][:,2])


def test_contact_takeover_and_loss_never_change_the_publication_clock_or_aperture():
    from gr00t.rl.auto_open.joint_grasp_execution import command
    from gr00t.rl.robot_control.motion_targets import PaddedPathBank
    f,m,s=fixture();points,_=contacts(m,s);bank=PaddedPathBank(1,4,'cpu')
    p=s['ee_pos'][:,None].expand(-1,4,-1).clone();p[0,:,2]+=torch.arange(4)*.05
    q=s['ee_orn'][:,None].expand(-1,4,-1).clone();aperture=torch.tensor([[-.4,-.3,-.2,0.]])
    bank.install_tensor(torch.tensor([0]),p,q,torch.tensor([4]));sent=[];angles=[]
    fsm=SimpleNamespace(Stage=SimpleNamespace(GRASP_HANDLE=1),mask=lambda stage:torch.ones(1,dtype=torch.bool),
        _base_hold_command=lambda *args:None,grasp_path=bank,grasp_aperture_path=aperture,
        grasp_feedback=f,joint_grasp_model=m,
        _handle_contacts=lambda *args:(torch.tensor([[False,True]]),torch.tensor([[0.,100.]]),points),
        arm_pose_target=lambda rows,p,q,b:sent.append((p.clone(),q.clone())),
        gripper_target=lambda rows,a,b:angles.append(a.clone()))
    command(fsm,s,None);height=sent[-1][0][:,2].clone()
    fsm._handle_contacts=lambda *args:(torch.zeros(1,2,dtype=torch.bool),torch.zeros(1,2),points*torch.nan)
    for tick in range(1,4):
        s['gripper_position'][:]=aperture[0,tick]
        command(fsm,s,None)
        torch.testing.assert_close(sent[-1][0][:,2],height)
        torch.testing.assert_close(sent[-1][0][:,:2],p[:,tick,:2].float())
        torch.testing.assert_close(sent[-1][1],q[:,tick].float())
        assert bank.index.item()==min(tick+1,3)
    torch.testing.assert_close(torch.stack(angles)[:,0],aperture[0])


def test_recontact_resumes_compensation_and_never_returns_to_nominal_height():
    f,m,s=fixture();rows=torch.tensor([0]);points,local=contacts(m,s)
    p=s['ee_pos']+.2;q=s['ee_orn'];anchor=points[:,1,2].clone()
    current=f.apply(rows,s,p,q,torch.tensor([[False,True]]),points,m)
    for actual in (-.3,-.2,0.):
        before=current[:,2].clone()
        s['gripper_position'][:]=actual;p[:,2]+=.5
        current=f.apply(rows,s,p,q,torch.tensor([[False,False]]),points,m)
        torch.testing.assert_close(current[:,2],before)
        # Recontact at the current physical material point resumes compensation.
        newpoints,_=contacts(m,s)
        current=f.apply(rows,s,p,q,torch.tensor([[False,True]]),newpoints,m)
        expected=anchor-rotate(q,rotate(m.moving_pose(s['gripper_position'][:,0]),local)+m.pivot)[:,2]
        torch.testing.assert_close(current[:,2],expected,atol=1e-12,rtol=0)
        assert not torch.equal(current[:,2],before)
        assert not torch.equal(current[:,2],p[:,2])
