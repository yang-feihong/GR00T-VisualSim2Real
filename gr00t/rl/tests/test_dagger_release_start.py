"""Shared expert release inherits the real start, not arbitrary new contacts."""
import pytest
import torch

from gr00t.rl.auto_open.ee_release import release_path_clear
from gr00t.rl.tests.test_gripper_transit_geometry import model,obstacle,poses


def release():
    p,q=poses(155);p[:,:,0]=.005
    p[:,121:,0]=torch.linspace(.006,.085,34)
    return p,q,torch.zeros(1,155),torch.tensor([155])


def test_formal_expert_panel_contact_at_start_is_allowed_without_dagger_flags():
    p,q,a,length=release();scene=obstacle([0.,0.,0.]);rows=torch.tensor([0])
    assert release_path_clear(model(),scene,scene,rows,p,q,a,length,.02).item()
    assert release_path_clear(model(),scene,scene,rows,p,q,a,length,.02,
        allow_initial_contacts=torch.tensor([True])).item()


@pytest.mark.parametrize('change',['recontact','new_obstacle','uncleared_endpoint','too_slow'])
def test_start_exemption_never_waives_recontact_new_pairs_or_uncleared_destination(change):
    p,q,a,length=release();scene=obstacle([0.,0.,0.]);rows=torch.tensor([0])
    if change=='recontact':p[:,145,0]=.005
    if change=='uncleared_endpoint':p[:,-1,0]=.008
    if change=='too_slow':p[:,2:100,0]=.0051
    if change=='new_obstacle':
        scene.centers=torch.cat((scene.centers,scene.centers+.04),1)
        # Put it directly across the withdrawal, not diagonally offset.
        scene.centers[:,1,1:]=0
        scene.axes=scene.axes.expand(-1,2,-1,-1).clone()
        scene.half=scene.half.expand(-1,2,-1).clone()
    assert not release_path_clear(model(),scene,scene,rows,p,q,a,length,.02).item()


def test_sparse_owners_keep_separate_initial_contact_allowances():
    p,q,a,length=release();scene=obstacle([0.,0.,0.])
    scene.centers=scene.centers.expand(8,-1,-1).clone()
    scene.axes=scene.axes.expand(8,-1,-1,-1).clone();scene.half=scene.half.expand(8,-1,-1).clone()
    result=release_path_clear(model(),scene,scene,torch.tensor([7,2]),
        p.expand(2,-1,-1),q.expand(2,-1,-1),a.expand(2,-1),length.expand(2),.02,
        allow_initial_contacts=torch.tensor([True,False]))
    assert result.tolist()==[True,False]


def test_another_finger_cannot_borrow_the_fixed_fingers_initial_contact():
    from gr00t.rl.auto_open.gripper_transit_geometry import GripperTransitGeometry
    p,q=poses(3);p[:,:,0]=.005
    scene=obstacle([0.,0.,0.]);scene.centers=torch.cat((scene.centers,scene.centers),1)
    scene.centers[:,1,0]=.105
    scene.axes=scene.axes.expand(-1,2,-1,-1).clone();scene.half=scene.half.expand(-1,2,-1).clone()
    # Open moving finger is away from the second box; closing creates a new pair.
    a=torch.tensor([[-torch.pi/3,-.5,0.]],dtype=p.dtype)
    geometry=GripperTransitGeometry(scene,torch.tensor([0]),model(),a)
    allowed=geometry.initial_contact_screen(p,q,torch.tensor([True]),(p[:,0],q[:,0],a[:,0]))
    assert allowed[0,0] and not allowed[0,-1]


def test_long_continuation_is_stored_without_truncation_or_accelerating_it():
    from types import SimpleNamespace as NS
    from gr00t.rl.auto_open.grasp_routes import retime_grasp_knots
    from gr00t.rl.auto_open.ee_release import reserve_release_capacity
    from gr00t.rl.robot_control.motion_targets import PaddedPathBank
    p,q=poses(2);p[:,-1,0]=.9
    initial=torch.zeros(1);opened=torch.full((1,),-1.)
    fixed=retime_grasp_knots(p,q,initial,opened,initial,dt=.02,capacity=512)
    full=retime_grasp_knots(p,q,initial,opened,initial,dt=.02,capacity=None)
    assert full[3].item()>512 and full[0].shape[1]==full[3].item()
    torch.testing.assert_close(full[0][:,:512],fixed[0],rtol=0,atol=0)
    torch.testing.assert_close(full[0][:,-1],p[:,-1].float().to(full[0]),rtol=0,atol=0)
    fsm=NS(release_restore_path=PaddedPathBank(8,512,'cpu'),release_restore_aperture_path=torch.rand(8,512))
    old=fsm.release_restore_path
    old.positions.uniform_();old.orientations.uniform_();old.length[:]=400;old.index[:]=123
    aperture=fsm.release_restore_aperture_path.clone()
    reserve_release_capacity(fsm,full[0].shape[1])
    torch.testing.assert_close(fsm.release_restore_path.positions[:,:512],old.positions)
    torch.testing.assert_close(fsm.release_restore_path.orientations[:,:512],old.orientations)
    torch.testing.assert_close(fsm.release_restore_path.index,old.index)
    torch.testing.assert_close(fsm.release_restore_path.length,old.length)
    torch.testing.assert_close(fsm.release_restore_aperture_path[:,:512],aperture)
    # Only the requested row is installed; the other seven stay on their paths.
    fsm.release_restore_path.install_tensor(torch.tensor([5]),full[0],full[1],full[3])
    assert fsm.release_restore_path.index.tolist()==[123,123,123,123,123,0,123,123]


def test_formal_expert_aperture_screen_inherits_panel_start_without_dagger_flags():
    from gr00t.rl.auto_open.ee_release import release_aperture_seed
    p,q=poses(9);p[:,:,0]=.005;p[:,3:,0]=torch.linspace(.006,.085,6)
    a=torch.zeros(1,9);rows=torch.tensor([0]);scene=obstacle([0.,0.,0.])
    _,found=release_aperture_seed(p,q,a,rows,model(),scene,scene,
        torch.zeros(1),torch.zeros(1),dict(low=a,high=a))
    assert found.item()


def test_formal_expert_batch_keeps_recontact_failure_local_to_its_row():
    p,q,a,length=release();scene=obstacle([0.,0.,0.])
    p=p.expand(2,-1,-1).clone();p[1,145,0]=.005
    result=release_path_clear(model(),scene,scene,torch.tensor([0,0]),
        p,q.expand(2,-1,-1),a.expand(2,-1),length.expand(2),.02)
    assert result.tolist()==[True,False]
