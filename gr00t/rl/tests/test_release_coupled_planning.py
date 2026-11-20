from types import SimpleNamespace
import torch
from gr00t.rl.auto_open.release_planning import release_path_clear
from gr00t.rl.auto_open.tensor_fsm import TensorDoorFSM
from gr00t.rl.robot_control.motion_targets import PaddedPathBank
from gr00t.rl.auto_open.pregrasp_routes import ReleasedHandleRouteGeometry


class Model:
    def boxes(self, angles):
        signs = angles.new_tensor([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])
        return signs[None,None].expand(len(angles),1,-1,-1)*.01


class Scene:
    def __init__(self, blocked=False):self.blocked=blocked
    def update(self, state):pass
    def clear_pairs(self, rows, corners, margin):
        clear = torch.ones(len(rows),dtype=torch.bool)
        if self.blocked:clear &= corners.mean((1,2))[:,2] < .1
        return clear[:,None,None],torch.ones(len(rows),1,dtype=torch.bool)


class Lever:
    def update(self, state):pass
    def gaps(self, rows, model, p, q, angle, **kwargs):
        gap = -angle-.6
        return gap,gap+.1,torch.zeros_like(p),torch.zeros_like(p)


def check(apertures, *, blocked=False, dt=.02):
    angles=torch.tensor([apertures],dtype=torch.float64)
    p=torch.zeros(1,len(apertures),3,dtype=torch.float64)
    if blocked:p[:,:,2]=torch.linspace(0,.3,len(apertures))
    q=torch.zeros(1,len(apertures),4,dtype=torch.float64);q[:,:,0]=1.
    planner=SimpleNamespace(joint_grasp_model=Model(),joint_grasp_scene=Scene(blocked),
        joint_grasp_lever=Lever(),pregrasp_environment=SimpleNamespace(dt=dt))
    return release_path_clear(planner,{},torch.tensor([0]),p,q,torch.tensor([len(apertures)]),angles)


def test_opening_geometry_departs_while_frozen_closed_geometry_cannot():
    assert check([-.2,-.6,-1.]).item()
    assert not check([-.2,-.2,-.2]).item()


def test_release_does_not_inherit_other_obstacles_or_allow_target_recontact():
    assert not check([-.2,-.6,-1.],blocked=True).item()
    assert not check([-.2,-1.,-.5,-1.]).item()
    assert not check([-.2,-.2,-1.],dt=1.).item()


def test_release_separation_uses_grasp_contact_band_but_endpoint_must_not_penetrate():
    # Fixed gap = -angle-.6. Tiny sign flips within the existing 0.5mm
    # grasp tolerance do not establish physical separation from the handle.
    assert check([-.5999,-.60001,-.59997,-.602]).item()
    # Once >0.5mm clear, entering the contact band again is still rejected.
    assert not check([-.5999,-.6006,-.59999,-.602]).item()
    # The contact band cannot hide a penetrating terminal pose or a timeout.
    assert not check([-.5999,-.6001,-.59999]).item()
    assert not check([-.5999,-.60001,-.59997,-.602],dt=1.).item()


def test_release_ee_and_aperture_share_sample_zero_and_clock():
    fsm=TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.Stage=SimpleNamespace(RELEASE_HANDLE=1)
    fsm.mask=lambda stage:torch.tensor([True])
    fsm._base_hold_command=lambda *args:None
    fsm.release_open_path=PaddedPathBank(1,3,'cpu')
    p=torch.zeros(1,3,3);q=torch.tensor([[[1.,0.,0.,0.]]]).expand(1,3,4)
    fsm.release_open_path.install_tensor(torch.tensor([0]),p,q,torch.tensor([3]))
    fsm.release_open_apertures=torch.tensor([[-.2,-.6,-1.]])
    fsm.arm_trajectory=lambda rows,path,buffers:path.current(rows,advance=True)
    commands=[]
    fsm.gripper_target=lambda rows,value,buffers:commands.append(value.clone())
    for _ in range(3):fsm.command_release_handle({},None)
    torch.testing.assert_close(torch.cat(commands),torch.tensor([-.2,-.6,-1.]))


def test_released_handle_route_keeps_scene_and_actual_target_clearance_and_row_identity():
    class Base:
        def __init__(self, rows):self.rows=rows
        def select(self, rows):return Base(self.rows[rows])
        def clearance(self, p, q, maximum_distance, mask):
            # An unrelated obstacle must remain limiting even with a clear lever.
            return p[...,0].clone()
    class Target:
        def gaps(self, rows, model, p, q, angles, **kwargs):
            # Verify selected environment IDs and measured open apertures survive
            # roadmap sub-selection and sparse collision queries.
            torch.testing.assert_close(rows,torch.tensor([17,5]))
            torch.testing.assert_close(angles,torch.tensor([-1.,-.8]))
            return p[:,1],p[:,2],p,p
    geometry=ReleasedHandleRouteGeometry(Base(torch.tensor([5,9,17])),Target(),None,
        torch.tensor([-.8,-.9,-1.])).select(torch.tensor([2,0]))
    p=torch.tensor([[[.008,.004,.006],[.010,-.002,.005]],
                    [[.001,.008,.009],[.009,.008,.007]]],dtype=torch.float64)
    mask=torch.tensor([[True,False],[False,True]])
    actual=geometry.clearance(p,torch.zeros(2,2,4),.02,mask)
    torch.testing.assert_close(actual,torch.tensor([[.004,.010],[.001,.007]],dtype=torch.float64))
    actual=geometry.clearance(p,torch.zeros(2,2,4),.02,~mask)
    torch.testing.assert_close(actual,torch.tensor([[.008,-.002],[.001,.009]],dtype=torch.float64))
