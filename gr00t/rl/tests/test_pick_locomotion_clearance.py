"""Pick approach uses the shared physical distances, default legs and real mesh surfaces."""
from types import SimpleNamespace as NS
import pytest
import torch
from gr00t.rl.pick.collision import ArmCollisionSamples
from gr00t.rl.robot_control.triangle_collision import TriangleCollision
from gr00t.rl.robot_control.motion_math import _yaw_quat
from gr00t.rl.robot_control.kinematics import quaternion_xyzw_to_matrix
from gr00t.rl.robot_control.planning_geometry import _quat_rotate


class MeshView:
    def __init__(self,mesh,origins,present=None):
        self.geometries=[NS(_pose_collision=mesh)]
        self.scene_indices=torch.zeros(len(origins),device=origins.device,dtype=torch.long)
        self.origins=origins;self.orientations=None
        self.present=torch.ones(len(origins),device=origins.device,dtype=torch.bool) if present is None else present
    def select(self,rows):
        view=MeshView.__new__(MeshView)
        view.geometries=self.geometries;view.scene_indices=self.scene_indices[rows]
        view.origins=self.origins[rows];view.orientations=None;view.present=self.present[rows]
        return view


def arm_model(device):
    collision=ArmCollisionSamples.__new__(ArmCollisionSamples)
    corners=torch.tensor([[x,y,z]for x in(-.1,.1)for y in(-.1,.1)for z in(-.1,.1)],device=device,dtype=torch.float64)
    collision.parts=[(0,corners+corners.new_tensor([-.4,0,0])),(1,corners)]
    collision.gripper_part_start=1
    collision.link_transforms=lambda roots,joints:[(roots[:,:3],quaternion_xyzw_to_matrix(roots[:,[4,5,6,3]]))]*2
    return collision,corners


def mesh_plane(axis,value,device):
    other=[k for k in range(3)if k!=axis]
    vertices=torch.zeros(4,3,device=device,dtype=torch.float64)
    vertices[:,axis]=value
    vertices[:,other[0]]=vertices.new_tensor([-2,2,2,-2])
    vertices[:,other[1]]=vertices.new_tensor([-2,-2,2,2])
    return TriangleCollision(vertices,device,indices=[0,1,2,0,2,3])


@pytest.mark.parametrize('device',['cpu','cuda'])
@pytest.mark.parametrize('axis,gap,expected',[(0,.049,False),(0,.051,True),(1,.049,False),(1,.051,True),(2,.024,False),(2,.026,True)])
def test_arm_and_gripper_mesh_clearance_is_anisotropic_and_batch_invariant(device,axis,gap,expected):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    collision,corners=arm_model(device)
    q=_yaw_quat(corners.new_tensor([.37]))
    transformed=_quat_rotate(q[:,None],corners[None])[0]+corners.new_tensor([0,0,.5])
    plane=mesh_plane(axis,transformed[:,axis].max()+gap,device)
    origins=corners.new_tensor([[0,0,0],[2000,-1000,0]])
    geometry=MeshView(plane,origins)
    roots=corners.new_zeros(2,2,13);roots[...,3:7]=q;roots[...,:3]=origins[:,None]+corners.new_tensor([0,0,.5])
    joints=corners.new_zeros(2,2,6)
    result=collision.locomotion_clear(geometry,roots,joints)
    assert result.tolist()==[[expected,expected],[expected,expected]]
    order=torch.tensor([1,0],device=device)
    torch.testing.assert_close(collision.locomotion_clear(geometry.select(order),roots[order],joints[order]),result[order])


def test_absent_objects_and_unqueried_nan_poses_do_not_create_collisions():
    collision,corners=arm_model('cpu');plane=mesh_plane(0,.11,'cpu')
    geometry=MeshView(plane,corners.new_zeros(2,3),torch.tensor([False,True]))
    roots=corners.new_zeros(2,2,13);roots[...,3]=1;roots[...,2]=.5
    mask=torch.tensor([[True,False],[True,False]])
    roots[~mask]=torch.nan
    result=collision.locomotion_clear(geometry,roots,corners.new_zeros(2,2,6),query_mask=mask)
    assert result.tolist()==[[True,False],[False,False]]
    assert not collision.locomotion_clear(None,roots,corners.new_zeros(2,2,6),query_mask=mask&False).any()


def test_gripper_is_included_in_locomotion_clearance():
    collision,corners=arm_model('cpu');geometry=MeshView(mesh_plane(0,.14,'cpu'),corners.new_zeros(1,3))
    roots=corners.new_zeros(1,1,13);roots[...,3]=1;roots[...,2]=.5;joints=corners.new_zeros(1,1,6)
    assert not collision.locomotion_clear(geometry,roots,joints).any()
    collision.parts=collision.parts[:1];del collision._locomotion_corners
    assert collision.locomotion_clear(geometry,roots,joints).all()


def test_pick_body_routes_use_effective_default_legs_and_shared_clearance(monkeypatch):
    from gr00t.rl.tests.test_locomotion_geometry import model_env
    from gr00t.rl.pick import approach_collision as module
    from gr00t.rl.robot_control.pose_collision import locomotion_collision_margin, ROUTE_SAMPLING_RESOLUTION_M
    env,state=model_env();before=state['dof_pos'].clone();rows=torch.tensor([2,0]);seen=[]
    monkeypatch.setattr(module,'scene_collision',lambda *a:object())
    def checker(environment,predicted,obstacles,**kwargs):
        seen.append(predicted['dof_pos'].clone())
        return NS(corners=torch.zeros(3,1,8,3),obstacles=obstacles)
    monkeypatch.setattr(module.RobotPoseCollision,'from_env',checker)
    def routes(checker,*args,**kwargs):
        margin=checker.margin.clone();margin[:2]+=ROUTE_SAMPLING_RESOLUTION_M/2
        torch.testing.assert_close(margin,locomotion_collision_margin(margin))
        return None
    monkeypatch.setattr(module,'sample_pose_routes',routes)
    module.plan_pick_approach(env,state,NS(),torch.zeros(3),rows,torch.zeros(2,3),torch.zeros(3,2),
        torch.zeros(3,2),torch.zeros(3),torch.arange(3),torch.zeros(8,3))
    torch.testing.assert_close(seen[0][:,0],env.default_dof_pos[:,0])
    torch.testing.assert_close(seen[0][:,1:],before[:,1:])
    torch.testing.assert_close(state['dof_pos'],before)


def test_mounted_basket_is_checked_at_each_predicted_root_not_its_old_world_frame():
    collision,corners=arm_model('cpu');plane=mesh_plane(0,.14,'cpu')
    room=MeshView(mesh_plane(0,10.,'cpu'),corners.new_zeros(1,3))
    class BasketView:
        def __init__(self,owners=1):
            self.owners=owners;self.route_environment=room
        def select(self,rows):
            return BasketView(len(rows))
        def at_robot_roots(self,roots):
            result=MeshView(plane,roots.reshape(-1,13)[:,:3])
            result.route_environment=room
            return result
    roots=corners.new_zeros(1,2,13);roots[...,3]=1;roots[...,2]=.5;roots[0,1,0]=1.
    assert not collision.locomotion_clear(BasketView(),roots,corners.new_zeros(1,2,6)).any()


def test_gaze_departure_uses_the_anisotropic_certificate_without_an_old_two_cm_gate():
    from gr00t.rl.pick.gaze import _gaze_departure_checks
    p=torch.zeros(1,1,3,3);p[...,2]=1
    target=torch.zeros(1,3);active=torch.ones(1,1,3,dtype=torch.bool)
    times=torch.tensor([[0.,.5,1.]])
    # Start outside the new margin can depart, but the endpoint must satisfy it.
    assert _gaze_departure_checks(p,torch.tensor([[[-1.,1.,1.]]]),target,active,times,inherited=True).item()
    assert not _gaze_departure_checks(p,torch.tensor([[[1.,-1.,1.]]]),target,active,times,inherited=True).item()
    assert not _gaze_departure_checks(p,torch.tensor([[[-1.,-1.,-1.]]]),target,active,times,inherited=True).item()
    assert not _gaze_departure_checks(p,torch.tensor([[[-1.,1.,1.]]]),target,active,times,inherited=False).item()
