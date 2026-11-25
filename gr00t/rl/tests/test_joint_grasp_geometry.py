"""Geometric regressions for coupled EE/aperture preplanning."""
import torch
from dataclasses import dataclass


@dataclass
class PoseResult:
    command_position_world: torch.Tensor
    command_orientation_world_wxyz: torch.Tensor
    position_error: torch.Tensor
    orientation_error: torch.Tensor
    arm_joint_positions: torch.Tensor = None

    def __post_init__(self):
        if self.arm_joint_positions is None:
            self.arm_joint_positions=self.command_position_world.new_zeros((len(self.command_position_world),6))
import pytest
from types import SimpleNamespace

from gr00t.rl.auto_open.joint_grasp import MeshDistance,GripperContactModel,plan_joint_grasp

pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason='passive BVH uses CUDA')


def test_signed_distance_distinguishes_interior():
    from scipy.spatial import ConvexHull
    import numpy as np
    vertices=np.array([[x,y,z] for x in (-.01,.01) for y in (-.01,.01) for z in (-.01,.01)])
    hull=ConvexHull(vertices);triangles=[]
    for face,plane in zip(hull.simplices,hull.equations):
        tri=vertices[face]
        if np.dot(np.cross(tri[1]-tri[0],tri[2]-tri[0]),plane[:3])<0:tri=tri[[0,2,1]]
        triangles.append(tri)
    model=MeshDistance(np.array(triangles),'cuda')
    gap,_=model.query(torch.tensor([[0.,0.,0.],[.025,0.,0.]],device='cuda'))
    assert gap[0]<-.0099
    assert abs(float(gap[1])-.015)<1e-6


def test_coupled_path_and_environment_rejection(monkeypatch):
    from gr00t.rl.robot_control.scene_collision import BoxSceneCollision
    import gr00t.rl.robot_control.pose_planning as shared
    model=robot_model()
    from gr00t.rl.tests.joint_grasp_test_support import install_endpoint_bank
    install_endpoint_bank(monkeypatch,torch.tensor([[[.70,0.,.9],[.69,0.,.9]]],device='cuda',dtype=torch.float64))
    def exact(p,q,**kwargs):
        return PoseResult(command_position_world=p,command_orientation_world_wxyz=q,
                               position_error=torch.zeros_like(p),orientation_error=torch.zeros_like(p))
    monkeypatch.setattr(shared,'solve_pose_targets',exact)
    dtype=torch.float64;dev='cuda'
    scene=BoxSceneCollision(torch.tensor([[[.85,0.,.9]]],device=dev,dtype=dtype),torch.eye(3,device=dev,dtype=dtype)[None,None],torch.tensor([[[.025,.5,1.]]],device=dev,dtype=dtype))
    # This endpoint-bank fixture substitutes legacy box queries for the real
    # original-mesh adapter. Adapt that fixture's xyz margin API to the scalar
    # uniform margin used by the production EE caller.
    box_pairs=scene.clear_pairs
    scene.clear_pairs=lambda rows,corners,margin:box_pairs(
        rows,corners,torch.as_tensor(margin,device=corners.device,dtype=corners.dtype).expand(3))
    state=dict(ee_pos=torch.tensor([[.35,0.,.9]],device=dev,dtype=dtype),ee_orn=torch.tensor([[1.,0.,0.,0.]],device=dev,dtype=dtype),root_states=torch.tensor([[0.,0.,.5,1.,0.,0.,0.,0.,0.,0.,0.,0.,0.]],device=dev,dtype=dtype),dof_pos=torch.zeros((1,6),device=dev,dtype=dtype),gripper_position=torch.tensor([[-1.04719755]],device=dev,dtype=dtype))
    state.update(ee_goal_cart_world=state['ee_pos'].clone(),ee_goal_orn_quat_world=state['ee_orn'].clone(),gripper_command=state['gripper_position'].clone())
    options=dict(state=state,rows=torch.tensor([0],device=dev),model=model,scene=scene,center=torch.tensor([[.76,0.,.9]],device=dev,dtype=dtype),axis=torch.tensor([[0.,1.,0.]],device=dev,dtype=dtype),radius=torch.tensor([.012],device=dev,dtype=dtype),half=torch.tensor([.08],device=dev,dtype=dtype),q_open=torch.tensor([-1.04719755],device=dev,dtype=dtype),q_closed=torch.tensor([0.],device=dev,dtype=dtype),end_orientation=state['ee_orn'],joint_ids=torch.arange(6,device=dev),joint_limits=torch.tensor([[-3,3]]*6,device=dev,dtype=dtype),capacity=512,panel_body_index=0,door_normal=state['ee_pos'].new_tensor([-1.,0.,0.]).expand(len(state['ee_pos']),3))
    result=plan_joint_grasp(**options)
    assert result.valid[0], {k:v.tolist() for k,v in result.diagnostics.items()}
    length=int(result.lengths[0])
    closing=torch.diff(result.apertures[0,:length])>1e-6
    moving=torch.linalg.vector_norm(torch.diff(result.positions[0,:length],dim=0),dim=-1)>1e-6
    # A long open approach may occupy more than half the references. Require
    # actual simultaneous EE motion/closure, independent of its path index.
    assert (closing&moving).any()
    scene.half[:]=1.
    impossible=plan_joint_grasp(**options)
    assert not impossible.valid.any()


def robot_model():
    from pxr import Usd,UsdGeom,Gf
    from gr00t.rl.robot_control.geometry import _read_collider_points
    from gr00t.rl.utils.b2z1_asset import ROBOT_USD
    stage=Usd.Stage.Open(str(ROBOT_USD))
    names=('link06','gripperMover','gripper_link')
    bodies={p.GetName():p for p in stage.Traverse() if p.GetName() in names}
    def pose(prim):
        matrix=UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        q=Gf.Transform(matrix).GetRotation().GetQuat()
        return [*matrix.ExtractTranslation(),q.GetReal(),*q.GetImaginary()]
    poses=torch.tensor([[pose(bodies[k]) for k in names]],device='cuda',dtype=torch.float64)
    geometry=dict(fixed_finger=_read_collider_points(stage,bodies['link06'],('fixed_convex_023','fixed_convex_024')),moving_finger=_read_collider_points(stage,bodies['gripperMover'],('moving_convex_000',)))
    state=dict(ee_pos=poses[:,2,:3],ee_orn=poses[:,2,3:7],robot_body_state_w=poses,gripper_position=torch.zeros((1,1),device='cuda'))
    return GripperContactModel.from_state(state,geometry,dict(fixed_body_idx=0,moving_body_idx=1,tcp_body_idx=2))
