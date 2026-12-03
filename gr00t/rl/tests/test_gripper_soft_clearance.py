"""Soft proximity preserves volume coverage and retreat intent, not old SAT values."""
import numpy as np
import pytest
import torch
from scipy.spatial import ConvexHull,cKDTree
from types import SimpleNamespace
from gr00t.rl.auto_open.gripper_soft_clearance import _cover,CELL_SIZE_M,volume_cover
from gr00t.rl.auto_open.gripper_transit_geometry import GripperTransitGeometry
from gr00t.rl.robot_control.scene_collision import MeshSceneCollision
from gr00t.rl.robot_control.triangle_collision import TriangleCollision
from gr00t.rl.tests.test_gripper_transit_geometry import model,poses,obstacle

gpu=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')


def solid(points):
    hull=ConvexHull(points);tri=points[hull.simplices].copy()
    flip=(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])*hull.equations[:,:3]).sum(-1)<0
    tri[flip]=tri[flip][:,[0,2,1]]
    return tri


def cube(center,half):
    return np.asarray([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])*np.asarray(half)+center


def cuda_model():
    m=model()
    m.fixed_box_corners=m.fixed_box_corners.cuda();m.moving_box_corners=m.moving_box_corners.cuda();m.pivot=m.pivot.cuda()
    return m


def scene_mesh(triangles):
    mesh=TriangleCollision(triangles,'cuda')
    return MeshSceneCollision([mesh],torch.tensor([0],device='cuda'),torch.zeros(1,3,device='cuda'))


def test_hull_voxels_cover_vertices_edges_faces_and_interior_without_global_hull():
    points=np.array([[0.,0.,0.],[.025,.003,.001],[.002,.018,.003],[.004,.005,.021]])
    other=points+[.15,0,0]
    cover=_cover([torch.tensor(points),torch.tensor(other)],CELL_SIZE_M)
    radius=CELL_SIZE_M*np.sqrt(3)/2+1e-6
    rng=np.random.default_rng(271)
    samples=[]
    for part in (points,other):
        samples.append(part)
        for k in (2,3,4):
            ids=rng.integers(4,size=(200,k));weights=rng.uniform(size=(200,k));weights/=weights.sum(-1,keepdims=True)
            samples.append((part[ids]*weights[:,:,None]).sum(1))
    distance=cKDTree(cover).query(np.concatenate(samples))[0]
    assert distance.max()<=radius
    assert cKDTree(cover).query([.09,.005,.005])[0]>.03
    triangle=_cover([torch.tensor(points[:3])],CELL_SIZE_M)
    assert cKDTree(triangle).query(points[:3])[0].max()<=radius


@gpu
def test_soft_distance_is_conservative_monotonic_and_saturates_containment():
    m=cuda_model();scene=scene_mesh(solid(cube([0,0,0],[.02,.02,.02])))
    geometry=GripperTransitGeometry(scene,torch.tensor([0],device='cuda'),m,torch.zeros(1,1,device='cuda'))
    p,q=poses(7);p=p.cuda();q=q.cuda();p[0,:,0]=p.new_tensor([0.,.018,.025,.03,.04,.055,.08])
    gap=geometry.positive_clearance(p,q,.0301,None)
    true_distance=(p[0,:,0]-.025).clamp(0,.0301)
    assert gap[0,0]==0 and gap[0,1]==0
    assert (gap[0]<=true_distance+1e-6).all()
    assert (true_distance-gap[0]).max()<=2*volume_cover(m).radius+1e-6
    assert (gap[0,1:]>=gap[0,:-1]).all()
    assert gap[0,-1]>=.03
    # Reverse containment: target is entirely inside the original hand volume.
    tiny=scene_mesh(solid(cube([0,0,0],[.001,.001,.001])))
    inside=GripperTransitGeometry(tiny,torch.tensor([0],device='cuda'),m,torch.zeros(1,1,device='cuda'))
    assert inside.positive_clearance(p[:,:1],q[:,:1],.0301,None).item()==0


@gpu
def test_separate_original_hand_parts_and_mesh_solids_keep_their_cavities():
    m=cuda_model();m.fixed_box_corners=torch.cat([m.fixed_box_corners-.1,m.fixed_box_corners+.1],0)
    m.moving_box_corners=m.moving_box_corners+.5
    scene=scene_mesh(solid(cube([0,0,0],[.008,.008,.008])))
    geometry=GripperTransitGeometry(scene,torch.tensor([0],device='cuda'),m,torch.zeros(1,1,device='cuda'))
    p,q=poses(1);p=p.cuda();q=q.cuda()
    assert geometry.positive_clearance(p,q,.0301,None).item()>=.03
    m=cuda_model();m.moving_box_corners=m.moving_box_corners+.5
    target=scene_mesh(np.concatenate([solid(cube([x,0,0],[.02,.02,.02])) for x in (-.1,.1)]))
    geometry=GripperTransitGeometry(target,torch.tensor([0],device='cuda'),m,torch.zeros(1,1,device='cuda'))
    assert geometry.positive_clearance(p,q,.0301,None).item()>=.03


@gpu
def test_batched_owners_apertures_mesh_frames_masks_and_cache_survive_chunking(monkeypatch):
    import gr00t.rl.auto_open.gripper_soft_clearance as soft
    monkeypatch.setattr(soft,'POSE_BATCH_SIZE',2)
    from gr00t.rl.robot_control.planning_geometry import _quat_rotate
    m=cuda_model();mesh=TriangleCollision(solid(cube([0,0,0],[.02,.02,.02])),'cuda')
    origins=torch.tensor([[1000.,2000.,3.],[-700.,500.,2.]],device='cuda',dtype=torch.float64)
    rotations=torch.tensor([[1.,0,0,0],[.923879532511,0,0,.382683432365]],device='cuda',dtype=torch.float64)
    mesh2=TriangleCollision(solid(cube([.01,0,0],[.02,.02,.02])),'cuda')
    scene=MeshSceneCollision([mesh,mesh2],torch.tensor([0,1],device='cuda'),origins,rotations)
    rows=torch.tensor([1,0,1],device='cuda');angles=torch.tensor([[-1.,-.5,0.],[-.7,-.2,0.],[-.3,-.1,0.]],device='cuda')
    geometry=GripperTransitGeometry(scene,rows,m,angles)
    local=torch.tensor([[[0.,0.,0.],[.035,0.,0.],[.08,0.,0.]]],device='cuda',dtype=torch.float64).expand(3,-1,-1)
    p=origins[rows,None]+_quat_rotate(rotations[rows,None],local);q=rotations[rows,None].expand(-1,3,-1)
    mask=torch.tensor([[True,False,True],[False,True,True],[True,True,False]],device='cuda')
    batch=geometry.positive_clearance(p,q,.0301,mask)
    for i in range(3):
        single=geometry.select(torch.tensor([i],device='cuda')).positive_clearance(p[i:i+1],q[i:i+1],.0301,mask[i:i+1])
        torch.testing.assert_close(batch[i:i+1],single,atol=1e-7,rtol=0)
    assert batch[1,1]>batch[2,1]+.001
    assert torch.all(batch[~mask]==.0301)
    assert volume_cover(m) is volume_cover(m)
    p=p.clone();p[0,0]=float('nan')
    assert geometry.positive_clearance(p,q,.0301,mask)[0,0]==0
    assert geometry.positive_clearance(p[:0],q[:0],.0301,mask[:0]).shape==(0,3)


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_custom_predicates_keep_the_signed_clearance_fallback(device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA required')
    m=cuda_model() if device=='cuda' else model();box=obstacle([.1,0.,0.])
    box.centers=box.centers.to(device);box.axes=box.axes.to(device);box.half=box.half.to(device)
    custom=SimpleNamespace(clear_convex_pairs=lambda rows,vertices,spec,margin:(
        spec.box_pairs(vertices,box.centers[rows],box.axes[rows],box.half[rows],margin,affine_topology=True),torch.isfinite(vertices).all((-1,-2))))
    geometry=GripperTransitGeometry(custom,torch.tensor([0],device=device),m,torch.tensor([[-1.,-.5,0.]],device=device))
    p,q=poses(3);p=p.to(device);q=q.to(device)
    torch.testing.assert_close(geometry.positive_clearance(p,q,.0301,None),geometry.clearance(p,q,.0301,None).clamp_min(0),atol=0,rtol=0)


@gpu
def test_original_and_accelerated_handle_cost_choose_same_clear_detour(monkeypatch):
    from gr00t.rl.robot_control import ee_planning,pose_planning
    m=cuda_model()
    cube=np.array([[x,y,z] for x in (-.008,.008) for y in (-.008,.008) for z in (-.008,.008)])
    mesh=TriangleCollision(solid(cube),'cuda')
    scene=MeshSceneCollision([mesh],torch.tensor([0],device='cuda'),torch.zeros(1,3,device='cuda'))
    handle=GripperTransitGeometry(scene,torch.tensor([0],device='cuda'),m,torch.zeros(1,1,device='cuda'))
    monkeypatch.setattr(ee_planning,'check_edges',lambda state,p0,*args,**kwargs:torch.ones(len(p0),device='cuda',dtype=torch.bool))
    def inverse(p,q,*args,**kwargs):
        return SimpleNamespace(arm_joint_positions=p.new_zeros((*p.shape[:2],6)),position_error=torch.zeros_like(p),orientation_error=torch.zeros_like(p))
    monkeypatch.setattr(pose_planning,'solve_pose_grid',inverse)
    class HardGeometry:
        def select(self,rows):return self
        def gripper_clearance(self,geometry,p,q,**kwargs):return p.new_full(p.shape[:2],.1)
    hard=HardGeometry()
    q=torch.tensor([[1.,0,0,0]],device='cuda',dtype=torch.float64)
    state=dict(ee_pos=torch.tensor([[-.15,0,0]],device='cuda',dtype=torch.float64),ee_orn=q,root_states=q.new_zeros(1,13),arm_joint_positions=q.new_zeros(1,6))
    end=torch.tensor([[.15,0,0]],device='cuda',dtype=torch.float64)
    def nodes(*args):
        p=q.new_tensor([[[-.1,.08,0.],[0.,.08,0.],[.1,.08,0.],[-.1,.12,0.],[0.,.12,0.],[.1,.12,0.],[-.05,.1,0.],[.05,.1,0.]]])
        return p,q[:,None].expand(-1,8,-1)
    routes=[]
    for method in ('clearance','positive_clearance'):
        def cost(owners,p,q,active):
            gap=getattr(handle.select(owners),method)(p,q,.0301,active)
            return 8*((.03-gap.clamp_min(0)).clamp_min(0)/.03).square()
        route=ee_planning.plan_ee_path(state,end,q,q.new_tensor([[-3.,3.]]).expand(6,-1),hard,hard,node_sampler=nodes,node_refiner=None,clearance_cost=cost)
        assert route[3].all()
        assert route[2][0]>2 and route[0][0,:,1].max()>=.07999
        routes.append(route)
    for route in routes:
        torch.testing.assert_close(route[0][0,0],state['ee_pos'][0])
        torch.testing.assert_close(route[0][0,route[2][0]-1],end[0])


@gpu
def test_gpu_closure_ranking_still_prefers_withdrawal_before_closing():
    from gr00t.rl.auto_open.gripper_transit_geometry import select_stow_closure
    from gr00t.rl.robot_control.planning_geometry import _quat_rotate
    m=cuda_model();angle=torch.tensor([-.55],device='cuda',dtype=torch.float64)
    center=_quat_rotate(m.moving_pose(angle),torch.tensor([[.1,0.,0.]],device='cuda',dtype=torch.float64))[0]
    center[1]=.045
    from gr00t.rl.robot_control.scene_collision import BoxSceneCollision
    scene=BoxSceneCollision(center[None,None],torch.eye(3,device='cuda',dtype=torch.float64)[None,None],torch.full((1,1,3),.001,device='cuda',dtype=torch.float64))
    scene.update=lambda state:None
    p,q=poses(101);p=p.cuda();q=q.cuda();p[0,:,1]=torch.linspace(0,.2,101,device='cuda')
    rows=torch.tensor([0],device='cuda');lengths=torch.tensor([101],device='cuda')
    state=dict(ee_pos=p[:,0],ee_orn=q[:,0],gripper_position=torch.tensor([[-1.]],device='cuda'),gripper_command=torch.tensor([[-1.]],device='cuda'))
    planner=SimpleNamespace(planning_environment=SimpleNamespace(dt=.02),retract_scene=scene,joint_grasp_model=m,
        _retract_handle_geometry=lambda state,rr,aa:GripperTransitGeometry(scene,rr,m,aa),
        _retract_soft_region=lambda state,rr:SimpleNamespace(
            penalty=lambda p,q,a:torch.zeros_like(a)))
    fsm=SimpleNamespace(q_open=torch.tensor([-1.],device='cuda'),q_closed=torch.zeros(1,device='cuda'),stage=torch.tensor([1],device='cuda'),Stage=SimpleNamespace(STOW_ARM_AFTER_PULL=2,STOW_ARM_AFTER_PUSH=3))
    okay,delay,checks=select_stow_closure(planner,fsm,state,rows,p,q,lengths)
    assert okay.item() and checks['simultaneous_clear'].item() and checks['delayed_clear'].item()
    assert checks['simultaneous_soft_cost'].item()>checks['delayed_soft_cost'].item()
    assert delay.item()==101
