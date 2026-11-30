"""Approach geometry and joint-distribution target contracts."""
from types import SimpleNamespace
import torch
import pytest





def test_control_speed_uses_cartesian_environment_and_joint_indices():
    from gr00t.rl.auto_open.tensor_fsm import TensorDoorFSM
    fsm=TensorDoorFSM.__new__(TensorDoorFSM)
    state={'dof_pos':torch.zeros(100,19)}
    rows=torch.arange(0,90,5);joints=torch.tensor([1,3,5,7,9,11])
    assert fsm.control_joint_speed(state,rows,joints).shape==(18,6)
    fsm.control_joint_velocity=torch.arange(1900.).reshape(100,19).neg()
    torch.testing.assert_close(fsm.control_joint_speed(state,rows,joints),
        torch.stack([fsm.control_joint_velocity[row,joints].abs() for row in rows]))
    assert fsm.control_joint_speed(state,rows,2).shape==(18,)



@pytest.mark.parametrize('panel_shape',['cube','mesh'])
@pytest.mark.parametrize('provider',['doorman','vlnverse'])
def test_approach_ignores_panel_but_checks_frame_handle_and_wall(panel_shape,provider):
    from pxr import Usd, UsdGeom, UsdPhysics, Gf
    from gr00t.rl.auto_open.approach_planning import approach_scene_collision
    from gr00t.rl.robot_control.scene_collision import authored_subtree_collision
    stage=Usd.Stage.CreateInMemory()
    root=UsdGeom.Xform.Define(stage,'/World/envs/env_0/door').GetPrim()
    panel=UsdGeom.Xform.Define(stage,str(root.GetPath())+'/door_panel').GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(panel)
    path=str(panel.GetPath())+'/collision'
    if panel_shape=='cube':
        leaf=UsdGeom.Cube.Define(stage,path)
        leaf.CreateSizeAttr(.2)
    else:
        leaf=UsdGeom.Mesh.Define(stage,path)
        leaf.CreatePointsAttr([(-.1,-.1,0.),(.1,-.1,0.),(.1,.1,0.),(-.1,.1,0.)])
        leaf.CreateFaceVertexCountsAttr([4]);leaf.CreateFaceVertexIndicesAttr([0,1,2,3])
    UsdPhysics.CollisionAPI.Apply(leaf.GetPrim())
    for name,x in [('frame',1.),('wall',2.)]:
        shape=UsdGeom.Cube.Define(stage,str(root.GetPath())+'/'+name)
        shape.CreateSizeAttr(.2);shape.AddTranslateOp().Set(Gf.Vec3d(x,0.,0.))
        UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
    # A separately articulated handle is retained, even beneath the panel path.
    handle=UsdGeom.Cube.Define(stage,str(panel.GetPath())+'/handle')
    handle.CreateSizeAttr(.2);handle.AddTranslateOp().Set(Gf.Vec3d(3.,0.,0.))
    UsdPhysics.RigidBodyAPI.Apply(handle.GetPrim());UsdPhysics.CollisionAPI.Apply(handle.GetPrim())
    env=SimpleNamespace(sim=SimpleNamespace(stage=stage),door=SimpleNamespace(),
        num_envs=1,scene=SimpleNamespace(env_origins=torch.zeros(1,3)))
    if provider=='vlnverse':env.vlnverse_doorways=[{}]
    query=approach_scene_collision(env)
    shape=torch.tensor([[x,y,z] for x in (-.04,.04) for y in (-.04,.04) for z in (-.04,.04)])
    corners=torch.stack([shape+torch.tensor([x,0.,0.]) for x in (0.,1.,2.,3.)])[None]
    assert query.clear(torch.tensor([0]),corners,torch.zeros(3)).tolist()==[[True,False,False,False]]
    # Other callers and the authored collision attributes still include the panel.
    full=authored_subtree_collision(stage,[root],torch.zeros(1,3))
    assert full.clear(torch.tensor([0]),corners,torch.zeros(3)).tolist()==[[False,False,False,False]]
    assert UsdPhysics.CollisionAPI(leaf.GetPrim()).GetCollisionEnabledAttr().Get()


def test_sampler_has_only_real_generated_goals_and_preserves_ineligible_rows():
    from gr00t.rl.auto_open.approach_planning import sample_approach_goals
    from gr00t.rl.auto_open.stance_sampling import JointStanceDistribution
    roots=torch.zeros(2,13);roots[:,3]=1
    state={'root_states':roots}
    distribution=JointStanceDistribution(torch.tensor([1.,1.]),'push')
    goals,metadata=sample_approach_goals(state,torch.tensor([[0.,0.,1.]]*2),
        torch.tensor([[1.,0.]]*2),torch.tensor([[0.,1.]]*2),torch.arange(2),distribution,
        torch.tensor([True,False]))
    assert goals.shape==(2,50,3)
    assert metadata['candidate_generated'][0].all()
    assert not metadata['candidate_generated'][1].any()
    assert goals[0].isfinite().all() and goals[1].isnan().all()
    torch.testing.assert_close(goals,metadata['requested_pose'],equal_nan=True)
    assert (metadata['ideal_joint_candidate_rate'][0]>=.95-1e-7).all()


def test_authored_mesh_pool_reuses_only_roundoff_equivalent_snapshots():
    from pxr import Usd, UsdGeom, UsdPhysics
    from gr00t.rl.robot_control.scene_collision import authored_subtree_collision
    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, '/Door').GetPrim()
    mesh = UsdGeom.Mesh.Define(stage, '/Door/frame')
    points = [(0.,0.,0.),(1.,0.,0.),(0.,1.,0.)]
    mesh.CreatePointsAttr(points);mesh.CreateFaceVertexCountsAttr([3]);mesh.CreateFaceVertexIndicesAttr([0,1,2])
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    cache = {}
    first = authored_subtree_collision(stage,[root],torch.zeros(1,3),mesh_cache=cache)
    mesh.GetPointsAttr().Set([(x+1.e-9,y,z) for x,y,z in points])
    second = authored_subtree_collision(stage,[root],torch.zeros(1,3),mesh_cache=cache)
    assert len(cache) == 1
    corners = torch.tensor([[x,y,z] for x in (-.05,.05) for y in (-.05,.05) for z in (-.05,.05)])
    corners = torch.stack([corners+torch.tensor([x,.2,0.]) for x in (.2,2.)])[None]
    assert torch.equal(first.clear(torch.tensor([0]),corners,0.),second.clear(torch.tensor([0]),corners,0.))
    # A real geometric change must allocate a different immutable mesh.
    mesh.GetPointsAttr().Set([(x+2.e-6,y,z) for x,y,z in points])
    authored_subtree_collision(stage,[root],torch.zeros(1,3),mesh_cache=cache)
    assert len(cache) == 2
