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


def test_planner_samples_full_joint_distribution_with_body_only_geometry_and_full_budget(monkeypatch):
    from gr00t.rl.auto_open import approach_planning as planning
    from gr00t.rl.auto_open import coupled_approach
    joints=torch.tensor([[.1,.2,.3,.4,.5,.6],[.6,.5,.4,.3,.2,.1]])
    class Checker:
        @classmethod
        def from_env(cls,env,state,obstacles):
            torch.testing.assert_close(state['dof_pos'],joints)
            env._shared_robot_collision_model=SimpleNamespace()
            checker=cls()
            checker.corners=torch.ones(2,2,8,3)*.1
            checker.corners[:,1]=10.
            checker.nonfoot=torch.ones(2,dtype=torch.bool)
            return checker
    monkeypatch.setattr(planning,'RobotPoseCollision',Checker)
    monkeypatch.setattr(planning,'approach_scene_collision',lambda env,**kwargs:None)
    monkeypatch.setattr(coupled_approach,'arm_mask',lambda model,env:torch.tensor([False,True]))
    monkeypatch.setattr(coupled_approach,'CoupledRouteAcceptance',
        lambda env,state,obstacles:SimpleNamespace(finish=lambda:(None,None,None,{})))
    def sample(checker,rows,start,sampler,*,max_attempts,max_route_attempts,route_acceptor,eligible):
        assert eligible is None
        assert max_attempts==50
        assert max_route_attempts==3
        assert checker.corners.shape==(2,1,8,3)
        torch.testing.assert_close(checker.margin, torch.tensor([.045, .045, .025]))
        assert (checker.radius<1).all()
        goals,record=sampler(rows,max_attempts-1)
        from gr00t.rl.auto_open.stance_sampling import JointStanceDistribution
        distribution=JointStanceDistribution(torch.tensor([1.,1.]),'push')
        values=record['ideal_coordinates']
        torch.testing.assert_close(goals[:,:2],values[:,:2])
        delta=torch.pi-goals[:,2]
        # Compare unit directions: a float32 pi round trip is ill-conditioned
        # in degrees near a zero-yaw candidate.
        expected=torch.deg2rad(values[:,2])
        torch.testing.assert_close(delta.sin(),expected.sin(),atol=1e-6,rtol=1e-6)
        torch.testing.assert_close(delta.cos(),expected.cos(),atol=1e-6,rtol=1e-6)
        indices=record['ideal_joint_candidate_index']
        torch.testing.assert_close(values,distribution.points[indices])
        assert (record['ideal_joint_candidate_rate'] >= .95-1e-7).all()
        valid=torch.tensor([True,False])
        record['sampling_attempts']=torch.full((2,),max_attempts)
        record['route_planning_attempts']=torch.full((2,),max_route_attempts)
        return goals,goals[:,None],valid,record
    monkeypatch.setattr(planning,'sample_pose_routes',sample)
    env=SimpleNamespace(arm_joint_ids=torch.arange(6),env_origins=torch.zeros(2,3))
    env.scene=SimpleNamespace(env_origins=env.env_origins)
    state={'root_states':torch.tensor([[0.,0.,.5,1.,0.,0.,0.]]*2),
           'dof_pos':joints.clone(),'ee_pos':torch.tensor([[.5,0.,.5]]*2)}
    _,_,valid,record,_=planning.plan_approach(env,state,torch.tensor([[1.,0.]]*2),
        torch.tensor([[1.,0.]]*2),torch.tensor([[0.,1.]]*2),torch.arange(2),
        standoff=torch.tensor([.85,.85],dtype=torch.float64),
        handle_center=torch.tensor([[0.,0.,1.]]*2),motion='push')
    assert valid.tolist()==[True,False]
    torch.testing.assert_close(state['dof_pos'],joints)
