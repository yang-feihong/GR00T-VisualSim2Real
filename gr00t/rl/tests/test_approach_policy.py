"""Approach preserves the initial arm posture and plans only the base."""
from types import SimpleNamespace
import torch
import pytest

def test_actual_base_lateral_limits_survive_large_heading_compensation():
    from gr00t.rl.auto_open.control import approach_targets_gpu
    count=128
    roots=torch.tensor([[1.,0.,.5,0.,0.,0.,1.]]).expand(count,-1)
    state={'root_states':roots,'ee_pos':torch.tensor([[.8,0.,1.]]).expand(count,-1)}
    grasp=torch.zeros(count,2);normal=torch.tensor([[1.,0.]]).expand(count,-1)
    seeds=torch.arange(count);bounds=torch.tensor([[.03,.03,.1745]]).expand(count,-1)
    standoff=torch.full((count,),.85)
    corners=torch.tensor([[x,y,z] for x in (-.5,.5) for y in (-.2,.2) for z in (0.,.8)]).expand(count,1,-1,-1)
    for side in (-1.,1.):
        hinge=torch.tensor([[0.,side]]).expand(count,-1)
        xy,_,_,_=approach_targets_gpu(state,grasp+standoff[:,None]*normal,normal,seeds,
            bounds,hinge_xy=hinge)
        assert ((xy[:,1]*side>=-.030001)&(xy[:,1]*side<=.200001)).all()


@pytest.mark.parametrize('count',[1,100])
def test_approach_holds_initial_arm_while_base_route_advances(count):
    from gr00t.rl.auto_open.tensor_fsm import TensorDoorFSM
    from gr00t.rl.robot_control.base_trajectory import BasePoseTrajectory
    from gr00t.rl.scripts.doorman_auto_open import Stage
    fsm=TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.Stage,fsm.device,fsm.dt=Stage,'cpu',.02
    fsm.mask=lambda stage: torch.ones(count,dtype=torch.bool)
    arm_ids=torch.tensor([1,3,5,7,9,11])
    from gr00t.rl.robot_control.scene_collision import BoxSceneCollision
    obstacles=BoxSceneCollision(torch.tensor([[[10.,10.,.5]]]).expand(count,-1,-1),
        torch.eye(3).expand(count,1,3,3),torch.tensor([[[.1,.1,.1]]]).expand(count,-1,-1))
    model=SimpleNamespace(half=torch.tensor([[.1,.1,.1]]),nonfoot=torch.tensor([True]),
        local_boxes=lambda q:(torch.zeros(len(q),1,3),torch.eye(3).expand(len(q),1,3,3)))
    fsm.env=SimpleNamespace(arm_joint_ids=arm_ids,_shared_robot_collision_model=model,
        approach_collision_prediction=SimpleNamespace(obstacles=obstacles))
    fsm.initial_arm_joint_target=torch.zeros(count,6)
    fsm.default_ee_goal_local=torch.zeros(count,3)
    fsm.initial_ee_orientation=torch.zeros(count,3)
    fsm.q_closed=torch.zeros(count)
    fsm.station_xy=torch.tensor([[1.,0.]]).expand(count,-1).clone()
    fsm.station_yaw=torch.zeros(count)
    fsm.door_normal=torch.tensor([[1.,0.,0.]]).expand(count,-1)
    fsm.approach_trajectory=BasePoseTrajectory(count,'cpu')
    fsm.approach_trajectory.install(torch.arange(count),torch.zeros(count,3),
        torch.tensor([[[1.,0.,0.]]]).expand(count,-1,-1),.02)
    fsm.approach_trajectory_initialized=torch.ones(count,dtype=torch.bool)
    fsm.pending_station_distance=fsm.pending_yaw_error=torch.zeros(count)
    state={'dof_pos':torch.zeros(count,19),'root_states':torch.tensor([[0.,0.,.5,1.,0.,0.,0.]]).expand(count,-1)}
    fsm.control_joint_velocity=torch.zeros(count,19)
    observed={}
    def track(state,rows,xy,yaw,*args,**kwargs):
        observed['xy']=xy.clone();observed['enabled']=kwargs['arrival_enabled'].clone()
        return torch.zeros(len(rows),3),torch.zeros(len(rows)),torch.zeros(len(rows))
    fsm._track_station=track
    fsm.arm_joint_target=lambda rows,target,*args,**kwargs: observed.update(arm=target.clone())
    fsm.gripper_target=lambda *args: None
    # Even when measured joints drift, Approach never commands a new posture.
    fsm.initial_arm_joint_target[:] = .25
    for _ in range(20):
        state['dof_pos'] += .01
        fsm.command_approach_handle(state,None)
        torch.testing.assert_close(observed['arm'],fsm.initial_arm_joint_target)
    assert (fsm.approach_trajectory.index == 20).all()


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


def test_planner_keeps_current_joints_and_uses_full_target_budget(monkeypatch):
    from gr00t.rl.auto_open import approach_planning as planning
    joints=torch.tensor([[.1,.2,.3,.4,.5,.6],[.6,.5,.4,.3,.2,.1]])
    class Checker:
        @classmethod
        def from_env(cls,env,state,obstacles):
            torch.testing.assert_close(state['dof_pos'],joints)
            return cls()
    monkeypatch.setattr(planning,'RobotPoseCollision',Checker)
    monkeypatch.setattr(planning,'approach_scene_collision',lambda env:None)
    def sample(checker,rows,start,sampler,*,max_attempts):
        assert max_attempts==50
        goals,record=sampler(rows,49)
        valid=torch.tensor([True,False])
        return goals,goals[:,None],valid,record
    monkeypatch.setattr(planning,'sample_pose_routes',sample)
    env=SimpleNamespace(arm_joint_ids=torch.arange(6))
    state={'root_states':torch.tensor([[0.,0.,.5,1.,0.,0.,0.]]*2),
           'dof_pos':joints.clone(),'ee_pos':torch.tensor([[.5,0.,.5]]*2)}
    _,_,valid,record=planning.plan_approach(env,state,torch.tensor([[1.,0.]]*2),
        torch.tensor([[1.,0.]]*2),torch.zeros(2,2),torch.arange(2),torch.zeros(2,3),
        standoff=torch.tensor([.85,.85],dtype=torch.float64))
    assert valid.tolist()==[True,False]
    torch.testing.assert_close(state['dof_pos'],joints)
