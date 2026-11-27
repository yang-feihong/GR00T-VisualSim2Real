import math, torch
from gr00t.rl.auto_open.pull_insert_planning import horizontal_orientation
from gr00t.rl.auto_open.pull_pry_planning import coupled_tip_pose,yaw_rotate_quaternion
from gr00t.rl.auto_open.pull_entry_gpu import quat_rotate,_yaw_rotate

def test_tip_locked_under_varying_yaw():
    q=horizontal_orientation(torch.linspace(-2.,2.,41),torch.ones(41));tip=torch.tensor([.101,.015,-.02]).expand(41,-1);h=torch.zeros(41,3);c=torch.tensor([.5,0.,1.]).expand(41,-1);d=torch.linspace(0,1,41)
    p=coupled_tip_pose(c,tip,h,d,q)
    torch.testing.assert_close(p+quat_rotate(q,tip),h+_yaw_rotate(d,c-h))
    assert quat_rotate(q,torch.tensor([1.,0.,0.]).expand(41,-1))[:,2].abs().max()<1e-6


def test_pry_contact_history_uses_supplied_time_and_never_renews_pairs():
    from gr00t.rl.auto_open.pull_pry_planning import PanelArcDeparture
    class Scene:
        new_pair=False
        def clear_pairs_at_panel_angle(self,rows,corners,margin,hinge,delta,panel):
            first=(delta>=.1)&(delta<=.3)
            second=torch.ones_like(first) if not self.new_pair else ~((delta>.03)&(delta<.07))
            return torch.stack((first,second),-1)[:,None],torch.ones((len(rows),1),dtype=torch.bool)
    scene=Scene();corners=torch.zeros(1,1,8,3,dtype=torch.float64)
    def query(delta,times):
        n=len(delta);margin=torch.zeros(3,dtype=corners.dtype)
        history=PanelArcDeparture(scene,torch.tensor([0]),corners,margin,n,torch.zeros(1,3),0)
        history.observe_at(torch.zeros(n,dtype=torch.long),torch.arange(n),corners.expand(n,-1,-1,-1),margin,
            torch.tensor(delta),torch.tensor(times),.02)
        return history.sample_acceptance(torch.tensor([n]),.02,sample_times_s=torch.tensor([times]))
    assert query([0.,.05,.15,.35,.2],[0.,.5,.6,.8,.9]).tolist()==[[True,True,True,False,True]]
    assert query([0.,.05,.05,.15],[0.,.9,1.,1.1]).tolist()==[[True,True,False,True]]
    scene.new_pair=True
    assert query([0.,.05,.15],[0.,.2,.3]).tolist()==[[True,False,True]]


def test_pry_reference_clock_is_independent_of_geometry_subdivision_count():
    from gr00t.rl.auto_open.pull_pry_planning import arc_reference_clock
    for n in (2,21):
        p=torch.zeros(1,n,3,dtype=torch.float64);p[0,:,0]=torch.linspace(0,.02,n)
        q=torch.tensor([1.,0.,0.,0.],dtype=p.dtype).expand(1,n,4)
        delta=torch.linspace(0,.1,n,dtype=p.dtype)[None]
        clock=arc_reference_clock(delta,torch.tensor([.2]))
        torch.testing.assert_close(clock[0,-1],clock.new_tensor(.5),atol=1e-7,rtol=1e-7)


def test_pry_publishes_fixed_speed_despite_stalled_or_reversing_measured_door():
    from types import SimpleNamespace
    from gr00t.rl.auto_open.tensor_fsm import TensorDoorFSM
    from gr00t.rl.robot_control.motion_targets import PaddedPathBank
    dtype=torch.float64
    start=torch.tensor([.2,.25,.3],dtype=dtype)
    goal=torch.tensor([70.,45.,85.],dtype=dtype)*math.pi/180
    speed=torch.full((3,),10.,dtype=dtype)*math.pi/180
    bank=PaddedPathBank(3,181,'cpu')
    bank.length[:]=torch.tensor([181,91,181])
    fraction=torch.linspace(0,1,181,dtype=dtype)[None]
    bank.positions[:,:,0]=fraction.float()
    bank.positions[:,:,1]=torch.arange(3)[:,None]
    bank.orientations[:,:,0]=1.
    command=start.clone();published=[]
    fsm=SimpleNamespace(pull_door=True,Stage=SimpleNamespace(PRY_DOOR_OPEN=1),dt=.02,
        mask=lambda _:torch.tensor([True,True,True]),_base_hold_command=lambda *a:None,
        arm_pose_target=lambda rows,p,q,b:published.append(p.clone()),gripper_target=lambda *a:None,
        hinge_idx=0,pry_command_angular_speed=speed,
        push_target_angular_speed=torch.full((3,), math.radians(20.), dtype=dtype),
        push_start_hinge_angle=start,
        pull_open_end_hinge_angle=goal,push_command_hinge_angle=command,
        pull_open_path=bank,q_closed=torch.zeros(3,dtype=dtype),
        ee_command_world=torch.zeros(3,3,dtype=dtype),
        ee_orientation_command=torch.tensor([[1.,0.,0.,0.]],dtype=dtype).expand(3,-1).clone())
    endpoint=goal
    for tick in range(400):
        # Changing feedback cannot accelerate, stop or reverse publication.
        state=dict(door_joint_position=torch.full((3,1),100. if tick%2 else -.8),
                   door_joint_velocity=torch.full((3,1),-50. if tick%2 else 50.))
        TensorDoorFSM.command_pry_door_open(fsm,state,{})
        expected=torch.minimum(start+speed*.02*(tick+1),endpoint)
        torch.testing.assert_close(fsm.push_command_hinge_angle,expected,atol=1e-12,rtol=0)
        index=(expected-start)/(goal-start)*(bank.length.double()-1)
        p,q=bank.sample_at(torch.arange(3),index)
        torch.testing.assert_close(fsm.ee_command_world,p.double(),atol=1e-7,rtol=0)
    torch.testing.assert_close(fsm.push_command_hinge_angle,endpoint)
    torch.testing.assert_close(fsm.ee_command_world[:,0],torch.tensor([1.,.5,1.],dtype=dtype))
    assert len(published)==400



def test_horizontal_targets_cover_full_circle_and_use_real_tip_offset():
    from types import SimpleNamespace
    from gr00t.rl.auto_open.pull_insert_planning import insertion_targets
    class Obstacle:
        def clear(self,rows,corners,margin):return torch.ones(corners.shape[:-2],dtype=torch.bool)
    class Clear:
        obstacles=Obstacle()
        rows=torch.tensor([0])
        centers=torch.zeros(1,1,3,dtype=torch.float64)
        axes=torch.eye(3,dtype=torch.float64)[None,None]
        halves=torch.tensor([[[.05,.02,.02]]],dtype=torch.float64)
        def clearance(self,p,q,d,mask):return p.new_full(p.shape[:2],d)
    cache=SimpleNamespace(hinge_world=torch.zeros(1,3,dtype=torch.float64),hinge_axis_sign=torch.ones(1,dtype=torch.float64),hinge_idx=torch.zeros(1,dtype=torch.long),tangent=torch.tensor([[0.,1.,0.]],dtype=torch.float64),panel_width=torch.tensor([.5],dtype=torch.float64))
    state=dict(ee_orn=torch.tensor([[1.,0.,0.,0.]],dtype=torch.float64),root_states=torch.tensor([[.3,.4,.5,1.,0.,0.,0.,0.,0.,0.,0.,0.,0.]],dtype=torch.float64),door_joint_position=torch.tensor([[.3]],dtype=torch.float64))
    from gr00t.rl.auto_open.panel_motion import PullPanelConfig
    out=insertion_targets(cache,state,torch.tensor([0]),dict(height_m=torch.tensor([[1.]],dtype=torch.float64),insertion_m=torch.tensor([[.04]],dtype=torch.float64)),torch.tensor([[.1,.01,.02]],dtype=torch.float64),Clear(),frame_edge_m=torch.tensor([.5],dtype=torch.float64),hardware_height_bounds=torch.tensor([[1.3,1.4]],dtype=torch.float64),config=PullPanelConfig(insertion_max_horizontal_radius_m=2.))
    assert out['endpoint'].shape==(1,46,3)
    torch.testing.assert_close(out['endpoint'][...,2],torch.ones((1,46),dtype=torch.float64))
    axes=quat_rotate(out['orientation'],torch.tensor([1.,0.,0.],dtype=torch.float64).expand(1,46,3))
    assert axes[...,2].abs().max()<1e-8
    up=quat_rotate(out['orientation'],torch.tensor([0.,1.,0.],dtype=torch.float64).expand(1,46,3))
    torch.testing.assert_close(up[...,2],-torch.ones((1,46),dtype=torch.float64))
    assert len(torch.unique(axes[0].round(decimals=5),dim=0))>=12
    torch.testing.assert_close(out['endpoint']+quat_rotate(out['orientation'],out['tip_local'][:,None]),out['contact_point'])


def test_rotating_hardware_preserves_contact_pair_identity_and_static_frame():
    from gr00t.rl.auto_open.joint_grasp_scene import GraspScene
    scene=GraspScene.__new__(GraspScene)
    scene.room=None;scene.mesh_groups=[]
    scene.body=torch.tensor([[[0.,0.,0.,1.,0.,0.,0.]]*3],dtype=torch.float64)
    scene.moving_with_panel=torch.tensor([[False,True,True]])
    axes=torch.eye(3,dtype=torch.float64)[None,None]
    half=torch.full((1,1,3),.05,dtype=torch.float64)
    scene.box_groups=[(0,torch.tensor([[[0.,1.,0.]]],dtype=torch.float64),axes,half),
                      (1,torch.tensor([[[1.,0.,0.]]],dtype=torch.float64),axes,half),
                      (2,torch.tensor([[[1.,0.,0.]]],dtype=torch.float64),axes,half)]
    rows=torch.tensor([0]);hinge=torch.zeros(1,3,dtype=torch.float64)
    signs=torch.tensor([[x,y,z] for x in(-1,1) for y in(-1,1) for z in(-1,1)],dtype=torch.float64)
    corners=torch.tensor([0.,1.,0.],dtype=torch.float64)[None,None,None]+.01*signs[None,None]
    margin=torch.zeros(3,dtype=torch.float64)
    initial,strict=scene.clear_pairs_at_panel_angle(rows,corners,margin,hinge,torch.zeros(1),1)
    rotated,_=scene.clear_pairs_at_panel_angle(rows,corners,margin,hinge,torch.tensor([math.pi/2]),1)
    # Panel is excluded, but the fixed frame and moving hardware retain their
    # separate identities. Rotating hardware cannot rotate the frame away.
    assert strict.all() and initial.tolist()==[[[False,True]]]
    assert rotated.tolist()==[[[False,False]]]
    assert not scene.clear_at_panel_angle(rows,corners,margin,hinge,torch.tensor([math.pi/2]),1).any()


def test_pry_can_retract_at_certified_boundary_before_actual_thirty_degrees():
    from enum import IntEnum
    from gr00t.rl.auto_open.tensor_fsm import TensorDoorFSM
    from gr00t.rl.robot_control.motion_targets import PaddedPathBank
    fsm=TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.Stage=IntEnum('Stage',dict(PRY_DOOR_OPEN=1,STOW_ARM_AFTER_PULL=2,FAILURE=3))
    fsm.stage=torch.ones(3,dtype=torch.long);fsm.stage_steps=torch.zeros(3,dtype=torch.int32)
    fsm.pull_door=True;fsm.device=torch.device('cpu');fsm.hinge_idx=0;fsm.terminal_stage=None
    fsm.push_overspeed_steps=torch.zeros(3,dtype=torch.long);fsm.push_max_angular_speed=torch.ones(3)
    fsm.push_last_progress_hinge=torch.tensor([.2,.7,.8]);fsm.push_no_progress_steps=torch.zeros(3,dtype=torch.long)
    fsm.push_command_hinge_angle=torch.tensor([.25,.9,.9]);fsm.push_start_hinge_angle=torch.zeros(3)
    fsm.pull_open_end_hinge_angle=torch.tensor([.25,1.,1.]);fsm.push_comfort_reach_radius=torch.full((3,),.6)
    fsm.pull_open_path=PaddedPathBank(3,181,'cpu');fsm.pull_open_path.length[:]=181
    fsm.ee_command_world=torch.zeros(3,3);fsm.pull_finished_for_reposition=torch.zeros(3,dtype=torch.bool)
    fsm._doorway_open=lambda state,rows:rows==2
    fsm._limit_panel_push_attempts=lambda state,rows:rows
    observations=[];fsm.record_acceptance=lambda stage,rows,conditions,**kw:observations.append(conditions)
    state=dict(door_joint_position=torch.tensor([[.2],[.7],[.8]]),door_joint_velocity=torch.zeros(3,1),
               ee_goal_cart_local=torch.zeros(3,3))
    assert fsm.advance_pry_door_open(state).tolist()==[0,2]
    assert fsm.stage.tolist()==[2,1,2]
    assert fsm.pull_finished_for_reposition.tolist()==[True,False,False]
    assert 'door_angle_at_least_30deg' not in observations[0]
