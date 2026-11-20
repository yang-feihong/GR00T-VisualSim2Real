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
        clock=arc_reference_clock(p,q,delta,torch.tensor([.2]),.02)
        torch.testing.assert_close(clock[0,-1],clock.new_tensor(.5),atol=1e-7,rtol=1e-7)


def test_pry_fsm_clamps_pose_and_hinge_to_same_certified_endpoint():
    from types import SimpleNamespace
    from gr00t.rl.auto_open.tensor_fsm import TensorDoorFSM
    from gr00t.rl.robot_control.motion_targets import PaddedPathBank
    dtype=torch.float64
    def scalar(x):return torch.tensor([x],dtype=dtype)
    for sign in(-1.,1.):
        start=scalar(.2);goal=scalar(math.pi/6);fraction=torch.linspace(0,1,181,dtype=dtype)[None]
        hinge=torch.zeros(1,3,dtype=dtype);surface=torch.tensor([[.6,0.,.9]],dtype=dtype)
        tip=torch.tensor([[.1,.02,0.]],dtype=dtype)
        q0=horizontal_orientation(scalar(0.),scalar(1.))
        q=yaw_rotate_quaternion(q0[:,None],.8*fraction)
        delta=sign*(goal-start)[:,None]*fraction
        p=coupled_tip_pose(surface[:,None],tip[:,None],hinge[:,None],delta,q)
        bank=PaddedPathBank(1,256,'cpu');bank.positions[:,:181]=p.float();bank.orientations[:,:181]=q.float();bank.length[:]=181
        fsm=SimpleNamespace(pull_door=True,Stage=SimpleNamespace(PRY_DOOR_OPEN=1),dt=.02,
            mask=lambda _:torch.tensor([True]),_base_hold_command=lambda *args:None,
            arm_pose_target=lambda *args:None,gripper_target=lambda *args:None,
            hinge_idx=0,push_speed_error_integral=scalar(0.),push_target_angular_speed=scalar(math.radians(20)),
            push_speed_kp=scalar(.2),push_speed_ki=scalar(.1),push_speed_integral_limit=scalar(.2),
            push_max_angular_lead=scalar(math.radians(4)),push_start_hinge_angle=start,
            push_goal_hinge_angle=scalar(math.pi/2),pull_open_end_hinge_angle=goal,push_command_hinge_angle=start.clone(),
            hinge_axis_sign=scalar(sign),hinge_world=hinge,pull_panel_contact=surface,
            pull_face_offset_local=tip,pull_open_path=bank,q_closed=scalar(0.),
            ee_command_world=p[:,0].clone(),ee_orientation_command=q0.clone())
        state=dict(door_joint_position=goal[:,None],door_joint_velocity=torch.zeros(1,1,dtype=dtype))
        endpoint=goal
        final_position=p[:,-1]
        for _ in range(300):
            old_p=fsm.ee_command_world.clone();old_q=fsm.ee_orientation_command.clone()
            old_angle=fsm.push_command_hinge_angle.clone()
            TensorDoorFSM.command_pry_door_open(fsm,state,{})
            assert (fsm.ee_command_world-old_p).norm()<=.0030001
            angle=2*(fsm.ee_orientation_command*old_q).sum(-1).abs().clamp_max(1).acos()
            assert angle.max()<=.0250001
            if (endpoint-old_angle).abs().item()>1e-9:
                progress=(fsm.push_command_hinge_angle-old_angle)/(endpoint-old_angle)
                torch.testing.assert_close(fsm.ee_command_world,
                    torch.lerp(old_p,final_position,progress[:,None]),atol=1e-7,rtol=0)
        torch.testing.assert_close(fsm.push_command_hinge_angle,endpoint,atol=1e-8,rtol=0)
        torch.testing.assert_close(fsm.ee_command_world,final_position,atol=1e-7,rtol=0)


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
