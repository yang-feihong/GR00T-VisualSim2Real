from types import SimpleNamespace

import torch
import pytest

from gr00t.rl.auto_open.tensor_planning import TensorPlanningCoordinator
from gr00t.rl.auto_open import pull_gap_qualification as gap




@pytest.fixture(autouse=True)
def isolate_route_policy(monkeypatch):
    # These tests exercise goal batching and continuation ownership. Template
    # generation, scoring and proxy containment have dedicated tests.
    import gr00t.rl.auto_open.insertion_templates as templates
    import gr00t.rl.auto_open.task_route_geometry as proxy
    monkeypatch.setattr(proxy,'insertion_search_geometry',lambda geometry,*args:geometry)
    monkeypatch.setattr(proxy,'reduced_hand_geometry',lambda geometry:geometry)
    def empty_templates(local,end,endq,limits,geometry,**kwargs):
        n=len(end)
        return (end.new_zeros(n,16,33,3),endq.new_zeros(n,16,33,4),
            torch.arange(16,device=end.device).expand(n,-1),
            torch.zeros(n,16,device=end.device,dtype=torch.bool))
    monkeypatch.setattr(templates,'insertion_templates',empty_templates)
    monkeypatch.setattr(templates,'validate_pose_path',lambda p,q,lengths,*a,**k:
        (torch.ones(len(p),device=p.device,dtype=torch.bool),{}))


def test_station_mirrors_current_start_into_the_same_margin_frame(monkeypatch):
    from gr00t.rl.auto_open import gap_stance_sampling
    from gr00t.rl.auto_open.first_pull_station import station_candidates
    starts = []
    def sample(u, start):
        starts.append(start)
        return u.new_tensor([.5, .7, -120.]).expand(*u.shape, 3)
    monkeypatch.setattr(gap_stance_sampling, 'sample_gap_stances', sample)
    for side in (-1., 1.):
        station_candidates(torch.tensor([[2., 3., 0.]]), torch.tensor([[1., 0., 0.]]),
            torch.tensor([[0., side]]), torch.tensor([1.]), torch.tensor([.1]),
            torch.zeros(1, 2, 3), None, start_xy_world=torch.tensor([[2.8, 3.+1.5*side]]))
    torch.testing.assert_close(starts[0], torch.tensor([[.7, .5]]))
    torch.testing.assert_close(starts[0], starts[1])


def test_goal_deduplication_preserves_stance_ownership_order_and_close_targets():
    from gr00t.rl.auto_open.pull_insert_planning import unique_insertion_goals
    p=torch.tensor([[[.2,0.,1.],[.2,0.,1.],[.2000001,0.,1.]],
                    [[.2,0.,1.],[.2,0.,1.],[.3,0.,1.]]],dtype=torch.float64)
    q=torch.tensor([1.,0.,0.,0.],dtype=torch.float64).expand(2,3,4)
    eligible=torch.tensor([[True,True,True],[False,True,True]])
    assert unique_insertion_goals(p,q,eligible).tolist()==[[True,False,True],[False,True,True]]


def test_gap_followup_reuses_goal_ik_and_preserves_global_rows(monkeypatch):
    from gr00t.rl.auto_open import pull_insert_planning as insert
    planner=TensorPlanningCoordinator.__new__(TensorPlanningCoordinator)
    planner.arm_joint_ids=torch.arange(6);planner.joint_limits=torch.tensor([[-3.,3.]]*6)
    planner.pull_geometry=object();planner._gap_prediction_model=lambda fsm:(None,[])
    state=dict(root_states=torch.zeros(4,13),dof_pos=torch.zeros(4,6),
               door_joint_position=torch.full((4,1),.1))
    planner.retract_scene=planner.joint_grasp_scene=SimpleNamespace(update=lambda value:None)
    reference=(torch.arange(12).reshape(4,3).float(),torch.tensor([[1.,0.,0.,0.]]).repeat(4,1),torch.zeros(4,3))
    env=SimpleNamespace(get_goal_reference_origin=lambda:reference[0],
        get_goal_reference_quat=lambda:reference[1],get_goal_center_offset_local=lambda:reference[2])
    fsm=SimpleNamespace(env=env,dt=.02,hinge_idx=0,pull_cycle_pose_grid=torch.tensor([[1.,.04]]),
        pull_frame_edge=torch.ones(4),pull_wall_front=torch.zeros(4),pull_hardware_z=torch.zeros(4,2),
        pull_panel_config=object(),push_goal_hinge_angle=torch.full((4,),1.5))
    # This test isolates continuation FK/global-row ownership after the new
    # independent pointwise precomputation stage has selected a fixed pair.
    from gr00t.rl.auto_open import pull_gap_precomputation as precomputation
    fsm.hinge_axis_sign=torch.ones(4)
    def precomputed(*args,**kwargs):
        return dict(height_m=torch.ones(2),insertion_m=torch.full((2,),.04),
            valid=torch.ones(2,dtype=torch.bool),yaw_feasible=torch.ones(2,1,1,dtype=torch.bool),
            positions=torch.zeros(2,1,1,3),orientations=torch.tensor([1.,0.,0.,0.]).expand(2,1,4),
            tip_local=torch.zeros(2,3))
    monkeypatch.setattr(precomputation,'precompute_gap',precomputed)
    seen=[]
    def predicted(original, rows, *args, arm_joints):
        seen.append(rows.tolist())
        result=dict(original);result['dof_pos']=original['dof_pos'].clone()
        result['dof_pos'][rows]=arm_joints
        return result
    monkeypatch.setattr(gap,'predict_gap_state',predicted)
    import gr00t.rl.auto_open.gap_sequence_screen as screen
    monkeypatch.setattr(screen,'select_gap_sequence',lambda *a,**kw:dict(valid=a[3]['valid']))
    planner.pull_arm_wall=object()
    monkeypatch.setattr(precomputation,'reconstruct_linear_arc',lambda *a,**kw:dict(
        positions=torch.zeros(2,721,3),orientations=torch.tensor([1.,0.,0.,0.]).expand(2,721,4),
        tip_local=torch.zeros(2,3)))
    monkeypatch.setattr(insert,'closed_geometry',lambda *a:(None,None))
    from gr00t.rl.auto_open import pull_pry_planning as pry_module
    def certify(predicted,rows,arc,geometry,scene,hinge,panel_index,limits,joint_ids,goal_reference,*args):
        torch.testing.assert_close(predicted['dof_pos'][rows,0],torch.tensor([.2,.4],dtype=torch.float64))
        torch.testing.assert_close(goal_reference[0],reference[0][rows].double())
        return dict(valid=torch.ones(len(rows),dtype=torch.bool),lengths=torch.full((len(rows),),181))
    monkeypatch.setattr(pry_module,'certify_linear_arc',certify)
    original_precomputed=precomputed
    def precomputed(*args,**kwargs):
        return dict(original_precomputed(*args,**kwargs),hinge=torch.zeros(2,3))
    monkeypatch.setattr(precomputation,'precompute_gap',precomputed)
    fsm.panel_body_idx=0
    fsm.pry_comfort_reach_radius=torch.ones(4)
    fsm.pry_command_angular_speed=torch.ones(4)
    def insertion(*args,goal_acceptor,**kwargs):
        goal_acceptor.begin_batch()
        result=goal_acceptor(torch.tensor([1,0]),torch.zeros(2,3),torch.zeros(2,4),
                            torch.tensor([[.2]*6,[.4]*6]))
        assert result.all()
        goal_acceptor.on_selected(torch.tensor([1,0]),torch.zeros(2,3),torch.zeros(2,4))
        return dict(valid=result)
    monkeypatch.setattr(insert,'plan_insertion',insertion)
    result=planner._plan_gap_insert(fsm,state,torch.tensor([3,1]))
    assert result['valid'].all() and seen==[[1,3]]
    assert not state['dof_pos'].any()


def test_insertion_route_batch_cap_preserves_unprocessed_candidates():
    from gr00t.rl.auto_open.pull_insert_planning import _next_route_goal_batch,MAX_ROUTE_QUERY_BATCH
    n=MAX_ROUTE_QUERY_BATCH+9
    pending=torch.ones(n,2,dtype=torch.bool)
    target=dict(endpoint=torch.zeros(n,2,3),orientation=torch.zeros(n,2,4))
    owners,columns=_next_route_goal_batch(pending,torch.full((n,),-1),torch.zeros(n,dtype=torch.long),
        target,torch.zeros(n,2,6),None,{})
    assert len(owners)==MAX_ROUTE_QUERY_BATCH
    assert len(torch.unique(owners))==len(owners)
    assert not columns.any()
    assert pending.sum().item()==n*2-MAX_ROUTE_QUERY_BATCH
    assert pending[MAX_ROUTE_QUERY_BATCH:].all()



def test_insertion_preserves_ranking_and_exact_goal_after_final_admission(monkeypatch):
    """Batch ownership keeps the scorer's best finally admitted template."""
    from gr00t.rl.auto_open import pull_insert_planning as insert
    from gr00t.rl.auto_open import insertion_templates as templates
    from gr00t.rl.auto_open.panel_motion import PullPanelConfig
    from gr00t.rl.robot_control import pose_planning
    dtype=torch.float64
    class Scene:
        def clear(self,rows,corners,margin):return torch.ones(corners.shape[:-2],dtype=torch.bool)
    scene=Scene()
    class Geometry:
        obstacles=scene
        original_parts=tuple(torch.zeros(1,8,3,dtype=dtype) for _ in range(51))
        centers=torch.zeros(1,1,3,dtype=dtype)
        halves=torch.full((1,1,3),.01,dtype=dtype)
        axes=torch.eye(3,dtype=dtype)[None,None]
        depth_local=torch.tensor([[1.,0.,0.]],dtype=dtype)
        rows=torch.zeros(1,dtype=torch.long)
        def select(self,rows):return self
        def clearance(self,p,q,maximum,query_mask=None):return p.new_full(p.shape[:2],maximum)
    monkeypatch.setattr(insert,'closed_geometry',lambda *args:(Geometry(),torch.zeros(1,3,dtype=dtype)))
    q=torch.tensor([[1.,0.,0.,0.]],dtype=dtype)
    target=torch.tensor([[[.2,0.,1.]]],dtype=dtype)
    monkeypatch.setattr(insert,'insertion_targets',lambda *a,**k:dict(
        feasible=torch.ones(1,1,dtype=torch.bool),endpoint=target,
        orientation=q[:,None],contact_point=target))
    monkeypatch.setattr(pose_planning,'solve_pose_targets',lambda p,q,**kw:SimpleNamespace(
        position_error=torch.zeros_like(p),orientation_error=torch.zeros_like(p),
        arm_joint_positions=p[:,:1].expand(-1,6).clone()))
    # Template 0 is illegal and would be shortest, template 1 is legal but
    # longer, template 2 is the shortest legal one. The ranking the scorer
    # returns already places 2 first; selection must take it, not template 0.
    def scored(local,end,endq,limits,geometry,**kwargs):
        n=len(end)
        p=end[:,None,None].expand(-1,16,33,-1).clone()
        p[:,1,:,1]=.5;p[:,2,:,1]=.25
        order=torch.tensor([[2,1]+list(range(3,16))+[0]],device=end.device).expand(n,-1)
        feasible=torch.zeros(n,16,dtype=torch.bool);feasible[:,1:]=True
        return p,endq[:,None,None].expand(-1,16,33,-1).clone(),order,feasible
    monkeypatch.setattr(templates,'insertion_templates',scored)
    # Final admission must not introduce another roadmap search.
    import gr00t.rl.robot_control.ee_planning as ee
    def forbidden(*args,**kwargs):raise AssertionError('No roadmap retry for insertion')
    monkeypatch.setattr(ee,'plan_ee_path',forbidden)
    state=dict(ee_pos=torch.tensor([[0.,0.,1.]],dtype=dtype),ee_orn=q,
        ee_goal_cart_world=torch.tensor([[0.,0.,1.]],dtype=dtype),ee_goal_orn_quat_world=q,
        root_states=torch.tensor([[0.,0.,.5,1.,0.,0.,0.]],dtype=dtype),
        dof_pos=torch.zeros(1,6,dtype=dtype),gripper_position=torch.zeros(1,1,dtype=dtype),
        door_joint_position=torch.zeros(1,1,dtype=dtype))
    cache=SimpleNamespace(max_samples=64,
        _sample=lambda p,q,n:(p[:,:1].expand(-1,64,-1).clone(),q[:,:1].expand(-1,64,-1).clone(),
            torch.full_like(n,64),torch.zeros(len(n),dtype=torch.bool)),
        hinge_world=torch.zeros(1,3,dtype=dtype),
        hinge_idx=torch.zeros(1,dtype=torch.long),hinge_axis_sign=torch.ones(1,dtype=dtype),
        door_normal=torch.tensor([[1.,0.,0.]],dtype=dtype),tangent=torch.tensor([[0.,1.,0.]],dtype=dtype))
    result=insert.plan_insertion(cache,state,torch.tensor([0]),{},scene,torch.arange(6),
        torch.tensor([[-3.,3.]]*6),frame_edge_m=torch.zeros(1),wall_front_m=torch.zeros(1),
        hardware_height_bounds=torch.zeros(1,2),config=PullPanelConfig(),goal_reference=None,dt=.02)
    assert result['valid'].tolist()==[True]
    assert result['diagnostics']['selected_route_kind'].tolist()==[2]
    assert result['diagnostics']['route_found'].tolist()==[1]
    assert result['diagnostics']['route_attempts'].tolist()==[1]
    # The published goal is the requested endpoint, quantized, never repaired.
    torch.testing.assert_close(result['positions'][0,-1],target[0,0].float().double())
    torch.testing.assert_close(result['endpoint'],target[:,0])
    for dead in ('capacity_rejected','residual_rejected','collision_rejected','wall_rejected',
                 'template_attempts','wall_repair_attempts','scene_repair_attempts'):
        assert dead not in result['diagnostics'], dead


def test_insertion_without_any_legal_template_fails_without_a_roadmap(monkeypatch):
    """An all-illegal score leaves the goal failed; no search is attempted."""
    from gr00t.rl.auto_open import pull_insert_planning as insert
    from gr00t.rl.auto_open.panel_motion import PullPanelConfig
    from gr00t.rl.robot_control import pose_planning, ee_planning
    dtype=torch.float64
    class Scene:
        def clear(self,rows,corners,margin):return torch.ones(corners.shape[:-2],dtype=torch.bool)
    scene=Scene()
    class Geometry:
        obstacles=scene
        centers=torch.zeros(1,1,3,dtype=dtype)
        halves=torch.full((1,1,3),.01,dtype=dtype)
        axes=torch.eye(3,dtype=dtype)[None,None]
        depth_local=torch.tensor([[1.,0.,0.]],dtype=dtype)
        def select(self,rows):return self
    monkeypatch.setattr(insert,'closed_geometry',lambda *args:(Geometry(),torch.zeros(1,3,dtype=dtype)))
    q=torch.tensor([[1.,0.,0.,0.]],dtype=dtype)
    target=torch.tensor([[[.2,0.,1.]]],dtype=dtype)
    monkeypatch.setattr(pose_planning,'solve_pose_targets',lambda p,q,**kw:SimpleNamespace(
        position_error=torch.zeros_like(p),orientation_error=torch.zeros_like(p),
        arm_joint_positions=p[:,:1].expand(-1,6).clone()))
    def forbidden(*args,**kwargs):raise AssertionError('No roadmap may run after scoring')
    monkeypatch.setattr(ee_planning,'plan_ee_path',forbidden)
    def unsampled(*args):raise AssertionError('An illegal score publishes nothing')
    state=dict(ee_pos=torch.tensor([[0.,0.,1.]],dtype=dtype),ee_orn=q,
        ee_goal_cart_world=torch.tensor([[0.,0.,1.]],dtype=dtype),ee_goal_orn_quat_world=q,
        root_states=torch.tensor([[0.,0.,.5,1.,0.,0.,0.]],dtype=dtype),
        dof_pos=torch.zeros(1,6,dtype=dtype),gripper_position=torch.zeros(1,1,dtype=dtype),
        door_joint_position=torch.zeros(1,1,dtype=dtype))
    cache=SimpleNamespace(max_samples=64,
        _sample=unsampled,
        hinge_world=torch.zeros(1,3,dtype=dtype),
        hinge_idx=torch.zeros(1,dtype=torch.long),hinge_axis_sign=torch.ones(1,dtype=dtype),
        door_normal=torch.tensor([[1.,0.,0.]],dtype=dtype),tangent=torch.tensor([[0.,1.,0.]],dtype=dtype))
    result=insert.plan_insertion(cache,state,torch.tensor([0]),{},scene,torch.arange(6),
        torch.tensor([[-3.,3.]]*6),frame_edge_m=torch.zeros(1),wall_front_m=torch.zeros(1),
        hardware_height_bounds=torch.zeros(1,2),config=PullPanelConfig(),goal_reference=None,dt=.02,
        precomputed_targets=dict(feasible=torch.ones(1,1,dtype=torch.bool),endpoint=target,
            orientation=q[:,None],contact_point=target,face_offset_local=torch.zeros_like(target)))
    # The autouse fixture makes every template illegal.
    assert result['valid'].tolist()==[False] and result['selected'].tolist()==[-1]
    assert result['diagnostics']['route_found'].tolist()==[0]
    assert result['diagnostics']['selected_route_kind'].tolist()==[-1]
