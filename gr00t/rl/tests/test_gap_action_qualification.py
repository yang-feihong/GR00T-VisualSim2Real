from types import SimpleNamespace

import torch

from gr00t.rl.auto_open.tensor_planning import TensorPlanningCoordinator
from gr00t.rl.auto_open import pull_gap_qualification as gap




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


def test_insertion_rejects_bad_pry_then_searches_another_goal(monkeypatch):
    from gr00t.rl.auto_open import pull_insert_planning as insert
    from gr00t.rl.auto_open import first_pull_wall as wall
    from gr00t.rl.auto_open.panel_motion import PullPanelConfig
    from gr00t.rl.robot_control import pose_planning, ee_planning
    dtype = torch.float64
    class Scene:
        def clear(self, rows, corners, margin):
            return torch.ones(corners.shape[:-2], dtype=torch.bool)
    scene = Scene()
    class Geometry:
        centers = torch.zeros(1, 1, 3, dtype=dtype)
        halves = torch.full((1, 1, 3), .01, dtype=dtype)
        axes = torch.eye(3, dtype=dtype)[None, None]
        depth_local = torch.tensor([[1., 0., 0.]], dtype=dtype)
        def select(self, rows):
            return self
    monkeypatch.setattr(insert, 'closed_geometry', lambda *args: (Geometry(), torch.zeros(1, 3, dtype=dtype)))
    q = torch.tensor([[1., 0., 0., 0.]], dtype=dtype)
    target = torch.tensor([[[.2, 0., 1.], [.3, 0., 1.]]], dtype=dtype)
    monkeypatch.setattr(insert, 'insertion_targets', lambda *a, **k: dict(
        feasible=torch.ones(1, 2, dtype=torch.bool), endpoint=target,
        orientation=q[:, None].expand(-1, 2, -1), contact_point=target))
    def inverse(p, q, **kwargs):
        return SimpleNamespace(position_error=torch.zeros_like(p), orientation_error=torch.zeros_like(p),
            arm_joint_positions=p[:,:1].expand(-1,6).clone())
    monkeypatch.setattr(pose_planning, 'solve_pose_targets', inverse)
    routed = []
    def route(state, end, end_q, *args, **kwargs):
        routed.extend(end[:,0].tolist())
        return torch.stack((state['ee_pos'], end), 1), torch.stack((state['ee_orn'], end_q), 1), torch.tensor([2]), torch.tensor([True])
    monkeypatch.setattr(ee_planning, 'plan_ee_path', route)
    monkeypatch.setattr(wall, 'first_pull_path_steps', lambda p, q, j, n: torch.ones(len(p), 1, dtype=dtype))
    monkeypatch.setattr(wall, 'retime_first_pull_paths', lambda p, q, j, n: (p, q, n, torch.zeros(len(n), dtype=torch.bool)))
    monkeypatch.setattr(wall.FirstPullArmWallGPU, 'clearance', lambda self, roots, *a: torch.ones(len(roots), dtype=dtype))
    monkeypatch.setattr(wall.FirstPullArmWallGPU, '__init__', lambda self, **kwargs:None)
    state = dict(ee_pos=torch.tensor([[0., 0., 1.]], dtype=dtype), ee_orn=q,
        root_states=torch.tensor([[0., 0., .5, 1., 0., 0., 0.]], dtype=dtype),
        dof_pos=torch.zeros(1, 6, dtype=dtype), gripper_position=torch.zeros(1, 1, dtype=dtype))
    cache = SimpleNamespace(max_samples=2, _sample=lambda p, q, n: (p, q, n, torch.zeros(len(n), dtype=torch.bool)),
        hinge_world=torch.zeros(1, 3, dtype=dtype), door_normal=torch.tensor([[1., 0., 0.]], dtype=dtype),
        tangent=torch.tensor([[0., 1., 0.]], dtype=dtype))
    visited = []
    def continuation(rows, p, q, seeds):
        visited.extend(p[:,0].tolist())
        assert seeds.shape == (len(rows),6)
        torch.testing.assert_close(seeds[:,0],p[:,0])
        return p[:,0] > .25
    from gr00t.rl.auto_open.pull_continuation_cache import PullContinuationWitnesses
    def planned_continuation(rows,p,q,seeds):
        return dict(valid=continuation(rows,p,q,seeds),positions=p[:,None].clone())
    witnesses=PullContinuationWitnesses(1,'cpu',planned_continuation)
    result = insert.plan_insertion(cache, state, torch.tensor([0]), {}, scene,
        torch.arange(6), torch.tensor([[-3., 3.]]*6), frame_edge_m=torch.zeros(1),
        wall_front_m=torch.zeros(1), hardware_height_bounds=torch.zeros(1, 2),
        config=PullPanelConfig(), goal_reference=None, dt=.02, goal_acceptor=witnesses)
    torch.testing.assert_close(torch.tensor(visited),torch.tensor([.2,.3]))
    torch.testing.assert_close(torch.tensor(routed),torch.tensor([.3]))
    assert result['diagnostics']['route_attempts'].tolist() == [1]
    assert result['diagnostics']['goal_followup_attempts'].tolist() == [2]
    assert result['valid'].tolist() == [True] and result['selected'].tolist() == [1]
    assert witnesses.valid.tolist()==[True]
    torch.testing.assert_close(witnesses.result()['positions'][:,0],result['endpoint'])
    assert result['diagnostics']['continuation_rejected'].tolist() == [1]
    torch.testing.assert_close(result['positions'][0,-1],target[0,1].float().double())


def test_insertion_goal_survives_retiming_without_completing_overflow():
    from gr00t.rl.auto_open.pull_insert_planning import preserve_insertion_goal
    p=torch.zeros(2,5,3,dtype=torch.float64)
    q=torch.zeros(2,5,4,dtype=torch.float64);q[...,0]=1
    end=torch.tensor([[.3,.1,1.],[.6,.2,1.]],dtype=torch.float64)
    end_q=torch.tensor([[.5,.5,.5,.5],[1.,0.,0.,0.]],dtype=torch.float64)
    pp,qq=preserve_insertion_goal(p,q,torch.tensor([3,5]),end,end_q,torch.tensor([False,True]))
    torch.testing.assert_close(pp[0,2:],end[:1].expand(3,-1))
    torch.testing.assert_close(qq[0,2:],end_q[:1].expand(3,-1))
    torch.testing.assert_close(pp[0,:2],p[0,:2])
    torch.testing.assert_close(pp[1],p[1])
    torch.testing.assert_close(qq[1],q[1])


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
    monkeypatch.setattr(precomputation,'select_yaw_sequence',lambda f:dict(valid=f['valid']))
    monkeypatch.setattr(precomputation,'reconstruct_linear_arc',lambda *a:dict(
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
    fsm.push_comfort_reach_radius=torch.ones(4)
    fsm.push_target_angular_speed=torch.ones(4)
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


def test_insertion_batches_failed_route_alternatives_without_changing_first_witness(monkeypatch):
    from gr00t.rl.auto_open import pull_insert_planning as insert,first_pull_wall as wall
    from gr00t.rl.auto_open.panel_motion import PullPanelConfig
    from gr00t.rl.robot_control import pose_planning,ee_planning
    dtype=torch.float64
    class Scene:
        def clear(self,rows,corners,margin):return torch.ones(corners.shape[:-2],dtype=torch.bool)
    class Geometry:
        def __init__(self,owners):
            self.owners=owners
            self.centers=torch.zeros(len(owners),1,3,dtype=dtype)
            self.halves=torch.full((len(owners),1,3),.01,dtype=dtype)
            self.axes=torch.eye(3,dtype=dtype)[None,None].expand(len(owners),-1,-1,-1)
            self.depth_local=torch.tensor([[1.,0.,0.]],dtype=dtype).expand(len(owners),-1)
        def select(self,rows):return Geometry(self.owners[rows])
    geometry=Geometry(torch.arange(2));scene=Scene()
    monkeypatch.setattr(insert,'closed_geometry',lambda *args:(geometry,torch.zeros(2,3,dtype=dtype)))
    q=torch.tensor([[1.,0.,0.,0.]],dtype=dtype).expand(3,-1)
    target=torch.zeros(2,5,3,dtype=dtype);target[:,:,2]=1.
    target[:,:,0]=torch.tensor([[.2,.3,.4,.5,.6],[.8,.9,1.,1.1,1.2]],dtype=dtype)
    monkeypatch.setattr(insert,'insertion_targets',lambda *a,**k:dict(
        feasible=torch.ones(2,5,dtype=torch.bool),endpoint=target.clone(),
        orientation=q[:2,None].expand(-1,5,-1).clone(),contact_point=target.clone()))
    monkeypatch.setattr(pose_planning,'solve_pose_targets',lambda p,q,**kw:SimpleNamespace(
        position_error=torch.zeros_like(p),orientation_error=torch.zeros_like(p),
        arm_joint_positions=p[:,:1].expand(-1,6).clone()))
    monkeypatch.setattr(wall,'first_pull_path_steps',lambda p,q,j,n:torch.ones(len(p),1,dtype=dtype))
    monkeypatch.setattr(wall,'retime_first_pull_paths',lambda p,q,j,n:(p,q,n,torch.zeros(len(n),dtype=torch.bool)))
    monkeypatch.setattr(wall.FirstPullArmWallGPU,'__init__',lambda self,**kwargs:None)
    monkeypatch.setattr(wall.FirstPullArmWallGPU,'clearance',lambda self,roots,*a:torch.ones(len(roots),dtype=dtype))
    state=dict(ee_pos=torch.tensor([[0.,0.,1.]],dtype=dtype).expand(3,-1),ee_orn=q,
        root_states=torch.cat((torch.zeros(3,3,dtype=dtype),q),-1),
        dof_pos=torch.zeros(3,6,dtype=dtype),gripper_position=torch.zeros(3,1,dtype=dtype))
    cache=SimpleNamespace(max_samples=2,_sample=lambda p,q,n:(p,q,n,torch.zeros(len(n),dtype=torch.bool)),
        hinge_world=torch.zeros(3,3,dtype=dtype),door_normal=torch.tensor([[1.,0.,0.]],dtype=dtype).expand(3,-1),
        tangent=torch.tensor([[0.,1.,0.]],dtype=dtype).expand(3,-1))
    outcomes=[];batches=[]
    for retry_width in (1,8):
        monkeypatch.setattr(insert,'ROUTE_GOALS_PER_RETRY',retry_width)
        routed=[];visited=[]
        def route(local,end,end_q,*args,**kwargs):
            routed.append(end[:,0].tolist())
            return (torch.stack((local['ee_pos'],end),1),torch.stack((local['ee_orn'],end_q),1),
                    torch.full((len(end),),2,dtype=torch.long),end[:,0]>=.5)
        def continuation(owners,p,q,seeds):
            assert len(torch.unique(owners))==len(owners)
            torch.testing.assert_close(seeds[:,0],p[:,0])
            torch.testing.assert_close(owners,(p[:,0]>=.8).long())
            visited.extend(p[:,0].tolist())
            return (p[:,0]-.3).abs()>1e-6
        monkeypatch.setattr(ee_planning,'plan_ee_path',route)
        out=insert.plan_insertion(cache,state,torch.tensor([2,0]),{},scene,torch.arange(6),
            torch.tensor([[-3.,3.]]*6),frame_edge_m=torch.zeros(2),wall_front_m=torch.zeros(2),
            hardware_height_bounds=torch.zeros(2,2),config=PullPanelConfig(),goal_reference=None,
            dt=.02,goal_acceptor=continuation)
        assert sum(x>=.8 for x in visited)==1  # resolved owner never searched again
        outcomes.append(out);batches.append(routed)
    for key in ('positions','orientations','lengths','valid','selected','endpoint'):
        torch.testing.assert_close(outcomes[0][key],outcomes[1][key])
    assert outcomes[1]['selected'].tolist()==[3,0]
    assert len(batches[0])==3 and len(batches[1])==2
    assert [len(x)for x in batches[1]]==[2,3]
    # Both passing alternatives belonged to owner zero; counters must add both.
    assert outcomes[1]['diagnostics']['route_found'].tolist()==[2,1]
    assert outcomes[1]['diagnostics']['route_attempts'].tolist()==[4,1]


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
