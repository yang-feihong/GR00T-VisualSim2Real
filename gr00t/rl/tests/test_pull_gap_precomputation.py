from dataclasses import dataclass
from types import SimpleNamespace
import torch

from gr00t.rl.auto_open.pull_gap_precomputation import search_fixed_pairs, precompute_gap, insertion_targets_from_field


def test_fixed_pair_cannot_change_at_different_angles_and_solved_owners_retire():
    calls=[]
    pairs=torch.tensor([[.9,.02],[1.,.04],[1.1,.06]])
    def evaluate(owners,pair):
        calls.append(owners.tolist())
        valid=torch.zeros((len(owners),3,3),dtype=torch.bool)
        for i,owner in enumerate(owners.tolist()):
            if owner==0:
                valid[i,:,0]=True
            elif len(calls)==1:
                valid[i,0,0]=True  # A different pair is required for the whole interval.
            else:
                valid[i,torch.arange(3),torch.tensor([0,2,0])]=True
                valid[i,1,1]=True  # Preserve alternatives for the future selector.
        return dict(yaw_feasible=valid)
    result=search_fixed_pairs(pairs,2,'cpu',evaluate)
    assert calls==[[0,1],[1]]
    assert result['selected_pair'].tolist()==[0,1]
    assert result['valid'].all()
    assert result['yaw_feasible'][1,1].tolist()==[False,True,True]


def test_runtime_retains_offline_field_and_excludes_hardware_before_inverse(monkeypatch):
    import gr00t.rl.auto_open.pull_gap_precomputation as runtime
    import gr00t.rl.auto_open.ee_frame_collision as collision
    from gr00t.rl.auto_open.gap_stance_reachability import evaluate_angle_field
    dtype=torch.float64
    root=torch.zeros(2,13,dtype=dtype);root[:,3]=1
    zero=torch.zeros(2,3,dtype=dtype)
    class Geometry:
        centers=torch.zeros(2,1,3,dtype=dtype)
        axes=torch.eye(3,dtype=dtype)[None,None].expand(2,1,3,3)
        halves=torch.full((2,1,3),.02,dtype=dtype)
        depth_local=torch.tensor([[1.,0.,0.]],dtype=dtype).expand(2,-1)
        @property
        def original_parts(self):
            signs=self.centers.new_tensor([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])
            return (self.centers[:,0,None]+signs[None]*self.halves[:,0,None],)
        def select(self,ii):
            value=SimpleNamespace(**{key:getattr(self,key)[ii] for key in ('centers','axes','halves','depth_local')})
            value.original_parts=tuple(p[ii] for p in self.original_parts)
            return value
    geometry=Geometry()
    monkeypatch.setattr(runtime,'closed_geometry',lambda *args:(geometry,zero))
    monkeypatch.setattr(collision,'hand_mesh_frame_clear',lambda p,*args:torch.ones(p.shape[:2],dtype=torch.bool))
    cache=SimpleNamespace(hinge_world=zero,panel_center=zero-.02*geometry.depth_local,door_normal=geometry.depth_local,
        tangent=torch.tensor([[0.,1.,0.]],dtype=dtype).expand(2,-1),panel_width=torch.ones(2,dtype=dtype),
        panel_half_thickness=torch.full((2,),.02,dtype=dtype))
    state=dict(root_states=root,dof_pos=torch.zeros(2,6,dtype=dtype))
    @dataclass
    class Inverse:
        position_error: torch.Tensor
        orientation_error: torch.Tensor
        arm_joint_positions: torch.Tensor
    seen=[]
    def inverse(p,q,**kwargs):
        seen.append(p.clone())
        # Deliberately different feasible yaw sets at different door angles.
        fits=torch.ones(len(p),device=p.device,dtype=torch.bool)
        pe=torch.zeros_like(p);pe[:,0]=(~fits).to(p)
        return Inverse(position_error=pe,orientation_error=torch.zeros_like(p),
                               arm_joint_positions=torch.zeros(len(p),6,dtype=dtype))
    reference=(zero,root[:,3:7],zero)
    limits=torch.tensor([[-3.,3.]]*6,dtype=dtype)
    bounds=torch.tensor([[.85,.95],[.85,.95]],dtype=dtype)
    config=SimpleNamespace(hardware_clearance_m=.01,insertion_max_horizontal_radius_m=10.)
    pairs=torch.tensor([[.9,.02],[1.1,.04]],dtype=dtype)
    starts=torch.deg2rad(torch.tensor([5.,10.5],dtype=dtype))
    result=precompute_gap(cache,state,torch.arange(2),pairs,limits,torch.arange(6),
        start_angles=starts,hinge_sign=torch.ones(2,dtype=dtype),hardware_bounds=bounds,
        config=config,reference=reference,inverse_solver=inverse)
    assert result['valid'].all()
    assert result['selected_pair'].tolist()==[1,1]
    assert result['angle_lengths'].tolist()==[26,21]
    assert result['angles_deg'][1,0]==10.5
    assert result['angles_deg'][1,20]==30.
    assert all((p[:,2]>1.).all() for p in seen)  # Blocked .9m never reaches IK.
    assert result['yaw_feasible'].sum(-1).min()>1  # Not reduced to one yaw.
    assert result['positions'][...,2].unique().numel()==1
    targets=insertion_targets_from_field(result)
    torch.testing.assert_close(targets['feasible'],result['yaw_feasible'][:,0])
    direct=evaluate_angle_field(root,state['dof_pos'],limits,hinge=zero,
        contact_zero=.96*cache.tangent-.02*cache.door_normal,tip_local=zero,
        depth_local=geometry.depth_local,roll_sign=torch.ones(2,dtype=dtype),
        hinge_sign=torch.ones(2,dtype=dtype),heights=torch.tensor([1.1],dtype=dtype),
        angles_deg=result['angles_deg'],yaw_deg=result['yaw_deg'],reference=reference,
        comfort_radius=torch.full((2,),10.,dtype=dtype),inverse_solver=inverse,retain_yaw_field=True,
        pose_adjuster=runtime.GapPanelSeparation(geometry.centers,geometry.axes,geometry.halves,
            zero,cache.door_normal,cache.panel_half_thickness,cache.panel_width,cache.tangent,
            panel_center_zero=cache.panel_center,vertices=geometry.original_parts))
    torch.testing.assert_close(result['yaw_feasible'],direct['yaw_feasible'][:,0])
    torch.testing.assert_close(result['positions'],direct['positions'][:,0])


def test_no_pair_is_accepted_by_per_angle_height_or_depth_swapping():
    def evaluate(owners,pair):
        mask=torch.zeros(len(owners),2,3,dtype=torch.bool)
        mask[:,int(pair[1]),:]=True
        return dict(yaw_feasible=mask)
    result=search_fixed_pairs(torch.tensor([[.9,0.],[1.,1.]]),1,'cpu',evaluate)
    assert result['valid'].tolist()==[False]
    assert result['selected_pair'].tolist()==[-1]


def test_stage_uses_precomputed_targets_and_keeps_route_failure_separate(monkeypatch):
    import gr00t.rl.auto_open.pull_gap_precomputation as runtime
    import gr00t.rl.auto_open.pull_insert_planning as insertion
    from gr00t.rl.auto_open.tensor_planning import TensorPlanningCoordinator
    field=dict(height_m=torch.tensor([1.]),insertion_m=torch.tensor([.04]),
        valid=torch.tensor([True]),yaw_feasible=torch.ones(1,2,3,dtype=torch.bool),
        positions=torch.ones(1,2,3,3),orientations=torch.tensor([1.,0.,0.,0.]).expand(1,3,4),
        tip_local=torch.zeros(1,3))
    calls=[]
    monkeypatch.setattr(runtime,'select_yaw_sequence',lambda f:dict(valid=f['valid']))
    monkeypatch.setattr(runtime,'reconstruct_linear_arc',lambda *a:dict(positions=field['positions'][:,:,0],
        orientations=field['orientations'][:,:2],tip_local=field['tip_local']))
    def precompute(*args,**kwargs):
        calls.append(kwargs)
        return field
    monkeypatch.setattr(runtime,'precompute_gap',precompute)
    def plan(*args,**kwargs):
        targets=kwargs['precomputed_targets']
        torch.testing.assert_close(targets['endpoint'],field['positions'][:,:1,0])
        torch.testing.assert_close(targets['feasible'],field['valid'][:,None])
        return dict(valid=torch.tensor([False]))  # Routing cannot alter the predicate.
    monkeypatch.setattr(insertion,'plan_insertion',plan)
    scene=SimpleNamespace(update=lambda _:None)
    reference=(torch.zeros(1,3),torch.tensor([[1.,0.,0.,0.]]),torch.zeros(1,3))
    fsm=SimpleNamespace(panel_body_idx=0,pull_cycle_pose_grid=torch.tensor([[1.,.04]]),hinge_idx=0,
        hinge_axis_sign=torch.ones(1),pull_hardware_z=torch.tensor([[.8,.9]]),
        pull_panel_config=object(),pull_frame_edge=torch.zeros(1),pull_wall_front=torch.zeros(1),dt=.02)
    coordinator=SimpleNamespace(retract_scene=scene,_gap_prediction_model=lambda _:(None,[]),
        pull_geometry=object(),joint_limits=torch.zeros(6,2),arm_joint_ids=torch.arange(6))
    result=TensorPlanningCoordinator._plan_gap_insert(coordinator,fsm,
        {'door_joint_position':torch.tensor([[.1]])},torch.tensor([0]),goal_reference=reference)
    assert len(calls)==1
    assert result['pointwise_precomputation_valid'].tolist()==[True]
    assert result['valid'].tolist()==[False]
    assert coordinator.pull_gap_precomputation[1] is field


def test_sequence_interface_preserves_alternatives_and_checks_selected_membership():
    from gr00t.rl.auto_open.pull_gap_precomputation import select_yaw_sequence
    mask=torch.tensor([[[True,False,True],[False,True,True]]])
    field=dict(yaw_feasible=mask,angles_deg=torch.tensor([[5.,30.]]),
        yaw_deg=torch.tensor([-5.,0.,5.]),angle_lengths=torch.tensor([2]),valid=torch.tensor([True]),
        positions=torch.arange(18.).reshape(1,2,3,3),orientations=torch.ones(1,3,4))
    def select(angles,yaw,valid,lengths):
        assert valid is mask
        return torch.tensor([[0,2]])
    result=select_yaw_sequence(field,select)
    assert result['valid'].tolist()==[True]
    torch.testing.assert_close(result['positions'],field['positions'][0,torch.arange(2),torch.tensor([0,2])][None])
    rejected=select_yaw_sequence(field,lambda *args:torch.tensor([[1,2]]))
    assert rejected['valid'].tolist()==[False]


def test_default_linear_selector_returns_exact_monotone_yaw_proposals():
    from gr00t.rl.auto_open.pull_gap_precomputation import select_yaw_sequence
    field=dict(angles_deg=torch.tensor([[7.,10.,30.]],dtype=torch.float64),
        yaw_deg=torch.linspace(-180,180,9,dtype=torch.float64),
        yaw_feasible=torch.ones(1,3,9,dtype=torch.bool),angle_lengths=torch.tensor([3]),
        yaw_direction=torch.tensor([1.]),valid=torch.tensor([True]),
        positions=torch.zeros(1,3,9,3,dtype=torch.float64),
        orientations=torch.tensor([1.,0.,0.,0.],dtype=torch.float64).expand(1,9,4))
    result=select_yaw_sequence(field,generator=torch.Generator().manual_seed(2))
    assert result['valid'].item() and result['requires_pose_recheck']
    expected=result['yaw_deg'][:,:1]+result['slope_deg_per_door_deg'][:,None]*(field['angles_deg']-7.)
    torch.testing.assert_close(result['yaw_deg'],expected)
    assert result['positions'].shape==(1,3,3) and result['orientations'].shape==(1,3,4)
