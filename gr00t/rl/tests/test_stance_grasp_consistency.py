"""Height-only stance qualification delegates to the online grasp search."""
from types import SimpleNamespace
import numpy as np
import torch
from gr00t.rl.auto_open.stance_table import grasp_qualification as offline


def test_offline_targets_do_not_read_handle_cad_or_depend_on_shape(monkeypatch):
    from gr00t.rl.auto_open.stance_table import build
    monkeypatch.setattr(build,'tensor',lambda v:torch.as_tensor(v,dtype=torch.float64))
    def forbidden(*args,**kwargs):
        raise AssertionError('Offline reachability must never read handle CAD')
    monkeypatch.setattr(build,'load_input',forbidden)
    fixed=torch.tensor([[[.05,-.01,-.01],[.10,-.01,.01],[.10,-.02,.01]]],dtype=torch.float64)
    model=SimpleNamespace(fixed_triangles=fixed,moving_triangles=fixed+torch.tensor([0.,.03,0.]),
        pivot=torch.zeros(3,dtype=torch.float64),moving_pose=lambda angle:torch.tensor([[1.,0,0,0]],dtype=torch.float64))
    case=dict(handle_height=1.,hinge=[0.,-.6,0.],axle=[0.,0.,1.],
        robot_side='negative_x',cache={'horizontal_orientation':[0.,0.,0.,1.]})
    plain=build.geometry_families(case,model)
    # Different, even unusable collision descriptions cannot affect this query.
    other=dict(case,cad='/does/not/exist',radius=99.,half_length=99.,shape='hook')
    other['cache']=dict(case['cache'],horizontal_orientation=[999.]*4,fixed_surface_target_z=-999.,center_standoff=[999.]*3)
    changed=build.geometry_families(other,model)
    for key in plain:torch.testing.assert_close(plain[key],changed[key])
    high=build.geometry_families(dict(case,handle_height=1.1),model)
    torch.testing.assert_close(high['position']-plain['position'],torch.tensor([0.,0.,.1],dtype=torch.float64).expand_as(plain['position']))
    torch.testing.assert_close(high['quat'],plain['quat'])


def test_offline_full_route_uses_shared_sampling_path_ik_and_followup(monkeypatch):
    calls=[]
    monkeypatch.setattr(offline,'b2z1_gripper_pose_and_jacobian',lambda p,q,j:
        (p.clone(),torch.eye(3,dtype=p.dtype).expand(len(p),-1,-1),None))
    def solve(p,q,roots,joints,limits):
        return SimpleNamespace(arm_joint_positions=joints[:,None],position_error=p*0,orientation_error=p*0)
    monkeypatch.setattr(offline,'endpoint_inverse',lambda p,q,r,j,l:(torch.ones(len(p),dtype=torch.bool),j))
    def follow(*args):
        calls.append('followup')
        return (torch.zeros(len(args[3]),dtype=torch.long),)
    monkeypatch.setattr(offline,'grasp_followup_inverse',follow)
    original=offline.sample_grasp_route
    def route(*args,**kwargs):
        calls.append('route');return original(*args,**kwargs)
    monkeypatch.setattr(offline,'sample_grasp_route',route)
    def validate(p,q,length,roots,joints,limits,**kwargs):
        calls.append('path_ik')
        assert kwargs['start_residual_fade_m']==.05
        assert kwargs['deduplicate_requests'] is True
        return torch.ones(len(p),dtype=torch.bool),None
    monkeypatch.setattr(offline,'validate_pose_path',validate)
    roots=torch.zeros(1,13,dtype=torch.float64);roots[:,3]=1
    case=dict(axle=[0,0,1],press_axis=[1,0,0],hinge=[0,-.6,0],hinge_angle=.2)
    context=dict(position=torch.tensor([[[.1,0.,1.]]],dtype=torch.float64),
        quat=torch.tensor([[[1.,0,0,0]]],dtype=torch.float64))
    result=offline.qualify(case,roots,torch.zeros(1,6,dtype=torch.float64),context,
        torch.tensor([[-3.,3.]]*6,dtype=torch.float64))
    assert result['valid'].tolist()==[[True]]
    assert calls==['followup','route','path_ik']


def test_no_identifiable_contact_pairs_keeps_strict_scene_rejection(monkeypatch):
    from gr00t.rl.auto_open import joint_grasp as grasp
    p=torch.zeros(1,2,3);q=torch.tensor([[[1.,0,0,0]]*2]);a=torch.zeros(1,2)
    scene=SimpleNamespace(clear=lambda rows,boxes,margin:torch.zeros(len(rows),1,dtype=torch.bool),
        clear_pairs=lambda rows,boxes,margin:(torch.ones(len(rows),1,0,dtype=torch.bool),torch.zeros(len(rows),1,dtype=torch.bool)))
    monkeypatch.setattr(grasp,'world_boxes',lambda model,p,q,a:torch.zeros(*a.shape,1,8,3))
    def geometry(*args,**kwargs):
        return torch.zeros(1,2,dtype=torch.bool),dict(fixed_gap=torch.ones(1,2)*.003,
            moving_gap=torch.ones(1,2)*.003,fixed_normal=torch.zeros(1,2,3),moving_normal=torch.zeros(1,2,3))
    monkeypatch.setattr(grasp,'trajectory_geometry',geometry)
    monkeypatch.setattr(grasp,'original_hand_scene',lambda model,scene:scene)
    good,_=grasp.grasp_route_geometry(None,scene,torch.tensor([0]),p,q,a,p[:,0],p[:,0],
        a[:,0],a[:,0],torch.tensor([2]),.02,lever=None,query_mask=torch.ones(1,2,dtype=torch.bool))
    assert not good.any()


def test_one_failed_candidate_does_not_reject_a_reachable_stance(monkeypatch):
    calls=[]
    def target(case,roots,joints,context,limits,**kwargs):
        x=float(context['position'][0,0,0]);calls.append((x,roots[:,0].tolist()))
        assert 'closure_angle' not in context
        good=(roots[:,0]==1)|(x>.01)
        return dict(valid=good[:,None])
    monkeypatch.setattr(offline,'_qualify_target',target)
    roots=torch.zeros(2,13,dtype=torch.float64);roots[:,0]=torch.tensor([0.,1.]);roots[:,3]=1
    context=dict(position=torch.zeros(1,1,3),quat=torch.tensor([[[1.,0,0,0]]]),
        candidate_positions=torch.tensor([[[0.,0.,1.]],[[.02,0.,1.]]]))
    result=offline.qualify({},roots,torch.zeros(2,6),context,torch.tensor([[-3.,3.]]*6))
    assert result['valid'].tolist()==[[True],[True]]
    assert result['selected_candidate'].tolist()==[[1],[0]]
    assert calls==[(0.,[0.,1.]),(float(context['candidate_positions'][1,0,0]),[0.])]


def test_different_stances_may_choose_different_pitch_and_candidate(monkeypatch):
    def target(case,roots,joints,context,limits,**kwargs):
        x=float(context['position'][0,0,0])
        return dict(valid=((roots[:,0]<.5)&(abs(x)<.01)|(roots[:,0]>.5)&(x>.5))[:,None])
    monkeypatch.setattr(offline,'_qualify_target',target)
    context=dict(position=torch.zeros(1,2,3),quat=torch.tensor([[[1.,0,0,0]]*2]),
        candidate_positions=torch.tensor([[[0.,0,1],[.7,0,1]],[[.02,0,1],[.9,0,1]]]))
    roots=torch.zeros(2,13);roots[1,0]=1
    result=offline.qualify({},roots,torch.zeros(2,6),context,torch.tensor([[-3.,3.]]*6))
    assert result['valid'].tolist()==[[True,False],[False,True]]
    assert result['joint_checked'].tolist()==[[True,False],[True,True]]


def test_horizontal_candidate_draws_never_randomize_height_or_closure(monkeypatch):
    from gr00t.rl.auto_open.stance_table import build
    monkeypatch.setattr(build,'tensor',lambda v:torch.as_tensor(v,dtype=torch.float64))
    fixed=torch.tensor([[[.05,-.01,-.01],[.10,-.01,.01],[.10,-.02,.01]]],dtype=torch.float64)
    model=SimpleNamespace(fixed_triangles=fixed,moving_triangles=fixed+torch.tensor([0.,.03,0.]),
        pivot=torch.zeros(3,dtype=torch.float64),moving_pose=lambda angle:torch.tensor([[1.,0,0,0]],dtype=torch.float64))
    case=dict(handle_height=1.,hinge=[0.,-.6,0.],axle=[0.,0.,1.],robot_side='negative_x')
    context=build.geometry_families(case,model)
    points=context['candidate_positions']
    assert points.shape==(7,5,3)
    torch.testing.assert_close(points[...,2],points[0:1,:,2].expand_as(points[...,2]))
    repeated=build.geometry_families(case,model)
    torch.testing.assert_close(points,repeated['candidate_positions'])
    assert 'closure_angle' not in context
    assert 'capture_lower' not in context and 'adjustment_positions' not in context


def test_endpoint_ik_gate_rejects_precision_and_joint_limit_failures(monkeypatch):
    from gr00t.rl.auto_open.grasp_kinematics import endpoint_inverse
    from gr00t.rl.robot_control import pose_planning
    def solve(p,q,roots,joints,limits):
        pe=torch.zeros(5,1,3);pe[1,0,0]=.0041
        qe=torch.zeros(5,1,3);qe[2,0,0]=.00011
        seeds=torch.zeros(5,1,6);seeds[3,0,0]=3.01;seeds[4,0,0]=torch.nan
        return SimpleNamespace(position_error=pe,orientation_error=qe,arm_joint_positions=seeds)
    monkeypatch.setattr(pose_planning,'solve_pose_grid',solve)
    okay,_=endpoint_inverse(torch.zeros(5,3),torch.tensor([[1.,0,0,0]]*5),
        torch.zeros(5,13),torch.zeros(5,6),torch.tensor([[-3.,3.]]*6))
    assert okay.tolist()==[True,False,False,False,False]


def test_isolated_assembly_requires_complete_results_and_keeps_24_of_25(monkeypatch,tmp_path):
    from gr00t.rl.auto_open.stance_table import build
    import pytest
    config=dict(heights=[1.],motions=['push','pull'],x=[.7],y=[0.],yaw=[0.])
    monkeypatch.setattr(build,'CONFIG',config)
    monkeypatch.setattr(build,'publish_results',lambda:pytest.fail('Isolated assembly must not publish'))
    cases=[dict(motion=mode) for mode in config['motions'] for _ in range(25)]
    for i in range(49):
        np.savez(tmp_path/f'case_{i:02d}_h00.npz',case=i,height=1.,fingerprint='test',
            planning_ok=np.array([i not in (0,25)]))
    with pytest.raises(FileNotFoundError):
        build.assemble(dict(fingerprint='test'),cases,output_dir=tmp_path)
    assert not (tmp_path/'stance_distribution.npz').exists()
    np.savez(tmp_path/'case_49_h00.npz',case=49,height=1.,fingerprint='test',planning_ok=np.array([True]))
    build.assemble(dict(fingerprint='test'),cases,output_dir=tmp_path)
    with np.load(tmp_path/'stance_distribution.npz') as data:
        assert data['passed'].reshape(-1).tolist()==[24,24]
        assert data['rates'].reshape(-1).tolist()==[.96,.96]
