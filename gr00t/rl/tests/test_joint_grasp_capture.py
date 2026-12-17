"""Closed enclosure requires actual CAD inside a finite jaw pocket."""
from types import SimpleNamespace
import pytest
import torch
from gr00t.rl.auto_open.grasp_capture import closed_handle_capture,handle_pocket_occupied,closure_is_monotone


def fixture():
    dtype=torch.float64
    fixed=torch.tensor([[[0.,-.03,0.],[.1,-.03,0.],[.1,.03,0.]],
                        [[0.,-.03,0.],[.1,.03,0.],[0.,.03,0.]]],dtype=dtype)
    moving=fixed[:,[0,2,1]].clone();moving[...,2]=.01
    model=SimpleNamespace(fixed_triangles=fixed,moving_triangles=moving,
        fixed_inward_plane=torch.tensor(0.,dtype=dtype),pivot=torch.zeros(3,dtype=dtype),
        moving_pose=lambda angle:angle.new_tensor([1.,0.,0.,0.]).expand(len(angle),4))
    # Two closed-section faces; each crosses y=0, including with no vertex at y=0.
    tri=torch.tensor([[[.04,-.05,.003],[.06,.05,.003],[.04,.05,.007]],
                      [[.04,-.05,.003],[.04,.05,.007],[.06,-.05,.007]]],dtype=dtype)
    lever=SimpleNamespace(root_target_indices=torch.tensor([0]),capture_triangles=tri[None],
        capture_triangle_mask=torch.ones(1,2,dtype=torch.bool),
        pose=torch.tensor([[0.,0.,0.,1.,0.,0.,0.]],dtype=dtype))
    p=torch.zeros(1,3,dtype=dtype);q=torch.tensor([[1.,0.,0.,0.]],dtype=dtype)
    return model,lever,p,q


@pytest.mark.parametrize('shift,closed,expected',[(0.,True,True),(.2,True,False),(0.,False,False)])
def test_thin_section_captured_only_inside_closed_pocket(shift,closed,expected):
    model,lever,p,q=fixture();p[:,0]=shift
    a=torch.tensor([0. if closed else -.1],dtype=p.dtype)
    assert closed_handle_capture(model,lever,torch.tensor([0]),p,q,a,a*0).item()==expected


def test_section_outside_pad_height_or_span_is_rejected():
    model,lever,p,q=fixture()
    lever.capture_triangles[...,2]+=.03
    assert not closed_handle_capture(model,lever,torch.tensor([0]),p,q,p[:,0],p[:,0]).item()
    lever.capture_triangle_mask[:]=False
    assert not closed_handle_capture(model,lever,torch.tensor([0]),p,q,p[:,0],p[:,0]).item()


def test_occupied_open_pocket_is_unreleased_but_not_a_valid_closed_capture():
    model,lever,p,q=fixture()
    angle=torch.tensor([-.01415629405528307],dtype=p.dtype)
    rows=torch.tensor([0])
    assert not closed_handle_capture(model,lever,rows,p,q,angle,angle*0).item()
    assert handle_pocket_occupied(model,lever,rows,p,q,angle).item()
    p[:,0]=.2
    assert not handle_pocket_occupied(model,lever,rows,p,q,angle).item()


def test_cleanup_keeps_single_jaw_bearing_even_with_unavailable_average_point():
    from gr00t.rl.auto_open.joint_grasp_execution import handle_cleanup_state
    model,lever,p,q=fixture();lever.update=lambda state:None;p[:,0]=.2
    fsm=SimpleNamespace(joint_grasp_model=model,joint_grasp_lever=lever)
    state=dict(ee_pos=p,ee_orn=q,gripper_position=torch.tensor([[-.0141563]]),
        handle_finger_contact_forces_w=torch.tensor([[[0.,0.,0.],[-42.55115,52.297287,-90.343666]]]),
        handle_finger_contact_points_w=torch.full((1,2,3),torch.nan))
    bearing,occupied=handle_cleanup_state(fsm,state,torch.tensor([0]))
    assert bearing.item() and not occupied.item()


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_capture_selection_preserves_shuffled_scene_owners(device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    model,lever,p,q=fixture()
    for owner in (model,lever):
        for name,value in vars(owner).items():
            if isinstance(value,torch.Tensor):setattr(owner,name,value.to(device))
    lever.root_target_indices=torch.arange(3,device=device)
    lever.capture_triangles=lever.capture_triangles.repeat(3,1,1,1)
    lever.capture_triangles[1,...,0]+=.2
    lever.capture_triangle_mask=lever.capture_triangle_mask.repeat(3,1)
    lever.pose=lever.pose.repeat(3,1)
    p=p.to(device).repeat(3,1);q=q.to(device).repeat(3,1)
    rows=torch.tensor([2,0,1],device=device)
    angle=torch.tensor([-.0141563,0.,0.],device=device)
    assert closed_handle_capture(model,lever,rows,p,q,angle,angle*0).tolist()==[False,True,False]
    assert handle_pocket_occupied(model,lever,rows,p,q,angle).tolist()==[True,True,False]


def test_open_once_close_without_reopening():
    a=torch.tensor([[0.,-.5,-1.,-.5,0.],[0.,-.5,-1.,-.5,-.6],[-.5,-.2,-.2,0.,0.]])
    assert closure_is_monotone(a,torch.tensor([5,5,5])).tolist()==[True,False,True]
    assert closure_is_monotone(a,torch.tensor([5,4,5])).all()


def test_installer_rejects_reopening_without_publishing_commands():
    from gr00t.rl.auto_open.tensor_stage_planning import GPUStagePlanningMixin
    planner=GPUStagePlanningMixin()
    rejected=[]
    fsm=SimpleNamespace(fail=lambda rows,code:rejected.append((rows.tolist(),code)))
    planner._install_grasp(fsm,torch.tensor([0]),torch.zeros(1,4,3),torch.zeros(1,4,4),
        torch.tensor([[0.,-1.,-.2,-.3]]),torch.tensor([4]))
    assert rejected==[([0],47)]


def test_no_contact_closure_uses_exact_closed_goal():
    from gr00t.rl.auto_open.joint_grasp_lever import LeverSurfaces
    lever=LeverSurfaces.__new__(LeverSurfaces)
    lever.mask=torch.ones(1,1,dtype=torch.bool)
    model=SimpleNamespace(pivot=torch.zeros(3,dtype=torch.float64),
        moving_pose=lambda a:a.new_tensor([1.,0.,0.,0.]).expand(len(a),4),
        moving=SimpleNamespace(query=lambda points,**kwargs:(torch.full(points.shape[:-1],.002,dtype=points.dtype),torch.zeros_like(points))))
    angle,clear=lever._close_local(torch.tensor([0]),model,torch.zeros(1,1,3,dtype=torch.float64),
        torch.tensor([-1.],dtype=torch.float64),torch.zeros(1,dtype=torch.float64))
    assert angle.item()==0
    assert clear.item()  # Still must pass the separate enclosure predicate.


def test_monotone_rule_matches_unchanged_dataset_acceptance():
    import numpy as np
    from gr00t.rl.data_collection.door_acceptance import _grasp_reopens_after_closure
    for values in ([0.,-1.,-.5,0.],[0.,-1.,-.5,-.501]):
        a=torch.tensor([values],dtype=torch.float64)
        accepted=closure_is_monotone(a,torch.tensor([len(values)])).item()
        rejected=_grasp_reopens_after_closure(np.array(['GRASP_HANDLE']*len(values)),a.float().double().numpy()[0])
        assert accepted != rejected


@pytest.mark.parametrize('inside',[True,False])
def test_turn_door_gap_completion_does_not_wait_for_enclosure(inside):
    from gr00t.rl.auto_open.tensor_fsm import TensorDoorFSM
    model,lever,p,q=fixture();p[:,0]=0. if inside else .2
    lever.update=lambda state:None
    fsm=TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.Stage=SimpleNamespace(OPEN_DOOR_WITH_HANDLE=1)
    fsm.mask=lambda stage:torch.ones(1,dtype=torch.bool)
    fsm.device=torch.device('cpu');fsm.hinge_idx=0
    fsm.stage_steps=torch.zeros(1,dtype=torch.long)
    fsm.turn_gap_acceptance_angle=torch.tensor([.12])
    fsm.grasp_capture_seen=torch.ones(1,dtype=torch.bool)
    fsm.joint_grasp_model=model;fsm.joint_grasp_lever=lever;fsm.q_closed=torch.zeros(1)
    fsm._handle_contacts=lambda state,rows:(torch.zeros(1,2,dtype=torch.bool),None,None)
    fsm.record_acceptance=lambda *args,**kwargs:None
    state=dict(ee_pos=p,ee_orn=q,gripper_position=torch.zeros(1,1),
        door_joint_position=torch.tensor([[.15]]),door_joint_velocity=torch.zeros(1,1))
    assert fsm.advance_open_door_with_handle(state).tolist()==[0]
