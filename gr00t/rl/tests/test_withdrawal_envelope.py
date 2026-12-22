from types import SimpleNamespace as NS
import torch
from gr00t.rl.auto_open.withdrawal_envelope import return_cover,handle_return_envelope,MAX_RETURN_POSES


def test_chord_margin_covers_every_intervening_hinge_angle():
    angle=torch.tensor([0.,.15,-.7,3.],dtype=torch.float64)
    radius=torch.tensor([.6,.5,.8,.4],dtype=torch.float64)
    fractions,slack=return_cover(angle,radius)
    assert len(fractions)<=MAX_RETURN_POSES
    t=torch.linspace(0,1,257,dtype=torch.float64)
    def points(frac):
        a=angle[:,None]*frac
        return radius[:,None,None]*torch.stack((a.cos(),a.sin()),-1)
    trajectory=points(t);sampled=points(fractions)
    distance=(trajectory[:,:,None]-sampled[:,None]).norm(dim=-1).amin(-1)
    assert (distance<=slack[:,None]+1e-12).all()
    assert slack[0]==0


def test_closed_pose_is_reconstructed_from_live_pose_without_mutating_it():
    angle=torch.tensor([.2],dtype=torch.float64)
    pose=torch.tensor([[float(angle.cos()),float(angle.sin()),1.,float((angle/2).cos()),0.,0.,float((angle/2).sin())]],dtype=torch.float64)
    lever=NS(pose=pose,points=pose.new_tensor([[[.1,0.,0.]]]))
    fsm=NS(hinge_world=pose.new_zeros(1,3),hinge_axis_sign=pose.new_ones(1),hinge_idx=0,handle_joint_idx=1)
    state=dict(door_joint_position=pose.new_tensor([[.2,.1]]))
    before=pose.clone();targets,slack=handle_return_envelope(lever,fsm,state,torch.tensor([0]))
    torch.testing.assert_close(targets[-1].pose,pose.new_tensor([[1.,0.,1.,1.,0.,0.,0.]]),atol=1e-12,rtol=1e-12)
    assert len(targets)+1<=MAX_RETURN_POSES
    assert slack>=2*.1*torch.sin(pose.new_tensor(.1/2))
    assert targets[-1].points.data_ptr()==lever.points.data_ptr()
    assert torch.equal(lever.pose,before)
