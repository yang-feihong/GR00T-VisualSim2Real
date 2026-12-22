"""Geometry/sign and local-only behavior of the AF stow prior."""
import torch

from gr00t.rl.auto_open.retract_guidance import af_retreat_axis, sample_retract_nodes, with_retract_guidance
from gr00t.rl.robot_control.planning_geometry import _quat_rotate


def test_af_normal_uses_actual_asymmetric_tips_and_rotates_with_tool():
    tips = torch.tensor([[[.10, 0., -.015], [.05, 0., .085]],
                         [[.10, .001, -.015], [.05, -.002, .085]]], dtype=torch.float64)
    q = torch.tensor([[1., 0., 0., 0.], [2**-.5, 0., 0., 2**-.5]], dtype=torch.float64)
    local = torch.tensor([[-2., 0., -1.]], dtype=torch.float64) / 5**.5
    direction = af_retreat_axis(tips, q)
    torch.testing.assert_close(direction, _quat_rotate(q, local.expand(2, -1)))
    af = _quat_rotate(q, (tips[:, 1] - tips[:, 0]) * tips.new_tensor([1, 0, 1]))
    torch.testing.assert_close((direction * af).sum(-1), torch.zeros(2, dtype=torch.float64))


def test_af_nodes_augment_general_routes_without_replacing_them(monkeypatch):
    import gr00t.rl.auto_open.retract_guidance as module
    state = dict(ee_pos=torch.zeros(1,3,dtype=torch.float64),
                 ee_orn=torch.tensor([[1.,0.,0.,0.]],dtype=torch.float64),
                 retract_axis=torch.tensor([[-1.,0.,0.]],dtype=torch.float64),
                 retract_transverse=torch.tensor([[0.,0.,1.]],dtype=torch.float64),
                 retract_side=torch.tensor([[0.,1.,0.]],dtype=torch.float64))
    original=torch.ones(1,4,3,dtype=torch.float64)
    orientations=state['ee_orn'][:,None].expand(-1,4,-1)
    monkeypatch.setattr(module,'sample_pose_nodes',lambda *args:(original,orientations))
    positions,quats=sample_retract_nodes(state,state['ee_pos'],state['ee_orn'],None)
    torch.testing.assert_close(positions[:,:4],original)
    torch.testing.assert_close(quats[:,:4],orientations)
    assert (positions[:,4:,0]<0).all()
    torch.testing.assert_close(quats.norm(dim=-1),torch.ones_like(quats[...,0]))


def test_lazy_roadmap_subset_keeps_each_rows_own_guidance(monkeypatch):
    import gr00t.rl.auto_open.retract_guidance as module
    state=dict(ee_pos=torch.tensor([[1.,2.,3.],[4.,5.,6.],[7.,8.,9.]],dtype=torch.float64),
               ee_orn=torch.tensor([[1.,0.,0.,0.],[2**-.5,0.,0.,2**-.5],[0.,0.,0.,1.]],dtype=torch.float64))
    state=with_retract_guidance(state,torch.tensor([-.1,-.4,-.9],dtype=torch.float64))
    def general(local,*args):
        return local['ee_pos'][:,None].expand(-1,4,-1),local['ee_orn'][:,None].expand(-1,4,-1)
    monkeypatch.setattr(module,'sample_pose_nodes',general)
    full=sample_retract_nodes(state,state['ee_pos'],state['ee_orn'],None)
    for rows in (torch.tensor([1]),torch.tensor([2,0])):
        local={key:value[rows] for key,value in state.items()}
        result=sample_retract_nodes(local,local['ee_pos'],local['ee_orn'],None)
        for actual,expected in zip(result,full):
            torch.testing.assert_close(actual,expected[rows])
