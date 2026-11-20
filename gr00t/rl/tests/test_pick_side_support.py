import torch
from types import SimpleNamespace
from gr00t.rl.pick import side_support,pregrasp_search


def test_lowest_offset_uses_all_rotated_hand_vertices(monkeypatch):
    vertices=torch.tensor([[0.,-.06,0.],[0.,.04,0.],[.1,0.,0.]])
    monkeypatch.setattr(side_support,'open_gripper_vertices',lambda *args:vertices)
    q=torch.tensor([[[2**-.5,2**-.5,0.,0.]]])
    low=side_support.lowest_gripper_offset(q)
    torch.testing.assert_close(low,torch.tensor([[-.06]]))




def test_no_admissible_side_pose_returns_planning_failure(monkeypatch):
    root=torch.zeros(1,13);root[:,3]=1
    state=dict(root_states=root,ee_pos=torch.zeros(1,3),ee_orn=root[:,3:7],arm_joint_positions=torch.zeros(1,6))
    p=torch.zeros(1,pregrasp_search.CANDIDATE_COUNT,3);q=root[:,None,3:7].expand(-1,pregrasp_search.CANDIDATE_COUNT,-1);allowed=torch.zeros(1,pregrasp_search.CANDIDATE_COUNT,dtype=torch.bool)
    from gr00t.rl.tests.pick_search_test_support import install_pose_bank
    install_pose_bank(monkeypatch,p,q,allowed)
    monkeypatch.setattr(pregrasp_search,'solve_pose_grid',lambda *a,**k:None)
    class Scene:
        def select(self,rows):return self
    collision=SimpleNamespace(gripper_clearance=lambda g,p,q,**kw:torch.ones(p.shape[:2]))
    path,report=pregrasp_search.search_pregrasp(state,torch.zeros(1,8,3),torch.ones(1,8,dtype=torch.bool),torch.zeros(1),root[:,3:7],{},torch.tensor([[-3.,3.]]*6),collision,Scene(),.02,capacity=32)
    assert not report['pregrasp_position_search_found'].any()
    assert not report['transit_collision_free_route_found'].any()
    assert report['pregrasp_selected_candidate'].tolist()==[-1]
    assert path[2].tolist()==[1]
