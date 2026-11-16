import torch
from types import SimpleNamespace
from gr00t.rl.pick import side_support,pregrasp_search


def test_lowest_offset_uses_all_rotated_hand_vertices(monkeypatch):
    vertices=torch.tensor([[0.,-.06,0.],[0.,.04,0.],[.1,0.,0.]])
    monkeypatch.setattr(side_support,'open_gripper_vertices',lambda *args:vertices)
    q=torch.tensor([[[2**-.5,2**-.5,0.,0.]]])
    low=side_support.lowest_gripper_offset(q)
    torch.testing.assert_close(low,torch.tensor([[-.06]]))


def test_support_intersection_constructs_the_required_height():
    from gr00t.rl.pick.grip_region import intersect_height
    lower=torch.tensor([[-.04,-.01]])
    upper=torch.tensor([[.04,.01]])
    p=torch.tensor([[[0.,0.,.80],[0.,0.,.80]]])
    width=torch.tensor([[[0.,0.,1.],[0.,0.,1.]]])
    lo,hi=intersect_height(lower,upper,p,width,torch.tensor([[.826,.826]]),torch.tensor([[True,True]]))
    assert lo[0,0]<=hi[0,0] and lo[0,1]>hi[0,1]
    torch.testing.assert_close(p[0,0,2]+lo[0,0],torch.tensor(.826))


def test_no_admissible_side_pose_returns_planning_failure(monkeypatch):
    root=torch.zeros(1,13);root[:,3]=1
    state=dict(root_states=root,ee_pos=torch.zeros(1,3),ee_orn=root[:,3:7],arm_joint_positions=torch.zeros(1,6))
    p=torch.zeros(1,135,3);q=root[:,None,3:7].expand(-1,135,-1);allowed=torch.zeros(1,135,dtype=torch.bool)
    monkeypatch.setattr(pregrasp_search,'pose_candidates',lambda *a,**k:(p,q,allowed))
    monkeypatch.setattr(pregrasp_search,'solve_pose_grid',lambda *a,**k:None)
    class Scene:
        def select(self,rows):return self
    collision=SimpleNamespace(gripper_clearance=lambda g,p,q,**kw:torch.ones(p.shape[:2]))
    path,report=pregrasp_search.search_pregrasp(state,torch.zeros(1,8,3),torch.ones(1,8,dtype=torch.bool),torch.zeros(1),root[:,3:7],{},torch.tensor([[-3.,3.]]*6),collision,Scene(),.02,capacity=32)
    assert not report['pregrasp_position_search_found'].any()
    assert not report['transit_collision_free_route_found'].any()
    assert report['pregrasp_selected_candidate'].tolist()==[-1]
    assert path[2].tolist()==[1]
