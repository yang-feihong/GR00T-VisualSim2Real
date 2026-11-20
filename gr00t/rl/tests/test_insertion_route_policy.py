import torch
from types import SimpleNamespace
from gr00t.rl.auto_open.pull_insert_planning import insertion_nodes,plan_insertion_route


def test_transit_nodes_retain_fk_tilt_and_add_fixed_goal_approaches(monkeypatch):
    from gr00t.rl.robot_control import ee_pose_nodes
    p=torch.zeros(2,128,3,dtype=torch.float64)
    q=torch.tensor([.8,.6,0.,0.],dtype=torch.float64).expand(2,128,4)
    monkeypatch.setattr(ee_pose_nodes,'sample_pose_nodes',lambda *args:(p,q))
    state=dict(panel_normal=torch.tensor([[1.,0,0],[0.,1,0]]),
               panel_tangent=torch.tensor([[0.,1,0],[-1.,0,0]]))
    end=torch.tensor([[1.,2.,3.],[4.,5.,6.]],dtype=torch.float64)
    end_q=torch.tensor([[1.,0,0,0]]*2,dtype=torch.float64)
    pp,qq=insertion_nodes(state,end,end_q,None)
    assert pp.shape==(2,188,3)
    torch.testing.assert_close(qq[:,:128],q)
    torch.testing.assert_close(qq[:,128:],end_q[:,None].expand(-1,60,-1))
    assert ((pp[:,128:]-end[:,None]).norm(dim=-1) <= .151).all()


def test_retry_only_spends_more_work_on_failed_rows_and_preserves_success(monkeypatch):
    from gr00t.rl.robot_control import ee_planning
    calls=[]
    def plan(state,end,end_q,limits,g,c,**kwargs):
        calls.append((end.clone(),kwargs))
        n=len(end)
        p=end[:,None].expand(-1,17,-1).clone()+len(calls)
        q=end_q[:,None].expand(-1,17,-1).clone()
        return p,q,torch.full((n,),2),torch.tensor([True,False]) if n==2 else torch.ones(n,dtype=torch.bool)
    monkeypatch.setattr(ee_planning,'plan_ee_path',plan)
    end=torch.tensor([[1.,2.,3.],[4.,5.,6.]])
    q=torch.tensor([[1.,0,0,0]]*2)
    state=dict(ee_pos=end,ee_orn=q)
    selected=[]
    geometry=SimpleNamespace(select=lambda rows:selected.append(rows) or geometry)
    p,qq,n,found=plan_insertion_route(state,end,q,None,geometry,.02)
    assert found.all() and len(calls)==2
    assert calls[0][1]['edge_budget']==384 and calls[1][1]['edge_budget']==768
    torch.testing.assert_close(calls[1][0],end[1:])
    torch.testing.assert_close(p[0,0],end[0]+1)
    torch.testing.assert_close(p[1,0],end[1]+2)
