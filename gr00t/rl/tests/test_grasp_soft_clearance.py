"""Outer clearance is a path cost; original grasp/physical gates stay hard."""
from types import SimpleNamespace
import torch


def test_path_admission_keeps_penetration_and_scene_checks_without_outer_gate(monkeypatch):
    import gr00t.rl.auto_open.joint_grasp as g
    monkeypatch.setattr(g,'original_hand_scene',lambda model,scene:scene)
    monkeypatch.setattr(g,'world_boxes',lambda model,p,q,a:p.new_zeros((*a.shape,1,8,3)))
    scene=SimpleNamespace(clear=lambda rows,boxes,margin:torch.tensor([[True],[True],[True],[False]]))
    def gaps(rows,model,p,q,a,**kwargs):
        assert not kwargs.get('return_non_inner')
        normal=p.new_tensor([0.,0.,1.]).expand(len(p),3)
        return p.new_tensor([-.0004,-.0006,0.,0.]),p.new_tensor([0.,0.,-.0006,0.]),normal,-normal
    p=torch.zeros(1,4,3);q=p.new_tensor([1.,0.,0.,0.]).expand(1,4,4);a=torch.zeros(1,4)
    valid,_=g._trajectory_geometry_chunk(None,scene,torch.tensor([0]),p,q,a,None,None,None,None,
        lever=SimpleNamespace(gaps=gaps))
    assert valid.tolist()==[[True,False,False,False]]


def test_goal_solver_does_not_query_margin_or_move_goal_for_it(monkeypatch):
    import gr00t.rl.auto_open.joint_grasp_endpoint as e
    import gr00t.rl.auto_open.joint_grasp as g
    import gr00t.rl.auto_open.grasp_capture as capture
    n=7;dtype=torch.float64
    monkeypatch.setattr(e,'lateral_endpoint_offsets',lambda *args:(
        torch.zeros(1,n,dtype=dtype),torch.ones(1,n,dtype=torch.bool),torch.tensor([-.04,.04],dtype=dtype)))
    monkeypatch.setattr(e,'_panel_at_tips',lambda model,scene,rows,p,*args:p.new_zeros(len(p)))
    monkeypatch.setattr(e,'tip_panel_clear',lambda model,scene,rows,*args:torch.ones(len(rows),dtype=torch.bool))
    monkeypatch.setattr(e,'root_surface_clearance',lambda target,p,q,**kwargs:p.new_full((len(p),),.0061))
    monkeypatch.setattr(e,'endpoint_clearances',lambda model,scene,rows,p,*args:(
        torch.ones(len(p),dtype=torch.bool),torch.ones(len(p),dtype=torch.bool),p.new_full((len(p),),.0061)))
    monkeypatch.setattr(e,'original_scene',lambda model,scene:scene)
    monkeypatch.setattr(g,'world_boxes',lambda model,p,q,a:p.new_zeros((len(p),1,8,3)))
    monkeypatch.setattr(g,'lever_end_reserves',lambda model,center,p,*args:(p.new_full((len(p),),.03),p.new_full((len(p),),.02)))
    monkeypatch.setattr(capture,'closed_handle_capture',lambda model,lever,rows,*args,**kwargs:torch.zeros(len(rows),dtype=torch.bool))
    calls=[]
    def gaps(rows,model,p,q,a,**kwargs):
        assert not kwargs.get('return_non_inner') and not kwargs.get('return_outer_gradient')
        calls.append(kwargs)
        normal=p.new_tensor([0.,0.,1.]).expand(len(p),3);gap=p.new_zeros(len(p))
        if kwargs.get('return_points'):
            points=p.new_tensor([[0.,0.,-.01],[0.,0.,.01]]).expand(len(p),2,3)
            return gap,gap,normal,-normal,points
        return gap,gap,normal,-normal
    lever=SimpleNamespace(pose=torch.tensor([[0.,0.,0.,1.,0.,0.,0.]],dtype=dtype),
        points=torch.zeros(1,1,3,dtype=dtype),mask=torch.ones(1,1,dtype=torch.bool),
        root_target_geometry=lambda rows:None,gaps=gaps,
        align_height_and_close=lambda rows,model,p,q,opened,closed:(p,closed,torch.ones(len(p),dtype=torch.bool)),
        close_at_pose=lambda rows,model,p,q,opened,closed:(closed,torch.ones(len(p),dtype=torch.bool)))
    scene=SimpleNamespace(clear=lambda rows,boxes,margin:torch.ones(len(rows),1,dtype=torch.bool))
    model=SimpleNamespace(fixed_inward_plane=-.01)
    p,q,a,valid,_,_=e.solve_grasp_endpoints(model,scene,lever,torch.tensor([0]),
        torch.zeros(1,3,dtype=dtype),torch.tensor([[1.,0.,0.,0.]],dtype=dtype),
        torch.tensor([[0.,1.,0.]],dtype=dtype),torch.tensor([.1],dtype=dtype),torch.tensor([.01],dtype=dtype),
        torch.tensor([-1.],dtype=dtype),torch.tensor([0.],dtype=dtype),torch.tensor([[-1.,0.,0.]],dtype=dtype),0)
    assert valid.all() and len(calls)==4
    torch.testing.assert_close(p,torch.tensor([[[0.,0.,.01]]],dtype=dtype).expand_as(p),atol=1.e-8,rtol=0)


def test_unavoidable_terminal_penalty_does_not_move_endpoints_or_other_knots():
    from gr00t.rl.auto_open.grasp_clearance_planning import wall_knot_step
    p=torch.zeros(1,65,3);a=torch.zeros(1,65);gap=torch.zeros(1,65)
    gradient=torch.zeros_like(p);gradient[...,1]=1
    def update(gap):return wall_knot_step(p,a,gap,gradient,torch.zeros_like(a),torch.tensor([-1.]),torch.tensor([0.]))
    first=update(gap)
    gap[:,[0,-1]]=-1000
    second=update(gap)
    for x,y in zip(first,second):torch.testing.assert_close(x,y)
    torch.testing.assert_close(first[0][:,[0,-1]],p[:,[0,-1]])
    torch.testing.assert_close(first[1][:,[0,-1]],a[:,[0,-1]])
