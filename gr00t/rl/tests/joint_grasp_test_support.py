"""Small endpoint banks isolate target publication, timing and scene ownership."""
import torch


def install_abstract_hand_scene_adapter(monkeypatch):
    """Adapt legacy geometry-less control fixtures, retaining real mesh tests."""
    from gr00t.rl.auto_open import joint_grasp, grasp_feedback, joint_grasp_execution
    original=joint_grasp.original_hand_scene
    def scene_for_fixture(model,scene):
        return original(model,scene) if hasattr(model,'original_mesh_spec') else scene
    monkeypatch.setattr(grasp_feedback,'original_hand_scene',scene_for_fixture)
    monkeypatch.setattr(joint_grasp_execution,'original_hand_scene',scene_for_fixture)


def install_endpoint_bank(monkeypatch,positions,angle=-.2):
    from gr00t.rl.auto_open import joint_grasp as planner,joint_grasp_endpoint as endpoint
    from gr00t.rl.auto_open import grasp_routes
    # These timing/ownership fixtures encode abstract scenes, not hand meshes.
    monkeypatch.setattr(planner,"original_hand_scene",lambda model,scene:scene)
    def no_detour(state,rows,state_rows,model,scene,start,start_q,end,end_q,initial,opened,closed,joint_ids,limits,*,dt,capacity):
        p,q,a,length=grasp_routes.sample_grasp_route(start,start_q,end,end_q,initial,opened,closed,0,dt=dt,capacity=capacity)
        return p,q,a,length,torch.zeros(len(rows),device=rows.device,dtype=torch.bool)
    monkeypatch.setattr(grasp_routes,"plan_grasp_detour",no_detour)
    checked=[]
    def solve(model,scene,lever,rows,center,q,free,half,radius,opened,closed,normal,panel):
        p=positions.to(center).float().double().clone()
        n,k=p.shape[:2];orient=q[:,None].expand(n,k,4).float().double().clone()
        a=center.new_full((n,k),angle).float().double()
        env=rows[:,None].expand(n,k).reshape(-1)
        boxes=planner.world_boxes(model,p.reshape(-1,3),orient.reshape(-1,4),a.reshape(-1))
        valid=scene.clear(env,boxes,center.new_full((3,),.003)).all(-1).reshape(n,k)
        checked.append((p.clone(),orient.clone(),a.clone()))
        return p,orient,a,valid,torch.ones_like(valid),center.new_full((n,k),.01)
    monkeypatch.setattr(endpoint,'solve_grasp_endpoints',solve)
    def geometry(model,scene,rows,p,q,a,*args,**kwargs):
        n,t=a.shape;boxes=planner.world_boxes(model,p,q,a)
        good=scene.clear(rows[:,None].expand(n,t).reshape(-1),boxes.reshape(n*t,-1,8,3),p.new_full((3,),.003)).all(-1).reshape(n,t)
        return good,dict(fixed_gap=torch.zeros_like(a),moving_gap=torch.zeros_like(a))
    monkeypatch.setattr(planner,'trajectory_geometry',geometry)
    return checked
