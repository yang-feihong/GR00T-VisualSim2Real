"""Small endpoint banks isolate target publication, timing and scene ownership."""
import torch


def install_abstract_hand_scene_adapter(monkeypatch):
    """Adapt legacy geometry-less control fixtures, retaining real mesh tests."""
    from gr00t.rl.auto_open import joint_grasp, joint_grasp_execution
    original=joint_grasp.original_hand_scene
    def scene_for_fixture(model,scene):
        return original(model,scene) if hasattr(model,'original_mesh_spec') else scene
    monkeypatch.setattr(joint_grasp_execution,'original_hand_scene',scene_for_fixture)


def install_endpoint_bank(monkeypatch,positions,angle=-.2):
    from gr00t.rl.auto_open import joint_grasp as planner,joint_grasp_endpoint as endpoint
    install_abstract_soft_region(monkeypatch)
    # These timing/ownership fixtures encode abstract scenes, not hand meshes.
    monkeypatch.setattr(planner,"original_hand_scene",lambda model,scene:scene)
    from gr00t.rl.auto_open import ee_initial_route,grasp_routes
    def abstract_route(start,start_q,end,end_q,initial,opened,closed,*,dt,capacity):
        return grasp_routes.sample_grasp_route(start,start_q,end,end_q,initial,opened,closed,0,dt=dt,capacity=capacity)
    monkeypatch.setattr(ee_initial_route,'initial_grasp_route',abstract_route)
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


def skip_configuration_search(monkeypatch):
    """Isolate the historical Cartesian fallback in its component tests."""
    from gr00t.rl.auto_open import grasp_connection_search
    def unavailable(start,start_q,end,end_q,*args,capacity,**kwargs):
        n=len(start);zero=torch.zeros(n,device=start.device,dtype=torch.long)
        return (start[:,None].expand(n,capacity,3).clone(),
                start_q[:,None].expand(n,capacity,4).clone(),start.new_zeros(n,capacity),
                zero+1,zero.bool(),dict(attempts=zero,inverse_routes=zero,geometry_routes=zero,
                    inverse_queries=zero,geometry_queries=zero,selected=zero-1))
    monkeypatch.setattr(grasp_connection_search,'search_configuration_connections',unavailable)
    install_abstract_soft_region(monkeypatch)


def install_abstract_soft_region(monkeypatch):
    """Control-flow fixtures have no CAD; real soft-region tests stay separate."""
    from gr00t.rl.auto_open import gripper_soft_region
    from importlib import import_module
    # The optimizer keeps its own module-level CAD adapter binding. Import it
    # before patching this scoring-only stub, so test order cannot retain the
    # stub after monkeypatch restores the original module attribute.
    import_module('gr00t.rl.auto_open.ee_gradient_route')
    class AbstractSoft:
        def __init__(self,*args,**kwargs):self.rows=args[2]
        def distance(self,p,q,a):return p.new_full(p.shape[:2],.08)
    monkeypatch.setattr(gripper_soft_region,'GripperSoftRegion',AbstractSoft)
    from gr00t.rl.auto_open import gripper_soft_objective
    monkeypatch.setattr(gripper_soft_objective,'published_body_gaps',
        lambda model,lever,rows,p,q,a,length:p.new_full((*p.shape[:2],2),.08))
