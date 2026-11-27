"""Both endpoint-specific distances are 6mm; trajectory admission is separate."""
from types import SimpleNamespace
import torch
from gr00t.rl.auto_open.joint_grasp_endpoint import endpoint_clearances, ENDPOINT_CLEARANCE_M, _tip_faces


def test_shared_palm_distance_is_six_mm_and_panel_is_independently_required(monkeypatch):
    dtype=torch.float64
    identity=torch.tensor([1.,0.,0.,0.],dtype=dtype)
    import gr00t.rl.auto_open.joint_grasp_endpoint as endpoint
    model=SimpleNamespace(pivot=torch.zeros(3,dtype=dtype),moving_pose=lambda a:identity.expand(len(a),4))
    target=object()
    lever=SimpleNamespace(pose=torch.tensor([[10000.,-20000.,0.,1.,0.,0.,0.]],dtype=dtype),root_target_geometry=lambda rows:target)
    def palm_query(geometry,p,q,*,maximum_distance_m):
        assert geometry is target
        assert abs(maximum_distance_m-.0061)<1e-10
        torch.testing.assert_close(p[:,0],torch.tensor([.0001,0.,-.0001,-.0001],dtype=dtype),atol=1e-10,rtol=0)
        return (p.new_tensor(.006)-p[:,0]).float()
    monkeypatch.setattr(endpoint,'root_surface_clearance',palm_query)
    def panel(rows,corners,margin,index):
        assert index==7
        torch.testing.assert_close(margin,torch.full((3,),.006,dtype=dtype))
        return torch.tensor([[True,True],[True,True],[True,True],[False,True]])
    monkeypatch.setattr(endpoint,"tip_panel_clear",lambda model,scene,rows,p,q,a,index:panel(rows,None,p.new_full((3,),ENDPOINT_CLEARANCE_M),index).all(-1))
    positions=lever.pose[:,:3].expand(4,3).clone();positions[:,0]+=torch.tensor([.0001,0.,-.0001,-.0001],dtype=dtype)
    ok,clear,gap=endpoint_clearances(model,SimpleNamespace(panel_clear=panel),torch.zeros(4,dtype=torch.long),positions,identity.expand(4,4),torch.zeros(4,dtype=dtype),lever,7)
    assert ENDPOINT_CLEARANCE_M==.006
    assert ok.tolist()==[False,True,True,False]
    torch.testing.assert_close(gap,torch.tensor([.0059,.006,.0061,.0061],dtype=dtype))


def test_distal_tip_faces_do_not_infer_any_stop_surface():
    # End faces point +X; the pad face points +Z and must remain excluded.
    stop=torch.tensor([[.02,-.01,-.01],[.02,.01,-.01],[.02,0.,.01]])
    tip=stop.clone();tip[:,0]=.10
    pad=torch.tensor([[.04,-.01,0.],[.10,-.01,0.],[.10,.01,0.]])
    tips=_tip_faces(torch.stack((stop,tip,pad)),pad[None],torch.tensor([1.,0.,0.,0.]),torch.zeros(3))
    torch.testing.assert_close(tips,tip[None])


def test_panel_distance_uses_six_mm_without_checking_other_bodies():
    from gr00t.rl.auto_open.joint_grasp_scene import GraspScene
    scene=GraspScene.__new__(GraspScene)
    scene.mesh_groups=[]
    scene.body=torch.tensor([[[0.,0.,0.,1.,0.,0.,0.],[0.,0.,0.,1.,0.,0.,0.]]],dtype=torch.float64)
    axes=torch.eye(3,dtype=torch.float64)[None,None]
    center=torch.zeros(1,1,3,dtype=torch.float64)
    half=torch.tensor([[[.01,1.,1.]]],dtype=torch.float64)
    scene.box_groups=[(0,center,axes,half),(1,center,axes,half*100)]
    signs=torch.tensor([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)],dtype=torch.float64)
    # The inner face is 5.9mm or 6.1mm beyond the panel surface at X=10mm.
    corners=torch.tensor([[[.015901,0.,0.]],[[.016101,0.,0.]]],dtype=torch.float64)[:,:,None,:]+signs[None,None]*.000001
    clear=scene.panel_clear(torch.tensor([0,0]),corners,torch.full((3,),.006,dtype=torch.float64),0)
    assert clear[:,0].tolist()==[False,True]


def test_endpoint_uses_pick_root_query_without_a_reimplementation():
    from gr00t.rl.auto_open import joint_grasp_endpoint as endpoint
    from gr00t.rl.pick.root_clearance import root_surface_clearance
    assert endpoint.root_surface_clearance is root_surface_clearance


def test_tip_query_preserves_original_vertices_through_pose_and_jaw_rotation(monkeypatch):
    from gr00t.rl.auto_open.joint_grasp_endpoint import tip_panel_clear
    from gr00t.rl.robot_control.convex_mesh_collision import OriginalMeshScene
    from gr00t.rl.robot_control.motion_math import _axis_angle_quat
    from gr00t.rl.robot_control.planning_geometry import _quat_rotate

    dtype = torch.float64
    fixed = torch.tensor([[[.02, -.01, -.01], [.025, .01, -.01], [.02, 0., .01]],
                          [[.03, -.01, -.01], [.03, .01, -.01], [.03, 0., .01]]], dtype=dtype)
    moving = fixed[:1] + torch.tensor([.01, .02, .03], dtype=dtype)
    pivot = torch.tensor([.012, -.008, .005], dtype=dtype)
    model = SimpleNamespace(_original_tip_triangles=(fixed, moving), pivot=pivot,
        moving_pose=lambda angle: _axis_angle_quat(
            angle.new_tensor([[0., 1., 0.]]).expand(len(angle), -1), angle))
    positions = torch.tensor([[0., 0., 0.], [1200., -900., .7], [-17., 23., 1.]], dtype=dtype)
    orientations = _axis_angle_quat(torch.tensor([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]], dtype=dtype),
                                   torch.tensor([.3, -.7, 1.1], dtype=dtype))
    angles = torch.tensor([-.8, .2, .6], dtype=dtype)
    rows = torch.tensor([1, 0, 1])
    observed = []

    def inspect(query, owners, corners, margin, panel_index):
        assert query.scene is scene and panel_index == 4
        assert torch.equal(owners, rows)
        assert float(margin) == ENDPOINT_CLEARANCE_M
        vertices = query._vertices(owners, corners)
        for part, original in enumerate(query.spec.parts):
            points = original[None].expand(len(rows), -1, -1)
            if part >= len(fixed):
                points = _quat_rotate(model.moving_pose(angles)[:, None], points) + pivot
            expected = positions[:, None] + _quat_rotate(orientations[:, None], points)
            torch.testing.assert_close(vertices[:, part, :len(original)], expected, atol=1e-10, rtol=0)
        observed.append(True)
        return torch.ones((len(rows), len(query.spec.parts)), dtype=torch.bool)

    scene = object()
    monkeypatch.setattr(OriginalMeshScene, 'panel_clear', inspect)
    # Repeat the query to cover reuse of cached geometry at different poses.
    for offset in (0., .037):
        positions += offset
        assert tip_panel_clear(model, scene, rows, positions, orientations, angles, 4).all()
    assert len(observed) == 2


def test_real_tip_width_passes_nearby_panel_but_still_rejects_inadequate_clearance():
    from gr00t.rl.auto_open.joint_grasp_endpoint import tip_panel_clear
    from gr00t.rl.auto_open.joint_grasp_scene import GraspScene

    dtype = torch.float64
    identity = torch.tensor([1., 0., 0., 0.], dtype=dtype)
    fixed = torch.tensor([[[.02, -.01, -.01], [.02, .01, -.01], [.02, 0., .01]]], dtype=dtype)
    moving = fixed + torch.tensor([0., .1, 0.], dtype=dtype)
    model = SimpleNamespace(_original_tip_triangles=(fixed, moving),
        pivot=torch.zeros(3, dtype=dtype), moving_pose=lambda a: identity.expand(len(a), 4))
    scene = GraspScene.__new__(GraspScene)
    scene.mesh_groups = []
    scene.room = None
    scene.body = torch.tensor([[[0., 0., 0., 1., 0., 0., 0.]]], dtype=dtype)
    scene.box_groups = [(0, torch.tensor([[[.02, -.025, -.005]]], dtype=dtype),
        torch.eye(3, dtype=dtype)[None, None], torch.tensor([[[.005, .002, .04]]], dtype=dtype))]
    # True gaps: 13mm, 3mm, then penetration. The former doubled/shifted tip
    # falsely reached the panel even in the first pose.
    positions = torch.tensor([[0., 0., 0.], [0., -.01, 0.], [0., -.016, 0.]], dtype=dtype)
    clear = tip_panel_clear(model, scene, torch.zeros(3, dtype=torch.long), positions,
                           identity.expand(3, 4), torch.zeros(3, dtype=dtype), 0)
    assert clear.tolist() == [True, False, False]
