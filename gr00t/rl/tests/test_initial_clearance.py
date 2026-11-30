"""Geometry checks for collision-only subtraction, without running physics."""
import numpy as np

from gr00t.rl.vlnverse_doors.initial_clearance import subtract_box


def area(triangles):
    return np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                   triangles[:, 2] - triangles[:, 0]), axis=1).sum() / 2


def test_subtraction_conserves_area_and_removes_interior():
    triangles = np.array([[[-2., -2., 0.], [2., -2., 0.], [2., 2., 0.]],
                          [[-2., -2., 0.], [2., 2., 0.], [-2., 2., 0.]]])
    low, high = np.array([-1., -1., -1.]), np.array([1., 1., 1.])
    outside, removed = subtract_box(triangles, low, high)
    assert np.isclose(removed, 4.)
    assert np.isclose(area(outside), 12.)
    assert subtract_box(outside, low + 1e-6, high - 1e-6) is None


def test_fully_enclosed_collider_has_no_remaining_triangles():
    triangle = np.array([[[0., 0., 0.], [.1, 0., 0.], [0., .1, 0.]]])
    outside, removed = subtract_box(triangle, np.full(3, -1.), np.full(3, 1.))
    assert outside.shape == (0, 3, 3)
    assert np.isclose(removed, .005)


def test_compiled_neighbour_frame_clearance_preserves_panels_and_visible_cad(tmp_path):
    import json
    import pytest
    pytest.importorskip('pxr')
    from pxr import Usd, UsdGeom, UsdPhysics, Vt
    from gr00t.rl.vlnverse_doors.initial_clearance import clear_compiled_frames
    from gr00t.rl.vlnverse_doors.final_selection import INITIAL_CLEARANCE_RULE
    from gr00t.rl.vlnverse_doors.source_geometry import mesh_digest

    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, '/Root').GetPrim()
    root.SetCustomDataByKey('scene_mechanism_paths', Vt.StringArray(['/A', '/B']))
    records = []
    for name, offset in [('A', 0.), ('B', 10.)]:
        owner = UsdGeom.Xform.Define(stage, '/Root/' + name).GetPrim()
        owner.SetCustomDataByKey('scene_mechanism_asset_id', name)
        shape = UsdGeom.Cube.Define(stage, '/Root/' + name + '/source_frame/shape')
        shape.CreateSizeAttr(.5)
        UsdPhysics.CollisionAPI.Apply(shape.GetPrim()).CreateCollisionEnabledAttr(True)
        panel = UsdGeom.Cube.Define(stage, '/Root/' + name + '/door_panel/shape')
        UsdPhysics.RigidBodyAPI.Apply(panel.GetPrim())
        UsdPhysics.CollisionAPI.Apply(panel.GetPrim()).CreateCollisionEnabledAttr(True)
        candidate = tmp_path / (name + '.json')
        candidate.write_text(json.dumps(dict(asset_id=name, initial_clearance=dict(
            rule=INITIAL_CLEARANCE_RULE, geometric_verification_passed=True,
            basis=np.eye(3).tolist(), cut_low=[offset - 1., -1., -1.],
            cut_high=[offset + 1., 1., 1.]))))
        records.append(dict(asset_id=name, native_candidate_result=str(candidate)))
    frame = stage.GetPrimAtPath('/Root/B/source_frame/shape')
    before = mesh_digest(frame)
    original = stage.GetRootLayer().ExportToString()
    audit = clear_compiled_frames(stage, records, verify_only=True)
    assert [(r['target'], r['frame']) for r in audit] == [('A', 'B')]
    assert stage.GetRootLayer().ExportToString() == original
    edits = clear_compiled_frames(stage, records)
    assert [(r['target'], r['frame']) for r in edits] == [('A', 'B')]
    assert mesh_digest(frame) == before
    assert UsdPhysics.CollisionAPI(frame).GetCollisionEnabledAttr().Get() is False
    assert UsdGeom.Imageable(frame).ComputeVisibility() == 'inherited'
    assert UsdPhysics.CollisionAPI(stage.GetPrimAtPath('/Root/A/source_frame/shape')).GetCollisionEnabledAttr().Get()
    for name in ('A', 'B'):
        panel = stage.GetPrimAtPath('/Root/' + name + '/door_panel/shape')
        assert panel.HasAPI(UsdPhysics.RigidBodyAPI)
        assert UsdPhysics.CollisionAPI(panel).GetCollisionEnabledAttr().Get()
    assert clear_compiled_frames(stage, records, verify_only=True) == []
    with pytest.raises(ValueError, match='every registered door'):
        clear_compiled_frames(stage, records[:1])


def test_disjoint_surface_is_not_rewritten():
    triangle = np.array([[[2., 0., 0.], [3., 0., 0.], [2., 1., 0.]]])
    assert subtract_box(triangle, np.full(3, -1.), np.full(3, 1.)) is None


def test_sweep_footprint_clipping_preserves_sloping_surface_height():
    from gr00t.rl.vlnverse_doors.vertical_recovery import _clip_footprint
    footprint = np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])
    polygon = np.array([[-2., -2., -4.], [2., -2., 0.], [2., 2., 4.], [-2., 2., 0.]])
    clipped = _clip_footprint(polygon, footprint)
    np.testing.assert_allclose(clipped[:, 2], clipped[:, 0] + clipped[:, 1], atol=1e-12)
    assert np.isclose(area(np.array([[clipped[0], clipped[1], clipped[2]],
                                    [clipped[0], clipped[2], clipped[3]]])), 4 * np.sqrt(3))


def test_mount_triangle_intersection_including_coplanar_separation():
    from gr00t.rl.vlnverse_doors.mount_recovery import surfaces_intersect
    a = np.array([[[0., 0., 0.], [2., 0., 0.], [0., 2., 0.]]])
    crossing = np.array([[[.2, .2, -1.], [.2, .2, 1.], [.8, .2, 0.]]])
    coplanar_inside = np.array([[[.1, .1, 0.], [.3, .1, 0.], [.1, .3, 0.]]])
    coplanar_outside = np.array([[[1.6, 1.6, 0.], [2., 1.6, 0.], [1.6, 2., 0.]]])
    assert surfaces_intersect(a, crossing)
    assert surfaces_intersect(a, coplanar_inside)
    assert not surfaces_intersect(a, coplanar_outside)


def test_usd_proxy_preserves_visible_mesh_and_parent_transform():
    import pytest
    pytest.importorskip('pxr')
    from pxr import Usd, UsdGeom, UsdPhysics
    from gr00t.rl.vlnverse_doors.initial_clearance import clear_colliders
    from gr00t.rl.vlnverse_doors.source_geometry import mesh_digest
    stage = Usd.Stage.CreateInMemory()
    parent = UsdGeom.Xform.Define(stage, '/Scene')
    parent.AddTranslateOp().Set((3., 4., 0.))
    mesh = UsdGeom.Mesh.Define(stage, '/Scene/Wall')
    mesh.CreatePointsAttr([(-2., -2., 0.), (2., -2., 0.), (2., 2., 0.), (-2., 2., 0.)])
    mesh.CreateFaceVertexCountsAttr([3, 3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 0, 2, 3])
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    before = mesh_digest(mesh.GetPrim())
    edits, inspected = clear_colliders(stage, np.eye(3), np.array([2., 3., -1.]),
                                      np.array([4., 5., 1.]))
    assert inspected == len(edits) == 1
    assert mesh_digest(mesh.GetPrim()) == before
    assert UsdPhysics.CollisionAPI(mesh.GetPrim()).GetCollisionEnabledAttr().Get() is False
    proxy = stage.GetPrimAtPath(edits[0]['collision'])
    assert UsdPhysics.CollisionAPI(proxy).GetCollisionEnabledAttr().Get() is True
    assert UsdGeom.Imageable(proxy).GetVisibilityAttr().Get() == 'invisible'
