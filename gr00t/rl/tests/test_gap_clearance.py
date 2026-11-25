import math
import numpy as np
import pytest
from gr00t.rl.auto_open.gap_clearance import (
    GapSection, canonical_gap_section, polygon_segments, section_distance)
from gr00t.rl.auto_open.gap_recompute.conditions import clearance_conditions, condition_valid


def test_net_gap_is_not_nominal_opening():
    section = canonical_gap_section(.9)
    assert section.measure(-math.asin(.08/.9)) == pytest.approx(.010118753558646708, abs=1e-9)
    for target in (.08, .12, .16, .20):
        angle = section.angle_for_clearance(target)
        assert section.measure(-math.radians(angle)) == pytest.approx(target, abs=1e-9)


def test_missing_sections_overlap_and_containment():
    square = polygon_segments([[0,0],[1,0],[1,1],[0,1]])
    inner = square*.1+.4
    assert section_distance((square,), (inner,)) == 0
    assert section_distance((square,), (square+.5,)) == 0
    assert math.isnan(section_distance((square,), ()))
    with pytest.raises(ValueError, match='Missing'):
        GapSection((square,), ()).angle_for_clearance(.08)
    with pytest.raises(ValueError, match='not reached'):
        canonical_gap_section(.5).angle_for_clearance(.4)


def test_reflected_door_and_nonrectangular_frame():
    panel = polygon_segments([[-.04,0],[0,0],[0,.9],[-.04,.9]])
    frame = polygon_segments([[-.07,.9],[.01,.9],[.01,.94],[.03,.94],[.03,1.2],[-.07,1.2]])
    section = GapSection((panel,), (frame,))
    mirror = np.array([1., -1.])
    reflected = GapSection((panel*mirror,), (frame*mirror,))
    for angle in (5, 12, 25):
        assert section.measure(-math.radians(angle)) == pytest.approx(reflected.measure(math.radians(angle)))


def test_queue_reduces_at_each_widths_own_boundary():
    # A failure before width 1's boundary must not reject that width's suffix.
    angles = np.array([10., 15., 20., 30.])
    field = np.ones((1,2,1,1,4), bool)
    field[0,1,0,0,0] = False
    record = dict(widths_m=np.array([.8,1.]), angles_deg=angles,
                  angle_has_yaw=field, angle_evaluated=np.ones_like(field),
                  body_clear_by_width=np.ones((1,2), bool))
    config = dict(condition_type='free_jamb_clearance_m', starts=1, widths=[.8,1.],
                  condition_start_angles_deg=[[10.,15.]])
    assert condition_valid(record, config).tolist() == [[True]]
    config['condition_start_angles_deg'] = [[10.,12.]]
    with pytest.raises(ValueError, match='absent'):
        condition_valid(record,config)


def test_condition_grid_reaches_all_four_true_widths():
    config = clearance_conditions([.72, .9, 1.25], dict(center_x_m=-.02, depth_m=.10, opening_height_m=1.75))
    for g, angles in zip(config['condition_clearance_m'], config['condition_start_angles_deg']):
        for w, angle in zip([.72,.9,1.25], angles):
            assert canonical_gap_section(w).measure(-math.radians(angle)) == pytest.approx(g, abs=1e-9)


def test_sampler_uses_measured_clearance_not_nominal_or_angle(monkeypatch):
    import torch
    import gr00t.rl.auto_open.gap_stance_sampling as module
    data = dict(condition_type='free_jamb_clearance_m', points=[[.45,.3,-100],[.5,.3,-100]],
                rate_grid_axes=[[.45,.5],[.3],[-100]], train_rates=[1.,1.], condition_clearance_m=[.08,.12,.16,.20],
                train_rates_by_clearance=[[1,0],[0,1],[1,0],[0,1]], terminal_angle_deg=30)
    monkeypatch.setattr(module,'distribution_data',lambda:data)
    draws = torch.tensor([[.5],[.5]])
    sampled = module.sample_gap_stances(draws, start_angle_deg=torch.tensor([20.,20.]),
                                        clearance_m=torch.tensor([.09,.13]))
    assert sampled[:,0,0].tolist() == pytest.approx([.45,.5])


def test_original_usd_cube_surfaces_and_disabled_guides():
    from pxr import Usd, UsdGeom, UsdPhysics, Gf
    from gr00t.rl.auto_open.gap_clearance_scene import gap_section_from_stage
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage,'/Door')
    def cube(path, center, scale, enabled=True):
        shape = UsdGeom.Cube.Define(stage,path)
        shape.AddTranslateOp().Set(Gf.Vec3d(*center))
        shape.AddScaleOp().Set(Gf.Vec3f(*scale))
        UsdPhysics.CollisionAPI.Apply(shape.GetPrim()).CreateCollisionEnabledAttr(enabled)
    cube('/Door/door_panel/panel',(-.02,.45,1),(.02,.45,1))
    cube('/Door/right_frame',(-.02,1.9,1),(.05,1,1))
    cube('/Door/left_frame',(-.02,-1,1),(.05,1,1))
    section = gap_section_from_stage(stage,'/Door',hinge_xy=[0,0],free_direction_xy=[0,1],width_m=.9,height_world_m=1)
    assert section.measure(-math.asin(.08/.9)) == pytest.approx(.010118753558646708, abs=1e-8)
    stage.GetPrimAtPath('/Door/right_frame').GetAttribute('physics:collisionEnabled').Set(False)
    section = gap_section_from_stage(stage,'/Door',hinge_xy=[0,0],free_direction_xy=[0,1],width_m=.9,height_world_m=1)
    assert math.isnan(section.measure(-.2))


def test_runtime_clearance_uses_scene_origin_for_controller_environment(monkeypatch):
    import sys
    from types import SimpleNamespace
    from gr00t.rl.auto_open import gap_clearance_scene as module
    from gr00t.rl.auto_open import gap_stance_sampling
    from gr00t.rl.auto_open.gap_clearance import CONDITION_TYPE
    stage = object()
    usd = SimpleNamespace(get_context=lambda: SimpleNamespace(get_stage=lambda: stage))
    monkeypatch.setitem(sys.modules, 'omni', SimpleNamespace(usd=usd))
    monkeypatch.setitem(sys.modules, 'omni.usd', usd)
    monkeypatch.setattr(gap_stance_sampling, 'distribution_data',
                        lambda: dict(condition_type=CONDITION_TYPE, measurement_height_m=1.))
    sections = []
    def capture(actual_stage, path, **kwargs):
        assert actual_stage is stage
        sections.append((path, kwargs))
        return path
    monkeypatch.setattr(module, 'gap_section_from_stage', capture)
    env = SimpleNamespace(scene=SimpleNamespace(env_origins=np.array([[0., 0., 2.5], [0., 0., 7.]])))
    controllers = [SimpleNamespace(env=env, env_id=i, hinge_world=np.array([0., 0., 0.]),
                   panel_hinge_to_free_direction=np.array([0., 1., 0.]),
                   panel_hinge_to_free_edge=.9, _door_prim_path=lambda i=i: '/Door'+str(i))
                   for i in (1, 0)]
    fsm = SimpleNamespace()
    module.initialize_runtime_clearance(fsm, controllers)
    assert [kwargs['height_world_m'] for _, kwargs in sections] == [8., 3.5]
    assert fsm._gap_clearance_sections == {0: '/Door1', 1: '/Door0'}


@pytest.mark.parametrize('native', [False, True])
def test_frame_role_inherited_by_enabled_children_of_disabled_parent(native):
    from pxr import Usd, UsdGeom, UsdPhysics, Gf
    from gr00t.rl.auto_open.gap_clearance_scene import gap_section_from_stage
    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, '/Door').GetPrim()
    if native:
        root.SetCustomDataByKey('native_cad_mode', 'complete_source_cad_v1')
    frame_path = '/Door/native_jamb' if native else '/Door/root/right_frame'
    parent = UsdGeom.Xform.Define(stage, frame_path).GetPrim()
    if native:
        parent.SetCustomDataByKey('native_cad_role', 'frame')
    UsdPhysics.CollisionAPI.Apply(parent).CreateCollisionEnabledAttr(False)
    def cube(path, center, scale, role=None):
        shape = UsdGeom.Cube.Define(stage, path)
        shape.AddTranslateOp().Set(Gf.Vec3d(*center))
        shape.AddScaleOp().Set(Gf.Vec3f(*scale))
        UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
        if role:
            shape.GetPrim().SetCustomDataByKey('native_cad_role', role)
        return shape
    cube('/Door/door_panel/panel', (-.02,.45,1), (.02,.45,1), 'panel_body' if native else None)
    child = cube(frame_path+'/above', (-.02,1.9,1), (.05,1,1))
    section = gap_section_from_stage(stage, '/Door', hinge_xy=[0,0], free_direction_xy=[0,1], width_m=.9, height_world_m=1)
    assert len(section.frame) == 1
    assert section.measure(-math.asin(.08/.9)) == pytest.approx(.010118753558646708, abs=1e-8)
    UsdPhysics.CollisionAPI(child.GetPrim()).CreateCollisionEnabledAttr(False)
    section = gap_section_from_stage(stage, '/Door', hinge_xy=[0,0], free_direction_xy=[0,1], width_m=.9, height_world_m=1)
    assert not section.frame


def test_archived_earlier_failure_cannot_reject_later_boundary():
    from gr00t.rl.auto_open.gap_recompute.aggregate_clearance import clearance_evidence
    field = np.array([False, True, True]).reshape(1,1,1,1,3)
    record = dict(angle_has_yaw=field, angle_evaluated=np.ones_like(field),
                  angles_deg=np.array([10.,20.,30.]), body_clear_by_width=np.ones((1,1),bool),
                  point_evaluated=np.array([True]))
    yes, no = clearance_evidence(record, dict(starts=1,condition_start_angles_deg=[[15.]]))
    assert not yes.any() and not no.any()


def test_prepare_fixes_one_typical_width(monkeypatch, tmp_path):
    import json
    import sys
    from types import SimpleNamespace
    from gr00t.rl.auto_open.gap_recompute import prepare
    from gr00t.rl.auto_open.gap_clearance import TYPICAL_DOOR_WIDTH_M, WIDTH_POLICY
    (tmp_path/'references.json').write_text(json.dumps([{}]*25))
    base = SimpleNamespace(HERE=tmp_path, fingerprint=lambda:('test',{}),
                           CONFIG=SimpleNamespace(height_nominal_m=1.,height_offsets_m=[0.],
                                                  insertion_lengths_m=[.02]))
    # Even an older builder default cannot silently reintroduce a width sweep.
    builder = SimpleNamespace(base=base, DEFAULT_WIDTHS=[.72,.9,1.25],
                              stance_axes=lambda:(np.array([.45]),np.array([.3]),np.array([-100.])))
    monkeypatch.setattr(prepare.importlib,'import_module',lambda name:builder)
    monkeypatch.setattr(sys,'argv',['prepare','--builder-dir',str(tmp_path),'--output',str(tmp_path/'new')])
    prepare.main()
    config = json.loads((tmp_path/'new/config.json').read_text())
    assert config['widths'] == [TYPICAL_DOOR_WIDTH_M]
    assert config['width_policy'] == WIDTH_POLICY
    assert np.asarray(config['condition_start_angles_deg']).shape == (4,1)
    for g, (angle,) in zip(config['condition_clearance_m'],config['condition_start_angles_deg']):
        assert canonical_gap_section(.9).measure(-math.radians(angle)) == pytest.approx(g,abs=1e-9)


def test_typical_width_prior_keeps_runtime_actual_width(monkeypatch):
    import torch
    import gr00t.rl.auto_open.gap_stance_sampling as module
    data = dict(condition_type='free_jamb_clearance_m', points=[[.45,.3,-100]],train_rates=[1.],
                condition_clearance_m=[.08,.12,.16,.20],train_rates_by_clearance=[[1.]]*4,
                terminal_angle_deg=30, width_policy='typical_offline_actual_runtime',typical_width_m=.9,
                rate_grid_axes=[[.45],[.3],[-100]])
    monkeypatch.setattr(module,'distribution_data',lambda:data)
    sampled = module.sample_gap_stances(torch.tensor([[.5],[.5]]),
        start_angle_deg=torch.tensor([15.,15.]),clearance_m=torch.tensor([.12,.12]),
        width_m=torch.tensor([.72,1.25]))
    assert sampled.shape == (2,1,3)
    assert torch.isfinite(sampled).all()
