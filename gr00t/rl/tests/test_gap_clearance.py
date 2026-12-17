import math
import numpy as np
import pytest
import torch
from gr00t.rl.auto_open.gap_clearance import (
    GapSection, canonical_gap_section, polygon_segments)
from gr00t.rl.auto_open.gap_recompute.conditions import clearance_conditions, condition_valid



def _backend(sections):
    if not torch.cuda.is_available():
        pytest.skip("Door-gap geometry requires CUDA")
    from gr00t.rl.auto_open.gap_clearance_gpu import GapClearanceGPU
    return GapClearanceGPU(sections)


def _measure(section, angle):
    backend = _backend([section])
    return backend.measure(torch.tensor([angle], device=backend.device),
                           torch.zeros(1, dtype=torch.long, device=backend.device)).item()


def _inverse(section, target, *, direction=-1, max_angle_deg=30.):
    backend = _backend([section])
    angle = backend.angles_for_clearance(
        torch.tensor([target], device=backend.device),
        torch.zeros(1, dtype=torch.long, device=backend.device),
        torch.tensor([direction], device=backend.device), max_angle_deg=max_angle_deg)
    return math.degrees(angle.item())

def test_net_gap_is_not_nominal_opening():
    section = canonical_gap_section(.9)
    assert _measure(section, -math.asin(.08/.9)) == pytest.approx(.010118753558646708, abs=1e-6)
    for target in (.08, .12, .16, .20):
        angle = _inverse(section, target)
        assert _measure(section, -math.radians(angle)) == pytest.approx(target, abs=1e-6)


@pytest.mark.parametrize('direction', [-1, 1])
def test_gap_cap_and_inverse_with_distant_jamb(direction):
    # The geometric distance is large, so only the new cap limits these queries.
    section = canonical_gap_section(.9)
    section = GapSection(section.panel, tuple(p + [0., 2.] for p in section.frame),
                         width_m=.9, thickness_m=.04)
    backend = _backend([section])
    angles = torch.tensor([0., .02, .1, .2], device=backend.device) * direction
    rows = torch.zeros(4, dtype=torch.long, device=backend.device)
    result = backend.measure(angles, rows)
    torch.testing.assert_close(result, torch.tensor([0., 0., .05, .14], device=backend.device))
    target = .10
    angle = math.radians(_inverse(section, target, direction=direction))
    assert angle == pytest.approx((target + .04)/.9, abs=1e-6)
    assert _measure(section, direction*angle) == pytest.approx(target, abs=1e-6)


@pytest.mark.parametrize('field,value', [('width_m', 0.), ('thickness_m', -.01),
                                        ('width_m', float('nan'))])
def test_invalid_cap_dimensions(field, value):
    sizes = dict(width_m=.9, thickness_m=.04)
    sizes[field] = value
    with pytest.raises(ValueError, match='width and full thickness'):
        GapSection((), (), **sizes)


@pytest.mark.parametrize('native', [False, True])
def test_panel_cap_dimensions_use_full_body_and_exclude_handle_and_shaft(native):
    from pxr import Usd, UsdGeom, UsdPhysics, Gf
    from gr00t.rl.auto_open.gap_clearance_scene import gap_section_from_stage
    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, '/Door').GetPrim()
    if native:
        root.SetCustomDataByKey('native_cad_mode', 'complete_source_cad_v1')
    def cube(path, center, half, role):
        if native:
            # Native CAD assets use authored meshes rather than DoorMan cubes.
            shape = UsdGeom.Mesh.Define(stage, path)
            shape.CreatePointsAttr([Gf.Vec3f(x, y, z)
                                    for x in (-1., 1.) for y in (-1., 1.) for z in (-1., 1.)])
            faces = [[0,1,3],[0,3,2],[4,6,7],[4,7,5],[0,4,5],[0,5,1],
                     [2,3,7],[2,7,6],[0,2,6],[0,6,4],[1,5,7],[1,7,3]]
            shape.CreateFaceVertexCountsAttr([3]*len(faces))
            shape.CreateFaceVertexIndicesAttr(np.asarray(faces).flatten().tolist())
        else:
            shape = UsdGeom.Cube.Define(stage, path)
        shape.AddTranslateOp().Set(Gf.Vec3d(*center))
        shape.AddScaleOp().Set(Gf.Vec3f(*half))
        UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
        if native:
            shape.GetPrim().SetCustomDataByKey('native_cad_role', role)
    panel_path = '/Door/cad/body' if native else '/Door/door_panel/panel'
    cube(panel_path+'/base', (0., .45, 1.), (.02, .45, 1.), 'panel_body')
    # Thick region lies above the measurement plane, but must still set the cap.
    cube(panel_path+'/thick', (0., .45, 1.8), (.06, .3, .1), 'panel_body')
    cube('/Door/door_panel/handle', (1., 2., 1.), (.3, .3, .3), 'handle')
    cube('/Door/door_panel/handle_axis', (-1., 2., 1.), (.3, .3, .3), 'handle_shaft')
    cube('/Door/right_frame', (0., 1.9, 1.), (.05, 1., 1.), 'frame')
    section = gap_section_from_stage(stage, '/Door', hinge_xy=[0., 0.],
        free_direction_xy=[0., 1.], width_m=1.1, height_world_m=1.)
    assert section.width_m == pytest.approx(.9)
    assert section.thickness_m == pytest.approx(.12)
    assert len(section.panel) == 1


def test_missing_sections_overlap_and_containment():
    square = polygon_segments([[0,0],[1,0],[1,1],[0,1]])
    inner = square*.1+.4
    assert _measure(GapSection((square,), (inner,), width_m=1., thickness_m=1.), 0.) == 0
    assert _measure(GapSection((square,), (square+.5,), width_m=1., thickness_m=1.), 0.) == 0
    assert math.isnan(_measure(GapSection((square,), (), width_m=1., thickness_m=1.), 0.))
    assert math.isnan(_measure(GapSection((), (), width_m=.9, thickness_m=.04), 0.))
    with pytest.raises(ValueError, match='Missing'):
        _inverse(GapSection((square,), (), width_m=1., thickness_m=1.), .08)
    with pytest.raises(ValueError, match='not reached'):
        _inverse(canonical_gap_section(.5), .4)


def test_reflected_door_and_nonrectangular_frame():
    panel = polygon_segments([[-.04,0],[0,0],[0,.9],[-.04,.9]])
    frame = polygon_segments([[-.07,.9],[.01,.9],[.01,.94],[.03,.94],[.03,1.2],[-.07,1.2]])
    section = GapSection((panel,), (frame,), width_m=.9, thickness_m=.04)
    mirror = np.array([1., -1.])
    reflected = GapSection((panel*mirror,), (frame*mirror,), width_m=.9, thickness_m=.04)
    for angle in (5, 12, 25):
        assert _measure(section, -math.radians(angle)) == pytest.approx(_measure(reflected, math.radians(angle)))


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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_condition_grid_reaches_all_four_true_widths():
    config = clearance_conditions([.72, .9, 1.25], dict(center_x_m=-.02, depth_m=.10, opening_height_m=1.75))
    for g, angles in zip(config['condition_clearance_m'], config['condition_start_angles_deg']):
        for w, angle in zip([.72,.9,1.25], angles):
            assert _measure(canonical_gap_section(w), -math.radians(angle)) == pytest.approx(g, abs=1e-6)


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
    assert _measure(section, -math.asin(.08/.9)) == pytest.approx(.010118753558646708, abs=1e-6)
    stage.GetPrimAtPath('/Door/right_frame').GetAttribute('physics:collisionEnabled').Set(False)
    section = gap_section_from_stage(stage,'/Door',hinge_xy=[0,0],free_direction_xy=[0,1],width_m=.9,height_world_m=1)
    assert math.isnan(_measure(section, -.2))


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
                   panel_hinge_to_free_edge=.9, panel_half_thickness=.02, _door_prim_path=lambda i=i: '/Door'+str(i))
                   for i in (1, 0)]
    from gr00t.rl.auto_open import gap_clearance_gpu
    monkeypatch.setattr(gap_clearance_gpu, "GapClearanceGPU",
                        lambda sections, device: SimpleNamespace(sections=tuple(sections)))
    fsm = SimpleNamespace(device="cuda")
    module.initialize_runtime_clearance(fsm, controllers)
    assert [kwargs['height_world_m'] for _, kwargs in sections] == [8., 3.5]
    assert fsm.gap_clearance.sections == ('/Door1', '/Door0')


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
    assert _measure(section, -math.asin(.08/.9)) == pytest.approx(.010118753558646708, abs=1e-6)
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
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
        assert _measure(canonical_gap_section(.9), -math.radians(angle)) == pytest.approx(g,abs=1e-6)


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


@pytest.mark.parametrize('pull,extra,target', [(False,0.,.02),(False,.02,.04),
                                              (True,0.,.10),(True,.02,.12)])
@pytest.mark.parametrize('direction', [-1,1])
def test_handle_opening_target_inverts_real_section_for_push_and_pull(pull,extra,target,direction):
    section = canonical_gap_section(.9)
    if direction == 1:
        mirror = np.array([1.,-1.])
        section = GapSection(tuple(p*mirror for p in section.panel),
                             tuple(p*mirror for p in section.frame),
                             width_m=section.width_m, thickness_m=section.thickness_m)
    assert (.10 if pull else .02) + extra == pytest.approx(target)
    angle = math.radians(_inverse(section, target, direction=direction, max_angle_deg=90.))
    assert _measure(section, direction*angle) == pytest.approx(target, abs=1e-6)



@pytest.mark.parametrize("random_bound", [0., .02])
@pytest.mark.parametrize("pull,base", [(False,.02),(True,.10)])
def test_handle_opening_initialization_uses_cached_sections_and_seed_noise(pull,base,random_bound):
    from types import SimpleNamespace
    from gr00t.rl.auto_open.gap_clearance_scene import initialize_turn_gap_targets
    from gr00t.rl.auto_open.target_noise import EpisodeTargetNoise, SemanticTargetNoiseConfig
    import torch
    config = SemanticTargetNoiseConfig(turn_gap_extra_clearance_m=random_bound)
    controllers=[SimpleNamespace(target_noise=EpisodeTargetNoise(seed,config),hinge_axis_sign=-1)
                 for seed in (5,17)]
    sections={i:canonical_gap_section(.9) for i in range(2)}
    backend = _backend(list(sections.values()))
    fsm=SimpleNamespace(device=backend.device,pull_door=pull,gap_clearance=backend,
                        hinge_axis_sign=torch.full((2,), -1., device=backend.device))
    initialize_turn_gap_targets(fsm,controllers)
    torch.testing.assert_close(fsm.turn_gap_minimum_clearance,
        torch.full((2,),base-.02,device=backend.device))
    original=fsm.turn_gap_angle.clone()
    for i,c in enumerate(controllers):
        extra=c.target_noise.positive_margin('turn_gap_extra_clearance_m',random_bound)
        assert 0 <= extra <= random_bound
        assert fsm.turn_gap_acceptance_clearance[i].item() == pytest.approx(base+extra)
        assert _measure(sections[i], -fsm.turn_gap_acceptance_angle[i].item()) == pytest.approx(base+extra,abs=1e-6)
        assert fsm.turn_gap_angle[i] > fsm.turn_gap_acceptance_angle[i]
        assert fsm.turn_gap_clearance[i].item() == pytest.approx(base+.04)
        assert _measure(sections[i], -fsm.turn_gap_angle[i].item()) == pytest.approx(base+.04,abs=1e-6)
    initialize_turn_gap_targets(fsm,controllers)
    assert torch.equal(fsm.turn_gap_angle,original)


def test_gpu_backend_interleaved_rows_empty_and_invalid_queries():
    section = canonical_gap_section(.9)
    backend = _backend([section, canonical_gap_section(.7), GapSection((), (), width_m=.9, thickness_m=.04)])
    angles = torch.tensor([-.2, -.1, -.2, .1, float('nan'), .1, .1], device=backend.device)
    rows = torch.tensor([1, 0, 1, 2, 0, -1, 3], device=backend.device)
    result = backend.measure(angles, rows)
    assert result[0] == result[2]
    assert result[1].item() == pytest.approx(_measure(section, -.1), abs=1e-6)
    assert torch.isnan(result[3:]).all()
    empty = backend.measure(angles[:0], rows[:0])
    assert empty.shape == (0,) and empty.device == backend.device
    with pytest.raises(ValueError, match='CUDA device'):
        backend.measure(angles.cpu(), rows.cpu())


def test_gpu_backend_world_translation_and_nondefault_stream():
    base = canonical_gap_section(.9)
    origin = np.array([200., -150.])
    translated = GapSection(tuple(p+origin for p in base.panel),
                            tuple(p+origin for p in base.frame), tuple(origin),
                            width_m=base.width_m, thickness_m=base.thickness_m)
    backend = _backend([base, translated])
    stream = torch.cuda.Stream(device=backend.device)
    with torch.cuda.stream(stream):
        angles = torch.full((2,), -.2, device=backend.device)
        result = backend.measure(angles, torch.arange(2, device=backend.device))
    stream.synchronize()
    torch.testing.assert_close(result[0], result[1], atol=1e-6, rtol=0.)


def test_gpu_backend_does_not_fallback_to_cpu():
    from gr00t.rl.auto_open.gap_clearance_gpu import GapClearanceGPU
    with pytest.raises(ValueError, match='CUDA device'):
        GapClearanceGPU([canonical_gap_section(.9)], device='cpu')


def test_mixed_inverse_reports_only_unmeasurable_and_unreachable_rows():
    section = canonical_gap_section(.9)
    backend = _backend([section, GapSection(section.panel, (), width_m=section.width_m, thickness_m=section.thickness_m), section])
    device = backend.device
    angles = backend.angles_for_clearance(
        torch.tensor([.08, .08, 2.], device=device),
        torch.arange(3, device=device),
        -torch.ones(3, device=device), max_angle_deg=30., allow_unreachable=True)
    assert torch.isfinite(angles[0])
    assert torch.isnan(angles[1:]).all()
    assert backend.measure(angles[:1].neg(), torch.zeros(1, device=device, dtype=torch.long)).item() == pytest.approx(.08, abs=1e-6)
