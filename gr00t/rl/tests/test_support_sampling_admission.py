import json

import numpy as np
import pytest
from shapely.geometry import box

from gr00t.rl.scene.support_sampling_geometry import square_coverage, close_floor_seams
from gr00t.rl.scene.support_sampling_admission import admitted_entries, write_admission


def test_continuous_backing_detects_a_gap_between_discrete_probe_samples():
    # A 9x9 grid at 6.25mm spacing can miss this 1mm hole entirely.
    support = box(-1, -1, 1, 1).difference(box(.002, .002, .003, .003))
    probes = np.linspace(-.025, .025, 9)
    import shapely
    x, y = np.meshgrid(probes, probes)
    assert shapely.intersects_xy(support, x, y).all()
    assert not square_coverage(support, [[0., 0.]], .025)[0]


def test_tiny_real_sampling_domain_is_not_rejected_by_point_count():
    # Only one grid center may fit here, but the complete reference square
    # and sampler jitter really are supported.
    assert square_coverage(box(-.03, -.03, .03, .03), [[0., 0.]], .028125)[0]
    assert not square_coverage(box(-.025, -.025, .025, .025), [[0., 0.]], .028125)[0]


def test_floor_seams_below_grid_resolution_do_not_erase_normal_floor():
    import shapely
    seam = shapely.union_all([box(-1, -1, -.00075, 1), box(.00075, -1, 1, 1)])
    assert square_coverage(close_floor_seams(seam, .00625), [[0., 0.]], .025)[0]
    gap = shapely.union_all([box(-1, -1, -.01, 1), box(.01, -1, 1, 1)])
    assert not square_coverage(close_floor_seams(gap, .00625), [[0., 0.]], .025)[0]
    assert not square_coverage(close_floor_seams(box(-.02, -.02, .02, .02), .00625), [[0., 0.]], .025)[0]


def test_floor_seam_repair_never_loses_existing_disjoint_components(monkeypatch):
    import shapely
    from gr00t.rl.scene import support_sampling_geometry as geometry_module
    original = shapely.set_precision(shapely.union_all([
        box(-6.900446, 2.025119, -3.900446, 6.365120),
        box(.049554, 2.025120, 3.049554, 6.350120)]), 1e-6)
    repaired = geometry_module.close_floor_seams(original, .00625)
    assert shapely.covers(repaired, original)
    # Reproduce the observed failure mode deterministically: a finite-
    # precision negative buffer loses one complete, disconnected room.
    from shapely.geometry.base import BaseGeometry
    real_buffer = BaseGeometry.buffer
    def losing_component(self, distance, *args, **kwargs):
        result = real_buffer(self, distance, *args, **kwargs)
        return result.intersection(box(0., -100., 100., 100.)) if distance < 0 else result
    monkeypatch.setattr(BaseGeometry, 'buffer', losing_component)
    repaired = geometry_module.close_floor_seams(original, .00625)
    assert shapely.covers(repaired, original)


def test_sampler_preserves_verified_center_without_random_xy_jitter():
    import torch
    from types import SimpleNamespace
    from gr00t.rl.pick.semantic_sampling import SemanticRegionCatalog
    from gr00t.rl.pick.semantic_sampling_config import SemanticSamplingConfig
    from gr00t.rl.robot_control.tensor_random import episode_uniform
    grid = dict(shape=[3, 3], x0=0., y0=0., step_m=.00625)
    cat = SemanticRegionCatalog(grid,
        [dict(id='narrow', relation='windowsill_on', room_id='r', anchor_id='w', _fixed_center_cells=np.array([4]))],
        [np.array([4])], np.full((3, 3), .6), 'cpu')
    seeds = torch.arange(20)
    random = episode_uniform(seeds, 123, 32, 12)
    cfg = SimpleNamespace(semantic_sampling=SemanticSamplingConfig((1,)*6), support_request='any', support_min_width_m=.05)
    # This edge would otherwise propose varying coordinates within the fixed
    # cell; edge sampling must use its certified center too.
    edge = torch.tensor([[[.0032, -.02175, .6], [.0093, -.02175, .6]]])
    boundary = (edge, torch.tensor([[0., 1.]]), torch.tensor([1.]))
    xy, _, _, _ = cat.sample_targets(seeds, random, boundary, torch.zeros((20,4,3)), cfg)
    assert torch.allclose(xy, torch.full_like(xy, .00625))
    assert len(cat.edge_pools[0]) == 1
    assert cat.contains(torch.tensor([0]),torch.tensor([[.00625,.00625]])).all()
    assert not cat.contains(torch.tensor([0]),torch.tensor([[.007,.00625]])).any()


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
def test_sampler_does_not_round_a_boundary_proposal_into_an_absent_cell(device):
    import torch
    from types import SimpleNamespace
    from gr00t.rl.pick.semantic_sampling import SemanticRegionCatalog
    from gr00t.rl.pick.semantic_sampling_config import SemanticSamplingConfig
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('CUDA')
    cat = SemanticRegionCatalog(dict(shape=[3,3], x0=-7.55, y0=-9.925, step_m=.00625),
        [dict(id='boundary', relation='beside_wall_floor', room_id='r', anchor_id='wall')],
        [np.array([4])], np.zeros((3,3)), device)
    random = torch.zeros((1,1,12), device=device)
    random[...,5:7] = torch.nextafter(torch.ones((),device=device),torch.zeros((),device=device))
    boundary = (torch.empty((0,2,3),device=device), torch.empty((0,2),device=device), torch.empty(0,device=device))
    cfg = SimpleNamespace(semantic_sampling=SemanticSamplingConfig((1,)*6), support_request='any', support_min_width_m=.05)
    xy, region, _, _ = cat.sample_targets(torch.tensor([0],device=device), random,
        boundary, torch.zeros((1,4,3),device=device), cfg)
    assert cat.contains(region,xy).all()


def prepared(tmp_path):
    from gr00t.rl.tests.test_support_semantics_publication import fixture_scene
    from gr00t.rl.scene.support_semantics_publication import upgrade_scene
    directory, sha = fixture_scene(tmp_path/'assets')
    release = tmp_path/'release'
    result = upgrade_scene(tmp_path/'assets', release, 'toy', stage_only=True)
    from pathlib import Path
    directory = Path(result['stage'])
    return directory, json.loads((directory/'semantic_index.json').read_text()), sha


def test_small_flagged_region_can_be_admitted_by_independent_sampling_geometry(tmp_path):
    directory, index, sha = prepared(tmp_path)
    assert index['semantics'][0]['quality_flags']
    entries = admitted_entries(directory, index, sha)
    assert len(entries) == 1 and entries[0]['qualified_centers'] == 3
    assert entries[0]['region_file'].startswith('sampling_regions/')
    assert (directory/index['semantics'][0]['region_file']).exists()


def test_explained_diagnostic_cannot_substitute_for_sampling_evidence(tmp_path):
    directory, index, sha = prepared(tmp_path)
    (directory/'sampling_geometry.json').unlink()
    (directory/'sampling_exposure.json').unlink()
    manifest = write_admission(directory)
    assert manifest['admitted_regions'] == 0
    assert admitted_entries(directory, index, sha) == []
    manifest['regions'][0].update(status='admitted', reasons=[])
    manifest.update(admitted_regions=1, withheld_regions=0)
    (directory/'sampling_admission.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='Unverified'):
        admitted_entries(directory, index, sha)


@pytest.mark.parametrize('name', ['sampling_admission.json', 'sampling_geometry.json', 'rooms.json'])
def test_missing_or_changed_admission_fails_closed(tmp_path, name):
    directory, index, sha = prepared(tmp_path)
    if name == 'sampling_admission.json':
        (directory/name).unlink()
    else:
        (directory/name).write_text((directory/name).read_text() + ' ')
    with pytest.raises(ValueError, match='Missing|Stale|Changed'):
        admitted_entries(directory, index, sha)


def test_additional_semantic_concern_holds_a_geometrically_valid_region(tmp_path):
    directory, index, sha = prepared(tmp_path)
    manifest = write_admission(directory, additional_holds={index['semantics'][0]['id']: 'room identity requires source correction'})
    assert manifest['withheld_regions'] == 1
    assert admitted_entries(directory, index, sha) == []
    # A routine geometry review/republication must not silently clear the hold.
    assert write_admission(directory)['withheld_regions'] == 1


def test_changed_effective_mask_is_rejected(tmp_path):
    directory, index, sha = prepared(tmp_path)
    entry = admitted_entries(directory, index, sha)[0]
    path = directory/entry['region_file']
    path.write_bytes(path.read_bytes()+b'changed')
    # Physical position groups now validate inherited masks before the final
    # admission layer; either layer must reject the changed subset.
    with pytest.raises(ValueError, match='Changed admitted|Invalid physical position groups sampling subset'):
        admitted_entries(directory, index, sha)


def test_missing_exterior_evidence_does_not_restore_named_furniture_region(tmp_path):
    directory,index,sha=prepared(tmp_path)
    (directory/'sampling_exposure.json').unlink()
    result=write_admission(directory)
    assert result['admitted_regions']==0
    assert 'awaiting_exterior_surface_verification' in result['regions'][0]['reasons']
    assert admitted_entries(directory,index,sha)==[]


def test_exterior_subset_cannot_add_a_reference_rejected_cell(tmp_path):
    import hashlib
    directory,index,_=prepared(tmp_path)
    exposure=json.loads((directory/'sampling_exposure.json').read_text())
    row=exposure['regions'][0]
    assert row['input_centers']==3
    target=directory/'sampling_exposure_regions/forged.npz'
    target.parent.mkdir(exist_ok=True)
    mask=np.array([[True,True],[False,True]])
    np.savez_compressed(target,mask_bits=np.packbits(mask,bitorder='little'),
        fixed_center_bits=np.packbits(np.zeros_like(mask),bitorder='little'),shape=[2,2],offset_yx=[0,0])
    geometry=json.loads((directory/'sampling_geometry.json').read_text())['regions'][0]
    row.update(inherits_reference_mask=False,region_file='sampling_exposure_regions/forged.npz',
        region_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
        entry_overrides={**geometry['entry_overrides'],'region_file':'sampling_exposure_regions/forged.npz'})
    (directory/'sampling_exposure.json').write_text(json.dumps(exposure))
    (directory/'sampling_position_groups.json').unlink()
    (directory/'sampling_clearance.json').unlink()
    with pytest.raises(ValueError,match='Invalid exterior sampling subset'):
        write_admission(directory)


def test_changed_exterior_proof_is_rejected_before_sampling(tmp_path):
    directory,index,sha=prepared(tmp_path)
    path=directory/'sampling_exposure.json';path.write_text(path.read_text()+' ')
    with pytest.raises(ValueError,match='Changed exterior'):
        admitted_entries(directory,index,sha)


def test_cache_equivalence_checks_kernel_not_just_an_archived_module_name(tmp_path):
    import hashlib
    import zipfile
    from pathlib import Path
    from gr00t.rl.scene import collision_semantics_refresh
    from gr00t.rl.scene.support_semantics_builder import verify_cached_height_probe
    current = Path(collision_semantics_refresh.__file__).read_bytes()
    folder = tmp_path/'quality_evidence'
    folder.mkdir()
    old = current + b'\n# Earlier orchestration only\n'
    def archive(code):
        with zipfile.ZipFile(folder/'recipe_snapshot.zip', 'w') as z:
            z.writestr('scene/collision_semantics_refresh.py', code)
    archive(old)
    evidence = dict(raw_height_algorithm_sha256=hashlib.sha256(old).hexdigest())
    verify_cached_height_probe(evidence, tmp_path)
    assert evidence['height_probe_equivalence']['original_module_sha256'] != evidence['height_probe_equivalence']['current_module_sha256']
    changed = old.replace(b'query.normal[2] > .97', b'query.normal[2] > .90')
    assert changed != old
    archive(changed)
    with pytest.raises(ValueError, match='kernel changed'):
        verify_cached_height_probe(dict(raw_height_algorithm_sha256=hashlib.sha256(changed).hexdigest()), tmp_path)


def test_missing_extent_evidence_cannot_be_substituted_by_support_proof(tmp_path):
    directory, index, sha = prepared(tmp_path)
    (directory/'sampling_position_groups.json').unlink()
    result = write_admission(directory)
    assert result['admitted_regions'] == 0
    assert 'awaiting_region_position_diversity_check' in result['regions'][0]['reasons']
    assert admitted_entries(directory, index, sha) == []


def test_changed_extent_context_is_rejected(tmp_path):
    directory, index, sha = prepared(tmp_path)
    path = directory/'sampling_position_groups.json'
    value = json.loads(path.read_text())
    value['regions'][0]['input_region_sha256'] = 'incorrect'
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match='position group context'):
        write_admission(directory)


@pytest.mark.parametrize('missing', ['sampling_geometry.json', 'sampling_quick_review.json'])
def test_missing_upstream_or_quick_review_withholds_without_using_stale_dependents(tmp_path, missing):
    directory, index, sha = prepared(tmp_path)
    (directory/missing).unlink()
    # Other downstream proof files still exist. They must not restore admission
    # or cause a filesystem exception while the prerequisite is unavailable.
    result = write_admission(directory)
    assert result['admitted_regions'] == 0
    assert admitted_entries(directory, index, sha) == []


def test_support_backing_cannot_replace_reference_base_clearance(tmp_path):
    directory,index,sha=prepared(tmp_path)
    (directory/'sampling_clearance.json').unlink()
    result=write_admission(directory)
    assert result['admitted_regions']==0
    assert 'awaiting_continuous_reference_base_clearance' in result['regions'][0]['reasons']
    assert admitted_entries(directory,index,sha)==[]


def test_changed_reference_clearance_context_is_rejected(tmp_path):
    directory,index,sha=prepared(tmp_path)
    path=directory/'sampling_clearance.json'
    data=json.loads(path.read_text())
    data['regions'][0]['input_region_sha256']='incorrect'
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='clearance context'):
        write_admission(directory)
