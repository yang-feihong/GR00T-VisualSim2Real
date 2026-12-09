import json
import numpy as np
import pytest
from gr00t.rl.scene.support_position_admission import (
    code_hashes, component_decision, position_rows, prepare_position_admission, sha)


def trace(*, broad=False, missing=0, covers=True):
    return dict(independent_legal_outside_raw=missing,
                native_reference_domain=dict(has_two_directional_reference_freedom=broad,
                                             covers_actual_component=covers))


def test_exposed_native_narrow_sill_survives_without_a_point_count_exception():
    actual = dict(has_two_directional_reference_freedom=False)
    native_shape = dict(confirmed=True,intrinsically_narrow=True,investigation=False)
    assert component_decision('windowsill_on', actual, trace(), native_shape)['keep']
    assert component_decision('on', actual, trace(), native_shape)['keep']
    assert not component_decision('corner_floor', actual, trace())['keep']


def test_occupied_broad_table_remnant_is_not_rescued_as_a_native_narrow_support():
    result = component_decision('on', dict(has_two_directional_reference_freedom=False), trace(broad=True))
    assert not result['keep']
    assert result['reason'] == 'narrow_remainder_of_broader_exterior_source'
    assert not result['investigation']


def test_exposure_cut_alone_cannot_turn_a_wide_native_plane_into_a_narrow_source():
    result = component_decision('on',dict(has_two_directional_reference_freedom=False),trace(),
        dict(confirmed=True,intrinsically_narrow=False,reason='source_itself_is_broad'))
    assert not result['keep']
    assert result['reason'] == 'exposed_rim_of_broad_source_surface'
    with pytest.raises(ValueError,match='physical native-source shape'):
        component_decision('on',dict(has_two_directional_reference_freedom=False),trace())


def test_generation_omission_cannot_be_hidden_by_an_intrinsic_narrow_label():
    result = component_decision('windowsill_on', dict(has_two_directional_reference_freedom=False), trace(missing=1))
    assert not result['keep'] and result['investigation']
    with pytest.raises(ValueError, match='Missing independent cause'):
        component_decision('windowsill_on', dict(has_two_directional_reference_freedom=False))


def test_nonmatching_source_context_cannot_certify_preservation():
    assert component_decision('on', dict(has_two_directional_reference_freedom=False), trace(covers=False))['investigation']


def fixture(tmp_path):
    def write(name, value, **kwargs):
        p = tmp_path/name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(value, **kwargs))
        return p
    index = dict(scene='test', grid=dict(x0=0.,y0=0.,step_m=.00625,shape=[1,16]),
                 semantics=[dict(id='sill',relation='windowsill_on',bbox_grid_yx=[0,0,1,16])])
    write('semantic_index.json', index)
    mask = np.ones((1,16),bool)
    np.savez_compressed(tmp_path/'base.npz',mask_bits=np.packbits(mask,bitorder='little'),
                        fixed_center_bits=np.packbits(mask,bitorder='little'),shape=np.array(mask.shape))
    base = dict(id='sill',region_file='base.npz',region_sha256=sha(tmp_path/'base.npz'),
                qualified_centers=16,fixed_center_centers=16,full_jitter_centers=0)
    for file in ['sampling_geometry.json','sampling_exposure.json','sampling_clearance.json']:
        write(file, dict(physics=file))
    write('sampling_extent.json',dict(regions=[base]))
    write('support_grids/test.json',dict(support_width_m=.05))
    np.savez_compressed(tmp_path/'support_grids/test.npz',heights=np.full(mask.shape,.9))
    previous = dict(source_sha256='source',regions=[dict(id='sill',status='admitted')])
    for name in ['geometry','exposure','clearance','extent']:
        previous['sampling_'+name+'_sha256'] = sha(tmp_path/('sampling_'+name+'.json'))
    write('sampling_admission.json', previous)
    diagnostic = dict(freedom_algorithm_sha256=code_hashes()['support_position_freedom.py'],
                      extent_sha256=sha(tmp_path/'sampling_extent.json'),
                      admission_sha256=sha(tmp_path/'sampling_admission.json'),algorithm_sha256='diagnostic-producer')
    # Producer formatting is intentionally unlike write_json's formatting.
    diagnostic_file = write('diagnostic.json', diagnostic, separators=(',',':'))
    cause = dict(scene='test',index_sha256=sha(tmp_path/'semantic_index.json'),
                 diagnostic_sha256=sha(diagnostic_file),
                 admission_sha256=sha(tmp_path/'sampling_admission.json'),
                 algorithm_sha256=code_hashes()['support_component_audit.py'],
                 rows=[dict(id='sill',relation='windowsill_on',component=1,component_centers=16,**trace())])
    cause_file = write('causes.json', cause)
    from gr00t.rl.scene.support_native_shape import VERSION as SHAPE_VERSION,runtime_bindings
    write('sampling_native_source_shapes.json',dict(version=SHAPE_VERSION,scene='test',
        source_sha256='source',index_sha256=sha(tmp_path/'semantic_index.json'),
        extent_sha256=sha(tmp_path/'sampling_extent.json'),cause_report_sha256=sha(cause_file),
        runtime_bindings=runtime_bindings(),investigations=0,
        rows=[dict(id='sill',component=1,component_centers=16,
            certificate=dict(confirmed=True,intrinsically_narrow=True,investigation=False))]))
    return index, {'sill':base}, cause_file, diagnostic_file


def test_original_diagnostic_bytes_are_preserved_and_field_changes_fail_closed(tmp_path):
    index, base, cause_file, diagnostic_file = fixture(tmp_path)
    prepare_position_admission(tmp_path, cause_file, diagnostic_file)
    assert (tmp_path/'sampling_position_diagnostic.json').read_bytes() == diagnostic_file.read_bytes()
    rows = position_rows(tmp_path, index, base)
    assert rows['sill']['qualified_centers'] == 16
    (tmp_path/'sampling_geometry.json').write_text('{}')
    with pytest.raises(ValueError,match='Changed continuous physics'):
        position_rows(tmp_path,index,base)


def test_position_subset_totals_cannot_silently_discard_or_restore_points(tmp_path):
    index, base, cause_file, diagnostic_file = fixture(tmp_path)
    prepare_position_admission(tmp_path,cause_file,diagnostic_file)
    path = tmp_path/'sampling_position_admission.json'
    value = json.loads(path.read_text())
    value['regions'][0]['components'][0]['keep'] = False
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError,match='component totals'):
        position_rows(tmp_path,index,base)


def test_replacing_candidate_proof_keeps_original_bytes_and_mask_references(tmp_path):
    index,base,cause_file,diagnostic_file = fixture(tmp_path)
    prepare_position_admission(tmp_path,cause_file,diagnostic_file)
    path = tmp_path/'sampling_position_admission.json'
    old = json.loads(path.read_text())
    old['version'] = 'source_explained_position_freedom_v1'
    path.write_text(json.dumps(old))
    original = path.read_bytes()
    digest = sha(path)
    prepare_position_admission(tmp_path,cause_file,diagnostic_file)
    history = tmp_path/'position_proof_history'/digest[:16]
    assert (history/'sampling_position_admission.json').read_bytes() == original
    assert json.loads((history/'mask_references.json').read_text()) == {'base.npz':base['sill']['region_sha256']}
