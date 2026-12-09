"""Conservative sampling admission, separate from geometric diagnostic review.

All generated regions and their evidence remain in the asset directory. A
review explaining a diagnostic never overrides a sampling hold. Small regions
can be admitted by an independent continuous-support and sampling-domain check;
point count or area alone neither admits nor rejects a region.
"""
import hashlib
import json
from pathlib import Path


POLICY = 'support_sampling_admission_v8'
BOUND_FILES = ('semantic_index.json', 'region_quality.json', 'pilot_rules.json',
               'rooms.json', 'entities_geometry.json', 'publication.json')
OVERRIDE_KEYS = {'region_file', 'qualified_centers', 'center_cell_area_m2',
                 'height_min_m', 'height_max_m', 'geometry', 'geometry_hash', 'sampling_has_fixed_centers'}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read(directory, name):
    return json.loads((directory / name).read_text())


def _records(index, quality):
    entries = index['semantics']
    records = {row['id']: row for row in quality['regions_quality']}
    ids = {e['id'] for e in entries}
    if (len(ids) != len(entries) or len(records) != len(quality['regions_quality'])
            or set(records) != ids or quality['scene'] != index['scene']):
        raise ValueError('Sampling admission requires complete, unique region diagnostics')
    for entry in entries:
        diagnostic = records[entry['id']]['diagnostic']
        if (entry.get('quality_flags') != diagnostic['flags']
                or bool(diagnostic['flags']) != diagnostic['requires_investigation']
                or entry['qualified_centers'] != diagnostic['points']):
            raise ValueError('Sampling admission diagnostic mismatch: ' + entry['id'])
    return records


def _geometry(directory, index, source_sha):
    from .support_sampling_geometry import VERSION, input_files, algorithm_hashes
    path = directory/'sampling_geometry.json'
    if not path.is_file():
        return {}
    proof = _read(directory, path.name)
    if (proof['version'] != VERSION or proof['scene'] != index['scene']
            or proof['source_sha256'] != source_sha
            or proof['algorithm_sha256'] != sha256(Path(__file__).with_name('support_sampling_geometry.py'))
            or proof['algorithm_dependencies'] != algorithm_hashes()
            or set(proof['inputs_sha256']) != set(input_files(index['scene']))
            or any(sha256(directory/name) != digest for name, digest in proof['inputs_sha256'].items())):
        raise ValueError('Stale continuous sampling geometry')
    rows = {r['id']: r for r in proof['regions']}
    if len(rows) != len(proof['regions']) or set(rows) != {e['id'] for e in index['semantics']}:
        raise ValueError('Incomplete continuous sampling geometry')
    for entry in index['semantics']:
        row = rows[entry['id']]
        if (row['input_centers'] != entry['qualified_centers']
                or row['input_region_sha256'] != sha256(directory/entry['region_file'])
                or row['source_sha256'] != source_sha
                or not 0 <= row['after_continuous_source_check'] <= row['input_centers']
                or row['full_jitter_centers'] + row['fixed_center_centers'] != row['after_continuous_source_check']):
            raise ValueError('Continuous sampling geometry context mismatch')
        relative = Path(row['region_file'])
        if relative.is_absolute() or '..' in relative.parts or relative.parts[0] != 'sampling_regions':
            raise ValueError('Invalid sampling subset path')
        if row['after_continuous_source_check']:
            overrides = row['entry_overrides']
            if (set(overrides) != OVERRIDE_KEYS or overrides['region_file'] != row['region_file']
                    or overrides['qualified_centers'] != row['after_continuous_source_check']
                    or overrides['sampling_has_fixed_centers'] != bool(row['fixed_center_centers'])
                    or row['concerns']):
                raise ValueError('Invalid sampling subset entry')
    return rows


def _exposure(directory, index, source_sha, geometry):
    from .support_surface_exposure import EXPOSURE_VERSION, exposure_code_hashes
    path=directory/'sampling_exposure.json'
    if not path.is_file() or not geometry:return {}
    proof=_read(directory,path.name)
    if (proof['version']!=EXPOSURE_VERSION or proof['scene']!=index['scene']
            or proof['source_sha256']!=source_sha
            or proof['index_sha256']!=sha256(directory/'semantic_index.json')
            or proof['reference_geometry_sha256']!=sha256(directory/'sampling_geometry.json')
            or proof['algorithm_dependencies']!=exposure_code_hashes()):
        raise ValueError('Stale exterior surface evidence')
    rows={r['id']:r for r in proof['regions']}
    expected={e['id'] for e in index['semantics'] if e['relation']=='on'}
    if len(rows)!=len(proof['regions']) or set(rows)!=expected:
        raise ValueError('Incomplete exterior surface evidence')
    for entry in index['semantics']:
        if entry['relation']!='on':continue
        row=rows[entry['id']];base=geometry[entry['id']]
        if (row['source_asset_id']!=entry['anchor_id']
                or row['input_region_file']!=base['region_file']
                or row['input_region_sha256']!=base['region_sha256']
                or row['input_centers']!=base['after_continuous_source_check']
                or not 0<=row['qualified_centers']<=row['input_centers']
                or row['fixed_center_centers']+row['full_jitter_centers']!=row['qualified_centers']):
            raise ValueError('Exterior surface context mismatch: '+entry['id'])
        relative=Path(row['region_file'])
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Invalid exterior sampling subset path')
        if row['inherits_reference_mask']:
            if (row['region_file']!=base['region_file'] or row['region_sha256']!=base['region_sha256']
                    or row['qualified_centers']!=row['input_centers']
                    or row['fixed_center_centers']!=base['fixed_center_centers']):
                raise ValueError('Invalid inherited exterior subset')
        else:
            if relative.parts[0]!='sampling_exposure_regions':
                raise ValueError('Invalid exterior sampling subset path')
            if row['qualified_centers']:
                overrides=row['entry_overrides']
                if (set(overrides)!=OVERRIDE_KEYS or overrides['region_file']!=row['region_file']
                        or overrides['qualified_centers']!=row['qualified_centers']
                        or overrides['sampling_has_fixed_centers']!=bool(row['fixed_center_centers'])):
                    raise ValueError('Invalid exterior subset metadata')
    return rows


def _sampling_rows(geometry,exposure):
    result={key:{**row,'qualified_centers':row['after_continuous_source_check']} for key,row in geometry.items()}
    for key,row in exposure.items():
        base=result[key]
        base.update(qualified_centers=row['qualified_centers'],region_file=row['region_file'],
            region_sha256=row['region_sha256'],fixed_center_centers=row['fixed_center_centers'],
            full_jitter_centers=row['full_jitter_centers'])
        if not row['inherits_reference_mask'] and row['qualified_centers']:
            base['entry_overrides']=row['entry_overrides']
    return result




def _clearance(directory, index, source_sha, sampling_rows):
    from .support_reference_clearance import VERSION, code_hashes
    path=directory/'sampling_clearance.json'
    if (not path.is_file() or not (directory/'sampling_geometry.json').is_file()
            or not (directory/'sampling_exposure.json').is_file()):return {}
    proof=_read(directory,path.name)
    if (proof['version']!=VERSION or proof['scene']!=index['scene']
            or proof['source_sha256']!=source_sha
            or proof['index_sha256']!=sha256(directory/'semantic_index.json')
            or proof['reference_geometry_sha256']!=sha256(directory/'sampling_geometry.json')
            or proof['exposure_sha256']!=sha256(directory/'sampling_exposure.json')
            or proof['entities_sha256']!=sha256(directory/'entities_geometry.json')
            or proof['algorithm_dependencies']!=code_hashes()):
        raise ValueError('Stale continuous reference base clearance')
    rows={r['id']:r for r in proof['regions']}
    expected={e['id'] for e in index['semantics'] if e['relation'] in ('on','windowsill_on')}
    if len(rows)!=len(proof['regions']) or set(rows)!=expected:
        raise ValueError('Incomplete continuous reference base clearance')
    for key,row in rows.items():
        base=sampling_rows[key]
        if (row['input_region_file']!=base['region_file'] or row['input_region_sha256']!=base['region_sha256']
                or row['input_centers']!=base['qualified_centers']
                or not 0<=row['qualified_centers']<=row['input_centers']
                or row['fixed_center_centers']+row['full_jitter_centers']!=row['qualified_centers']):
            raise ValueError('Reference base clearance context mismatch: '+key)
        relative=Path(row['region_file'])
        if relative.is_absolute() or '..' in relative.parts:raise ValueError('Invalid base clearance subset path')
        if row['inherits_verified_mask']:
            if (row['region_file']!=base['region_file'] or row['region_sha256']!=base['region_sha256']
                    or row['qualified_centers']!=base['qualified_centers']
                    or row['fixed_center_centers']!=base['fixed_center_centers']):
                raise ValueError('Invalid inherited base clearance subset')
        elif relative.parts[0]!='sampling_clearance_regions':raise ValueError('Invalid base clearance subset path')
        elif row['qualified_centers']:
            overrides=row['entry_overrides']
            if (set(overrides)!=OVERRIDE_KEYS or overrides['region_file']!=row['region_file']
                    or overrides['qualified_centers']!=row['qualified_centers']
                    or overrides['sampling_has_fixed_centers']!=bool(row['fixed_center_centers'])):
                raise ValueError('Invalid base clearance subset metadata')
    return rows


def _validate_subsets(directory, original_rows, subsets, stage):
    import numpy as np
    def read(row):
        with np.load(directory/row['region_file'],allow_pickle=False) as data:
            dimensions=tuple(data['shape']);size=int(np.prod(dimensions))
            mask=np.unpackbits(data['mask_bits'],bitorder='little')[:size].reshape(dimensions).astype(bool)
            fixed=np.unpackbits(data['fixed_center_bits'],bitorder='little')[:size].reshape(dimensions).astype(bool)
        return mask,fixed
    for key,row in subsets.items():
        original,original_fixed=read(original_rows[key]);candidate,candidate_fixed=read(row)
        if (candidate.shape!=original.shape or (candidate&~original).any()
                or (candidate_fixed&~candidate).any()
                or (original_fixed&candidate&~candidate_fixed).any()
                or int(candidate.sum())!=row['qualified_centers']
                or int(candidate_fixed.sum())!=row['fixed_center_centers']
                or sha256(directory/row['region_file'])!=row['region_sha256']):
            raise ValueError('Invalid '+stage+' sampling subset: '+key)

def _extent(directory, index, sampling_rows):
    from .support_position_groups import position_rows
    from .support_quick_review import quick_rows
    # Downstream proofs cannot replace an absent upstream certificate. Keep
    # the region withheld while publication is incomplete, instead of reading
    # stale dependencies or crashing with FileNotFoundError.
    if not sampling_rows or any(not (directory/name).is_file() for name in (
            'sampling_geometry.json', 'sampling_exposure.json', 'sampling_clearance.json',
            'sampling_position_groups.json', 'sampling_quick_review.json')):
        return {}
    positions = position_rows(directory, index, sampling_rows)
    effective = _apply_subsets(sampling_rows, positions)
    quick = quick_rows(directory, index, effective)
    result = {}
    for key, row in positions.items():
        final = dict(row)
        final.update(quick[key])
        final['inherits_verified_mask'] = final['region_file'] == sampling_rows[key]['region_file']
        if final['qualified_centers']:
            final['entry_overrides'] = quick[key].get('entry_overrides', effective[key]['entry_overrides'])
        result[key] = final
    return result


def _apply_subsets(sampling_rows, extent):
    result = {key: dict(row) for key, row in sampling_rows.items()}
    for key, row in extent.items():
        result[key].update(qualified_centers=row['qualified_centers'],
            region_file=row['region_file'], region_sha256=row['region_sha256'],
            fixed_center_centers=row['fixed_center_centers'], full_jitter_centers=row['full_jitter_centers'])
        if not row['inherits_verified_mask'] and row['qualified_centers']:
            result[key]['entry_overrides'] = row['entry_overrides']
    return result

def write_admission(directory, *, additional_holds=None):
    """Materialize holds without changing any region mask or diagnostic review.

    Additional independently discovered concerns can hold an otherwise normal
    region. Diagnostic review alone cannot admit a region. Independent sampling
    geometry is required for every region, including those without flags.
    """
    directory = Path(directory)
    index = _read(directory, 'semantic_index.json')
    quality = _read(directory, 'region_quality.json')
    records = _records(index, quality)
    source_sha = _read(directory, 'publication.json')['source_sha256']
    geometry = _geometry(directory, index, source_sha)
    exposure = _exposure(directory,index,source_sha,geometry)
    continuous_rows = _sampling_rows(geometry,exposure)
    clearance = _clearance(directory,index,source_sha,continuous_rows)
    verified_rows = _apply_subsets(continuous_rows,clearance)
    # Publication checks that every effective mask is an actual subset of the
    # diagnosed input. Runtime subsequently verifies these exact file hashes.
    if geometry:
        import numpy as np
        for entry in index['semantics']:
            row = geometry[entry['id']]
            def mask(path):
                with np.load(path, allow_pickle=False) as data:
                    shape = tuple(data['shape'])
                    return np.unpackbits(data['mask_bits'], bitorder='little')[:np.prod(shape)].reshape(shape).astype(bool)
            original = mask(directory/entry['region_file'])
            effective = mask(directory/row['region_file'])
            if (effective.shape != original.shape or (effective & ~original).any()
                    or int(effective.sum()) != row['after_continuous_source_check']
                    or sha256(directory/row['region_file']) != row['region_sha256']):
                raise ValueError('Invalid continuous sampling subset: ' + entry['id'])
            with np.load(directory/row['region_file'], allow_pickle=False) as data:
                fixed = np.unpackbits(data['fixed_center_bits'], bitorder='little')[:effective.size].reshape(effective.shape).astype(bool)
            if (fixed & ~effective).any() or int(fixed.sum()) != row['fixed_center_centers']:
                raise ValueError('Invalid fixed-center sampling subset: ' + entry['id'])
            if entry['id'] in exposure:
                exposed=exposure[entry['id']]
                candidate=mask(directory/exposed['region_file'])
                with np.load(directory/exposed['region_file'],allow_pickle=False) as data:
                    candidate_fixed=np.unpackbits(data['fixed_center_bits'],bitorder='little')[:candidate.size].reshape(candidate.shape).astype(bool)
                if (candidate.shape!=effective.shape or (candidate & ~effective).any()
                        or int(candidate.sum())!=exposed['qualified_centers']
                        or (candidate_fixed & ~candidate).any()
                        or (fixed & candidate & ~candidate_fixed).any()
                        or int(candidate_fixed.sum())!=exposed['fixed_center_centers']
                        or sha256(directory/exposed['region_file'])!=exposed['region_sha256']):
                    raise ValueError('Invalid exterior sampling subset: '+entry['id'])
    _validate_subsets(directory,continuous_rows,clearance,'reference base clearance')
    extent = _extent(directory, index, verified_rows)
    sampling_rows = _apply_subsets(verified_rows, extent)
    _validate_subsets(directory,verified_rows,extent,'region extent')
    holds_path = directory/'sampling_holds.json'
    if additional_holds is not None:
        value = dict(source_sha256=source_sha, holds=additional_holds)
        temporary = holds_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
        temporary.replace(holds_path)
    if holds_path.exists():
        value = _read(directory, holds_path.name)
        if value['source_sha256'] != source_sha:
            raise ValueError('Sampling holds require review after source change')
        holds = value['holds']
    else:
        holds = {}
    if set(holds) - set(records):
        raise ValueError('Unknown region in sampling holds')
    decisions = []
    for entry in index['semantics']:
        flags = records[entry['id']]['diagnostic']['flags']
        proof = sampling_rows.get(entry['id'])
        reasons = []
        if proof is None:
            reasons.append('awaiting_continuous_sampling_check')
        elif not proof['qualified_centers']:
            reasons.extend(proof['concerns'] or ['no_stable_reference_supported_sampling_cell'])
        if entry['relation']=='on' and proof and proof['after_continuous_source_check']:
            if entry['id'] not in exposure:reasons.append('awaiting_exterior_surface_verification')
            elif not exposure[entry['id']]['qualified_centers']:reasons=['no_confirmed_exterior_reference_access']
        if proof and proof['qualified_centers'] and entry['id'] not in extent:
            reasons.append('awaiting_region_position_diversity_check')
        elif entry['id'] in extent and not extent[entry['id']]['qualified_centers'] and verified_rows[entry['id']]['qualified_centers']:
            reasons.append('no_component_with_reference_separated_legal_positions')
        if entry['relation'] in ('on','windowsill_on') and proof and continuous_rows[entry['id']]['qualified_centers']:
            if entry['id'] not in clearance:reasons.append('awaiting_continuous_reference_base_clearance')
            elif not clearance[entry['id']]['qualified_centers']:reasons.append('reference_base_intersects_source_colliders')
        if entry['id'] in holds:
            reason = holds[entry['id']]
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError('A sampling hold requires a concrete reason')
            reasons.append(reason)
        decisions.append(dict(id=entry['id'], status='withheld' if reasons else 'admitted',
            reasons=reasons, diagnostic_flags=flags,
            region_sha256=sha256(directory / entry['region_file']),
            sampling_region_sha256=proof['region_sha256'] if proof else None,
            qualified_centers=proof['qualified_centers'] if proof and not reasons else 0,
            fixed_center_centers=proof['fixed_center_centers'] if proof and not reasons else 0))
    result = dict(policy=POLICY, scene=index['scene'],
        source_sha256=source_sha,
        bindings={name: sha256(directory / name) for name in BOUND_FILES},
        sampling_geometry_sha256=sha256(directory/'sampling_geometry.json') if (directory/'sampling_geometry.json').is_file() else None,
        additional_holds_sha256=sha256(holds_path) if holds_path.exists() else None,
        sampling_clearance_sha256=sha256(directory/'sampling_clearance.json') if (directory/'sampling_clearance.json').is_file() else None,
        sampling_position_groups_sha256=sha256(directory/'sampling_position_groups.json') if (directory/'sampling_position_groups.json').is_file() else None,
        sampling_exposure_sha256=sha256(directory/'sampling_exposure.json') if (directory/'sampling_exposure.json').is_file() else None,
        regions=decisions,
        admitted_regions=sum(d['status'] == 'admitted' for d in decisions),
        withheld_regions=sum(d['status'] == 'withheld' for d in decisions))
    path = directory / 'sampling_admission.json'
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    temporary.replace(path)
    return result


def admitted_entries(directory, index, source_sha, *, verify_all_masks=False):
    """Fail closed on absent/stale admission; return only admitted entries."""
    directory = Path(directory)
    path = directory / 'sampling_admission.json'
    if not path.is_file():
        raise ValueError('Missing offline sampling admission: ' + index['scene'])
    admission = _read(directory, path.name)
    if (admission.get('policy') != POLICY or admission.get('scene') != index['scene']
            or admission.get('source_sha256') != source_sha
            or set(admission.get('bindings', {})) != set(BOUND_FILES)
            or any(sha256(directory / name) != digest
                   for name, digest in admission['bindings'].items())):
        raise ValueError('Stale sampling admission: ' + index['scene'])
    # Bind the passed index as well, so callers cannot substitute a different
    # in-memory list while presenting a matching on-disk manifest.
    if index != _read(directory, 'semantic_index.json'):
        raise ValueError('Sampling admission index mismatch')
    records = _records(index, _read(directory, 'region_quality.json'))
    holds_path = directory/'sampling_holds.json'
    if admission.get('additional_holds_sha256') != (sha256(holds_path) if holds_path.exists() else None):
        raise ValueError('Changed additional sampling holds')
    holds = _read(directory, holds_path.name)['holds'] if holds_path.exists() else {}
    proof_path = directory/'sampling_geometry.json'
    if admission.get('sampling_geometry_sha256') != (sha256(proof_path) if proof_path.exists() else None):
        raise ValueError('Changed continuous sampling geometry')
    geometry = _geometry(directory, index, source_sha)
    exposure_path=directory/'sampling_exposure.json'
    if admission.get('sampling_exposure_sha256')!=(sha256(exposure_path) if exposure_path.exists() else None):
        raise ValueError('Changed exterior surface evidence')
    exposure=_exposure(directory,index,source_sha,geometry)
    continuous_rows = _sampling_rows(geometry,exposure)
    clearance_path=directory/'sampling_clearance.json'
    if admission.get('sampling_clearance_sha256')!=(sha256(clearance_path) if clearance_path.exists() else None):
        raise ValueError('Changed continuous reference base clearance')
    clearance=_clearance(directory,index,source_sha,continuous_rows)
    verified_rows=_apply_subsets(continuous_rows,clearance)
    extent_path = directory/'sampling_position_groups.json'
    if admission.get('sampling_position_groups_sha256') != (sha256(extent_path) if extent_path.exists() else None):
        raise ValueError('Changed region position diversity evidence')
    extent = _extent(directory, index, verified_rows)
    effective = _apply_subsets(verified_rows, extent)
    decisions = {d['id']: d for d in admission['regions']}
    if len(decisions) != len(admission['regions']) or set(decisions) != set(records):
        raise ValueError('Incomplete sampling admission')
    admitted = []
    for entry in index['semantics']:
        decision = decisions[entry['id']]
        flags = records[entry['id']]['diagnostic']['flags']
        reasons = decision['reasons']
        status = decision['status']
        if (status not in ('admitted', 'withheld')
                or not isinstance(reasons, list)
                or any(not isinstance(r, str) or not r.strip() for r in reasons)
                or (status == 'admitted') != (not reasons)
                or decision['diagnostic_flags'] != flags):
            raise ValueError('Invalid sampling admission decision: ' + entry['id'])
        if status == 'admitted' or verify_all_masks:
            if sha256(directory / entry['region_file']) != decision['region_sha256']:
                raise ValueError('Changed sampling region mask: ' + entry['id'])
        if status == 'admitted':
            if entry['id'] in holds:
                raise ValueError('Held region cannot enter sampling: ' + entry['id'])
            proof = effective.get(entry['id'])
            if (entry['id'] not in extent
                    or entry['relation'] in ('on','windowsill_on') and entry['id'] not in clearance
                    or not proof or not proof['qualified_centers'] or proof['concerns']
                    or entry['relation']=='on' and entry['id'] not in exposure):
                raise ValueError('Unverified region cannot enter sampling: ' + entry['id'])
            if decision['qualified_centers']!=proof['qualified_centers'] or decision['fixed_center_centers']!=proof['fixed_center_centers']:
                raise ValueError('Sampling subset totals mismatch')
            if (sha256(directory/proof['region_file']) != proof['region_sha256']
                    or decision['sampling_region_sha256'] != proof['region_sha256']):
                raise ValueError('Changed admitted sampling subset: ' + entry['id'])
            admitted.append({**entry, **proof['entry_overrides'],
                             'sampling_admission_policy': POLICY})
    if (len(admitted) != admission['admitted_regions']
            or len(decisions) - len(admitted) != admission['withheld_regions']):
        raise ValueError('Sampling admission totals mismatch')
    return admitted
