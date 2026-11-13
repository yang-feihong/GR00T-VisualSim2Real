"""Rebuild the accepted roster from source CAD without reselecting task doors.

Generation is an offline asset operation. Its output is deliberately not a
published runtime catalog: collision clearance and dependency audits must pass
before the existing final-selection loader can accept a rebuilt bank.
"""

import hashlib
import json
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path


def _path(value):
    path = Path(value)
    return path if path.is_absolute() else Path(__file__).resolve().parents[3] / path


def recovered_base_candidate(configured, row):
    scene, name = row['asset_id'].split(':')
    restored = Path(configured).parent / 'frame_restored' / scene / (name + '.json')
    return restored if restored.is_file() else Path(configured) / scene / (name + '.json')


def _audit_candidate(candidate):
    """Check composed geometry and live dependencies, not historical provenance."""
    import numpy as np
    from pxr import Usd, UsdGeom, UsdUtils

    usd = _path(candidate['generated_usd'])
    if not usd.is_file():
        raise ValueError('missing_generated_usd:' + str(usd))
    _, _, missing = UsdUtils.ComputeAllDependencies(str(usd))
    if missing:
        raise ValueError('unresolved_usd_dependencies:' + repr(list(missing)))
    stage = Usd.Stage.Open(str(usd))
    rows = candidate['assembly']['copied_geometry']
    if not rows or not {'door_panel', 'source_frame'}.issubset({r['body'] for r in rows}):
        raise ValueError('missing_panel_or_frame_manifest')
    for row in rows:
        prim = stage.GetPrimAtPath(row['destination_prim'])
        if not prim:
            raise ValueError('missing_geometry_prim:' + row['destination_prim'])
        if prim.IsA(UsdGeom.Mesh):
            points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
            if not len(points) or not np.isfinite(points).all():
                raise ValueError('invalid_mesh:' + row['destination_prim'])
    for key in ('hinge_joint', 'handle_joint'):
        if not stage.GetPrimAtPath(candidate['assembly'][key]):
            raise ValueError('missing_joint:' + key)
    return stage


def _recover_existing(row, output):
    """Resume a checked build or freeze the exact surviving accepted candidate."""
    scene, name = row['asset_id'].split(':')
    destination = Path(output) / scene / (name + '.json')
    rejected = []
    for path in dict.fromkeys((destination, _path(row['native_candidate_result']))):
        if not path.is_file():
            continue
        try:
            candidate = json.loads(path.read_text())
            if (candidate['asset_id'] != row['asset_id']
                    or candidate['source_structure']['leaf_group'] != row['source_leaf_prim']
                    or candidate['binding']['opening_world_z_sign'] != row['opening_world_z_sign']):
                raise ValueError('accepted_identity_or_binding_mismatch')
            _audit_candidate(candidate)
            if path != destination:
                destination.parent.mkdir(parents=True, exist_ok=True)
                usd = destination.with_suffix('.usdc')
                original = _path(candidate['generated_usd'])
                shutil.copyfile(original, usd)
                markers = [h for h in candidate['all_original_hinge_markers']
                           if h['path'] == row['source_hinge_marker']]
                if len(markers) != 1:
                    raise ValueError('missing_captured_hinge_marker')
                checkpoint = destination.with_name(name + '_runtime_binding.json')
                checkpoint.write_text(json.dumps(dict(
                    schema='adapted_native_runtime_binding_v1', asset_id=row['asset_id'],
                    hinge_markers=markers, geometry_usd=str(usd),
                    source_candidate_path=str(path),
                    source_candidate_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                ), indent=2) + '\n')
                candidate.update(generated_usd=str(usd), source_checkpoint=str(checkpoint),
                                 recovery_provenance=dict(method='surviving_candidate_copy',
                                                          candidate=str(path)))
                _audit_candidate(candidate)
                destination.write_text(json.dumps(candidate, indent=2) + '\n')
            checkpoint = json.loads(_path(candidate['source_checkpoint']).read_text())
            if not _path(checkpoint['geometry_usd']).is_file():
                raise ValueError('missing_checkpoint_geometry')
            return dict(asset_id=row['asset_id'], scene_id=scene, label=row['atlas_label'],
                        status='articulation_candidate_generated', result_path=str(destination),
                        recovery_method='resumed' if path == destination else 'surviving_candidate_copy')
        except Exception as error:
            rejected.append(dict(path=str(path), error=str(error)))
    return rejected


def _generate(task):
    from dataclasses import asdict

    from pxr import Usd

    from gr00t.rl.scripts.generate_vlnverse_selected_mechanisms import generate_one
    from gr00t.rl.vlnverse_doors.inventory import inventory_asset
    from gr00t.rl.vlnverse_doors.native_latch import NativeLatchCfg

    row, output, source_root = task
    recovered = _recover_existing(row, output)
    if isinstance(recovered, dict):
        return recovered
    source = Path(source_root) / row["scene_id"] / "start_result_navigation.usd"
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    stage = Usd.Stage.Open(str(source))
    stage.SetEditTarget(stage.GetSessionLayer())
    asset = inventory_asset(
        stage,
        dict(scene=row["scene_id"], source=str(source), page=None),
        dict(path=row["source_prim"]),
        int(row["atlas_label"][1:]),
    )
    if asset["asset_id"] != row["asset_id"]:
        raise ValueError("Source prim no longer matches the accepted asset identity")
    # Preserve the reviewed main leaf/hinge. Never run scope selection again.
    structure = dict(
        scope_status="single_leaf", leaf_count=1,
        source_usd=str(source),
        leaf_group=row["source_leaf_prim"], hinge_marker=row["source_hinge_marker"],
        evidence="user_accepted_roster_recovery",
        upper_panel_groups=[g["path"] for g in asset["groups"]
                            if g["path"] != row["source_leaf_prim"]
                            and not g["path"].endswith("/group_0000")],
    )
    selection = dict(D_label=row["atlas_label"], opening=(
        "推断逆时针" if row["opening_world_z_sign"] > 0 else "推断顺时针"))
    result = generate_one((asset, structure, selection, output, output,
                           asdict(NativeLatchCfg()), True))
    after = hashlib.sha256(source.read_bytes()).hexdigest()
    result.update(source_sha256=before, source_unchanged_during_build=before == after)
    result.update(recovery_method='rebuilt_missing_dependencies', rejected_copies=recovered)
    if before != after:
        result["status"] = "source_changed_during_build"
    return result


def rebuild(selection_path, output, source_root, *, workers=8, limit=None):
    from .final_selection import FINAL_SELECTION_SHA256

    from .asset_bank import load_accepted_roster
    rows = load_accepted_roster(selection_path)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    requested = rows if limit is None else rows[:limit]
    results = []
    def save():
        summary = dict(
            accepted_roster_count=1187, requested=len(requested), finished=len(results),
            generation_complete=len(results) == len(requested),
            runtime_published=False, collision_clearance_verified=False,
            physics_acceptance_claimed=False, selection_sha256=FINAL_SELECTION_SHA256,
            results=sorted(results, key=lambda row: row["asset_id"]),
        )
        temporary = output / "recovery_progress.json.tmp"
        temporary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
        temporary.replace(output / "recovery_progress.json")
    save()
    tasks = [(row, str(output), str(source_root)) for row in requested]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(_generate, task): task[0] for task in tasks}
        for job in as_completed(jobs):
            row = jobs[job]
            try:
                results.append(job.result())
            except Exception as error:
                results.append(dict(asset_id=row["asset_id"], status="recovery_error",
                                    error_type=type(error).__name__, error=str(error)))
            save()
            print("ASSET_RECOVERY", len(results), len(tasks), results[-1]["status"], flush=True)
    return results


def _configure(task):
    from .asset_normalization import restore_runtime_configuration

    row, mechanisms, output = task
    scene, name = row['asset_id'].split(':')
    source = Path(mechanisms) / scene / (name + '.json')
    candidate = json.loads(source.read_text())
    _audit_candidate(candidate)
    folder = Path(output) / scene
    folder.mkdir(parents=True, exist_ok=True)
    usd = folder / (name + '.usdc')
    shutil.copyfile(_path(candidate['generated_usd']), usd)
    candidate['generated_usd'] = str(usd)
    candidate['configuration_parent'] = dict(candidate=str(source), sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    restore_runtime_configuration(candidate)
    _audit_candidate(candidate)
    destination = folder / (name + '.json')
    destination.write_text(json.dumps(candidate, indent=2) + '\n')
    return dict(asset_id=row['asset_id'], status='configuration_restored',
                candidate=str(destination), max_world_vertex_error_m=
                candidate['coordinate_normalization']['max_world_vertex_error_m'])


def configure_recovered(selection_path, mechanisms, output, *, workers=8):
    """Restore known mesh/physics settings; this is not runtime publication."""
    from .asset_bank import load_accepted_roster
    rows = load_accepted_roster(selection_path)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(_configure, (r, mechanisms, str(output))): r for r in rows}
        for job in as_completed(jobs):
            try:
                results.append(job.result())
            except Exception as error:
                results.append(dict(asset_id=jobs[job]['asset_id'], status='configuration_error',
                                    error_type=type(error).__name__, error=str(error)))
            progress = dict(target=len(rows), finished=len(results), runtime_published=False,
                            collision_clearance_verified=False, results=results)
            temporary = output / 'configuration_progress.json.tmp'
            temporary.write_text(json.dumps(progress, indent=2) + '\n')
            temporary.replace(output / 'configuration_progress.json')
            print('ASSET_CONFIGURATION', len(results), len(rows), results[-1]['status'], flush=True)
    return results
