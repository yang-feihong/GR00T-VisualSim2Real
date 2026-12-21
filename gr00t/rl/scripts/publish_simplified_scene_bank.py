"""Prepare all collision-only USD revisions, then publish a verified release.

Preparation is resumable and cannot change the standard scenes. Publication
requires all source hashes, per-scene receipts, refreshed catalog and a runtime
validation receipt. Existing scenes and catalog are retained for rollback.
"""
import argparse
import concurrent.futures
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import time
import traceback

from gr00t.rl.scene.collision_asset_publication import (
    export_scene, file_sha256, write_json_atomic, PUBLICATION_RECIPE_VERSION,
)


def prepare_one(job):
    release, source_root, scene_id = map(Path, job)
    scene_id = scene_id.name
    state = release / scene_id / "usd_status.json"
    started = time.time()
    try:
        manifest = json.loads((release / "source_manifest.json").read_text())
        row = next(row for row in manifest["scenes"] if row["scene_id"] == scene_id)
        source = source_root / scene_id / "start_result_navigation.usd"
        if file_sha256(source) != row["source_sha256"]:
            raise ValueError("Source changed since release snapshot")
        backup = release / scene_id / "original.usd"
        if not backup.exists():
            temporary = backup.with_suffix(".usd.preparing")
            shutil.copy2(source, temporary)
            if file_sha256(temporary) != row["source_sha256"]:
                raise ValueError("Original scene changed while backing up")
            temporary.replace(backup)
        if file_sha256(backup) != row["source_sha256"]:
            raise ValueError("Original scene backup differs from release snapshot")
        status = json.loads((release / scene_id / "optimization_status.json").read_text())
        if status["status"] != "optimized":
            raise ValueError("Every source Mesh must finish before USD integration")
        result_root = release / "work" / Path(status["summary"]).parent.name
        output = release / scene_id / "canonical.usdc"
        write_json_atomic(state, dict(status="preparing", scene_id=scene_id, started=started))
        receipt = export_scene(source,
            release / "work" / (scene_id + "_input_cache") / "manifest.json",
            result_root / "mesh_results.jsonl", output, release_id=manifest["release_id"])
        if receipt["source_meshes"] != row["mesh_count_expected"]:
            raise ValueError("USD integration coverage differs from full inventory")
        result = dict(status="verified", publication_recipe_version=PUBLICATION_RECIPE_VERSION, scene_id=scene_id, release_id=manifest["release_id"], receipt=str(output.with_suffix(".json")),
                      source_sha256=receipt["source_sha256"], canonical_sha256=receipt["canonical_sha256"],
                      collision_triangles=receipt["collision_triangles"],
                      source_meshes=receipt["source_meshes"], started=started,
                      elapsed_s=time.time() - started)
    except Exception as error:
        result = dict(status="failed", scene_id=scene_id, started=started,
                      elapsed_s=time.time() - started, error_type=type(error).__name__,
                      error=str(error), traceback=traceback.format_exc())
    write_json_atomic(state, result)
    return result


def stage_bank(release, source_root, workers):
    """Overlap USD verification with optimization without publishing a subset."""
    manifest = json.loads((release / "source_manifest.json").read_text())
    scenes = [row["scene_id"] for row in manifest["scenes"]]
    if len(scenes) != 262 or len(set(scenes)) != 262:
        raise ValueError("Expected the complete 262-scene asset inventory")
    submitted, completed, pending = set(), {}, {}
    started = time.time()
    context = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        while True:
            for scene_id in scenes:
                if scene_id in submitted:
                    continue
                state = release / scene_id / "usd_status.json"
                if state.exists():
                    saved = json.loads(state.read_text())
                    canonical = release / scene_id / "canonical.usdc"
                    if (saved["status"] == "verified" and saved.get("publication_recipe_version") == PUBLICATION_RECIPE_VERSION and saved.get("release_id") == manifest["release_id"] and canonical.is_file()
                            and file_sha256(canonical) == saved["canonical_sha256"]):
                        submitted.add(scene_id)
                        completed[scene_id] = saved
                        continue
                optimization = release / scene_id / "optimization_status.json"
                if optimization.exists() and json.loads(optimization.read_text())["status"] == "optimized":
                    future = pool.submit(prepare_one, (str(release), str(source_root), scene_id))
                    pending[future] = scene_id
                    submitted.add(scene_id)
            for future in list(pending):
                if future.done():
                    result = future.result()
                    completed[result["scene_id"]] = result
                    pending.pop(future)
                    print("USD_SCENE", result["scene_id"], result["status"], flush=True)
            progress = dict(target_scenes=262, verified=sum(r["status"] == "verified" for r in completed.values()),
                failed=sum(r["status"] == "failed" for r in completed.values()),
                active_or_queued=len(pending), elapsed_s=time.time() - started,
                published=False, results=sorted(completed.values(), key=lambda row: row["scene_id"]))
            write_json_atomic(release / "usd_progress.json", progress)
            if len(completed) == 262:
                break
            optimization_finished = release / "optimization_finished.json"
            if optimization_finished.exists() and not pending:
                optimization = json.loads(optimization_finished.read_text())
                if optimization["optimized"] != 262:
                    raise ValueError("Optimizer bank incomplete; missing scenes retained, nothing published")
            time.sleep(5)
    if progress["verified"] != 262:
        raise ValueError("USD bank has failed scenes; nothing published")
    return progress


def verify_published_defaults(release, source_root, manifest):
    """Check both production consumers through the shared asset resolver."""
    from pxr import Sdf
    from gr00t.rl.vlnverse_doors.final_selection import load_final_catalog
    from gr00t.rl.simulator.isaacsim.vlnverse_scene import discover_vlnverse_scenes
    from gr00t.rl.simulator.isaacsim.scene_assets import resolve_scene_asset

    data = load_final_catalog()
    if data.get("collision_simplification_release") != manifest["release_id"]:
        raise ValueError("Default door catalog did not switch to this release")
    expected = {row["scene_id"] for row in manifest["scenes"]}
    records = discover_vlnverse_scenes(source_root)
    if {row.scene_id for row in records} != expected:
        raise ValueError("Default pick discovery lost scene inventory")
    checked = []
    for record in records:
        status = json.loads((release / record.scene_id / "usd_status.json").read_text())
        source = record.usd_path.resolve()
        if file_sha256(source) != status["canonical_sha256"]:
            raise ValueError("Published scene differs from verified candidate: " + record.scene_id)
        resolved = resolve_scene_asset(source, provider="vlnverse")
        metadata = Sdf.Layer.FindOrOpen(str(resolved)).customLayerData
        direct = metadata.get("collision_simplification_release") == manifest["release_id"]
        portable = (metadata.get("source_sha256") == status["canonical_sha256"]
                    and Path(metadata.get("source_scene_path", "")).resolve() == source)
        if not (direct or portable):
            raise ValueError("Shared runtime resolver selected stale geometry: " + record.scene_id)
        semantic = json.loads((source.parent / "support_semantics" / "support_grids" /
                               (record.scene_id + ".json")).read_text())
        if semantic["source_sha256"] != status["canonical_sha256"]:
            raise ValueError("Default pick semantics did not switch: " + record.scene_id)
        checked.append(record.scene_id)
    result = dict(passed=True, scenes=len(checked), default_doorways=len(data["doorways"]),
                  shared_provider="vlnverse", release_id=manifest["release_id"])
    write_json_atomic(release / "default_resolution_validation.json", result)
    return result


def publish(release, source_root):
    gate_path = release / "compression_completion_gate.json"
    if gate_path.exists():
        gate = json.loads(gate_path.read_text())
        if gate.get("publication_allowed") is not True:
            raise ValueError("Continued all-Mesh compression and convergence verification incomplete; publication forbidden")
    from gr00t.rl.vlnverse_doors.revision_publication import require_revision_preserved
    require_revision_preserved(
        json.loads((source_root / 'door_assets/runtime_doorways.json').read_text()),
        json.loads((release / 'prepared_catalog.json').read_text()))
    from gr00t.rl.scene.collision_semantics_refresh import tree_hashes, link_or_copy

    manifest = json.loads((release / "source_manifest.json").read_text())
    progress = json.loads((release / "usd_progress.json").read_text())
    validation = json.loads((release / "runtime_validation.json").read_text())
    unit_path = release / "unit_validation.json"
    unit = json.loads(unit_path.read_text())
    repository = Path(__file__).resolve().parents[3]
    if (unit.get("passed") is not True
            or validation.get("unit_validation_sha256") != file_sha256(unit_path)
            or validation.get("source_manifest_sha256") != file_sha256(release / "source_manifest.json")
            or any(file_sha256(repository / name) != digest for name, digest in unit["code_sha256"].items())):
        raise ValueError("Verified publication code or source manifest changed")
    if (len(manifest["scenes"]) != 262 or progress["verified"] != 262
            or validation.get("passed") is not True):
        raise ValueError("Complete USD and runtime verification are required")
    pending_catalog = release / "prepared_catalog.json"
    catalog = json.loads(pending_catalog.read_text())
    prepared = json.loads((release / "catalog_preparation.json").read_text())
    canonical_hashes = {
        row["scene_id"]: file_sha256(release / row["scene_id"] / "canonical.usdc")
        for row in manifest["scenes"]
    }
    if (validation.get("canonical_sha256") != canonical_hashes
            or validation.get("prepared_catalog_sha256") != file_sha256(pending_catalog)
            or prepared.get("prepared_catalog_sha256") != file_sha256(pending_catalog)
            or validation.get("release_id") != manifest["release_id"]):
        raise ValueError("Runtime verification does not bind this exact asset bank and catalog")
    semantic_hashes = {row["scene_id"]: file_sha256(release / row["scene_id"] / "semantic_status.json")
                       for row in manifest["scenes"]}
    if validation.get("semantic_status_sha256") != semantic_hashes:
        raise ValueError("Runtime verification does not bind the refreshed support semantics")
    catalog_path = source_root / "door_assets/runtime_doorways.json"
    if file_sha256(catalog_path) != prepared["source_catalog_sha256"]:
        raise ValueError("Catalog changed after derived grids were prepared")
    original_catalog = release / "original_catalog.json"
    if not original_catalog.exists():
        shutil.copy2(catalog_path, original_catalog)
    elif file_sha256(original_catalog) != file_sha256(catalog_path):
        raise ValueError("Catalog changed after release preparation")
    for row in manifest["scenes"]:
        scene_id = row["scene_id"]
        source = source_root / scene_id / "start_result_navigation.usd"
        state = json.loads((release / scene_id / "usd_status.json").read_text())
        if (state.get("publication_recipe_version") != PUBLICATION_RECIPE_VERSION
                or file_sha256(source) != row["source_sha256"]
                or file_sha256(release / scene_id / "original.usd") != row["source_sha256"]
                or file_sha256(release / scene_id / "canonical.usdc") != state["canonical_sha256"]):
            raise ValueError("Source, backup or verified candidate changed: " + scene_id)
        semantics = json.loads((release / scene_id / "semantic_status.json").read_text())
        if (semantics.get("verified") is not True
                or semantics["canonical_sha256"] != canonical_hashes[scene_id]
                or semantics["source_files"] != tree_hashes(source_root / scene_id / "support_semantics")
                or semantics["output_files"] != tree_hashes(release / scene_id / "support_semantics")):
            raise ValueError("Support semantics changed after validation: " + scene_id)
        backup = release / scene_id / "original_support_semantics"
        if not backup.exists():
            shutil.copytree(source_root / scene_id / "support_semantics", backup, copy_function=link_or_copy)
        elif tree_hashes(backup) != semantics["source_files"]:
            raise ValueError("Original support semantic backup changed: " + scene_id)
    replaced = []
    semantic_replaced = []
    semantic_temporary_paths = []
    try:
        for row in manifest["scenes"]:
            scene_id = row["scene_id"]
            source = source_root / scene_id / "start_result_navigation.usd"
            temporary = source.with_name(source.name + ".publishing")
            shutil.copy2(release / scene_id / "canonical.usdc", temporary)
            previous = source.stat()
            os.chown(temporary, previous.st_uid, previous.st_gid)
            temporary.chmod(previous.st_mode & 0o777)
            temporary.replace(source)
            replaced.append(scene_id)
            semantic_source = source.parent / "support_semantics"
            semantic_temporary = source.parent / "support_semantics.publishing"
            semantic_previous = source.parent / ("support_semantics.previous_" + manifest["release_id"])
            if semantic_temporary.exists() or semantic_previous.exists():
                raise ValueError("Unfinished semantic publication transaction: " + scene_id)
            semantic_temporary_paths.append(semantic_temporary)
            shutil.copytree(release / scene_id / "support_semantics", semantic_temporary, copy_function=link_or_copy)
            for target in semantic_temporary.rglob("*"):
                previous_path = semantic_source / target.relative_to(semantic_temporary)
                if previous_path.exists():
                    previous = previous_path.stat()
                    os.chown(target, previous.st_uid, previous.st_gid)
            semantic_replaced.append((semantic_source, semantic_previous))
            semantic_source.rename(semantic_previous)
            semantic_temporary.rename(semantic_source)
            write_json_atomic(release / "publication_transaction.json", dict(
                status="replacing", replaced_scenes=replaced, release_id=manifest["release_id"]))
        temporary = catalog_path.with_suffix(".publishing")
        shutil.copy2(pending_catalog, temporary)
        from gr00t.rl.vlnverse_doors.exclusions import annotate_catalog, exclusion_for
        catalog = annotate_catalog(catalog)
        temporary.write_text(json.dumps(catalog, ensure_ascii=False, indent=2) + '\n')
        previous = catalog_path.stat()
        os.chown(temporary, previous.st_uid, previous.st_gid)
        temporary.chmod(previous.st_mode & 0o777)
        temporary.replace(catalog_path)
        from gr00t.rl.vlnverse_doors.runtime import resolve_records
        resolve_records([row for row in catalog["doorways"] if not exclusion_for(row)],
                        expand_furniture_contents=False)
        verify_published_defaults(release, source_root, manifest)
    except BaseException:
        for semantic_source, semantic_previous in reversed(semantic_replaced):
            if semantic_previous.exists():
                if semantic_source.exists():
                    shutil.rmtree(semantic_source)
                semantic_previous.rename(semantic_source)
        for temporary in semantic_temporary_paths:
            if temporary.exists():
                shutil.rmtree(temporary)
        for scene_id in reversed(replaced):
            shutil.copy2(release / scene_id / "original.usd",
                         source_root / scene_id / "start_result_navigation.usd")
        shutil.copy2(original_catalog, catalog_path)
        write_json_atomic(release / "publication_transaction.json", dict(status="rolled_back", scenes=replaced))
        raise
    for _, semantic_previous in semantic_replaced:
        if semantic_previous.is_symlink():
            semantic_previous.unlink()
        else:
            shutil.rmtree(semantic_previous)
    receipt = dict(status="published", published=True, scenes=262,
                   catalog_sha256=file_sha256(catalog_path), release_id=manifest["release_id"],
                   source_manifest_sha256=file_sha256(release / "source_manifest.json"),
                   default_resolution_verified=True)
    write_json_atomic(release / "publication.json", receipt)
    write_json_atomic(release / "publication_transaction.json", dict(status="committed", scenes=replaced))
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--asset-root", type=Path, default=Path("/datasets/vlnverse_scenes"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    if args.publish:
        result = publish(args.release.resolve(), args.asset_root.resolve())
    else:
        result = stage_bank(args.release.resolve(), args.asset_root.resolve(), args.workers)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
