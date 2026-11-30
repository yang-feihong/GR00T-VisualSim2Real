"""Refresh every published doorway grid against staged simplified scenes."""
import argparse
import concurrent.futures
import copy
import json
import multiprocessing
from pathlib import Path
import time

from gr00t.rl.scene.collision_asset_publication import file_sha256, write_json_atomic, PUBLICATION_RECIPE_VERSION


def prepare_scene(job):
    release, scene, records, final_release = job
    release = Path(release)
    canonical = release / scene / "canonical.usdc"
    digest = file_sha256(canonical)
    receipt_path = release / scene / "grid_status.json"
    if receipt_path.exists():
        prior = json.loads(receipt_path.read_text())
        if (prior.get("canonical_sha256") == digest
                and all(Path(r["staged_path"]).is_file()
                        and file_sha256(r["staged_path"]) == r["sha256"]
                        for r in prior.get("grids", []))
                and len(prior.get("grids", [])) == len(records)):
            return prior
    from gr00t.rl.vlnverse_doors.candidate_catalog import build_candidate_grid
    from gr00t.rl.scene.collision_grid import CollisionGrid
    started = time.time()
    grids = []
    for source_record in records:
        record = copy.deepcopy(source_record)
        filename = record["asset_id"].split(":", 1)[1] + ".npz"
        grid_path = release / "grids" / scene / filename
        record["collision_scene_usd"] = str(canonical)
        record["collision_grid"] = str(grid_path)
        grid = build_candidate_grid(record)
        loaded = CollisionGrid.load(grid_path)
        import numpy as np
        if (not np.array_equal(grid.occupied, loaded.occupied)
                or not np.array_equal(grid.lower, loaded.lower)):
            raise ValueError("Grid readback mismatch: " + record["asset_id"])
        grids.append(dict(asset_id=record["asset_id"], staged_path=str(grid_path),
                          final_path=str(Path(final_release) / "grids" / scene / filename),
                          sha256=file_sha256(grid_path), shape=list(grid.occupied.shape),
                          bounds=record.get("collision_grid_bounds_xy_m")))
    result = dict(scene_id=scene, canonical_sha256=digest, grids=grids,
                  elapsed_s=time.time() - started, verified=True)
    write_json_atomic(receipt_path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--asset-root", type=Path, default=Path("/datasets/vlnverse_scenes"))
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    release = args.release.resolve()
    manifest = json.loads((release / "source_manifest.json").read_text())
    catalog_path = args.asset_root / "door_assets/runtime_doorways.json"
    catalog_digest = file_sha256(catalog_path)
    catalog = json.loads(catalog_path.read_text())
    groups = {}
    for row in catalog["doorways"]:
        groups.setdefault(row["scene_id"], []).append(row)
    final_release = args.asset_root / "door_assets/compiled_scenes/releases" / manifest["release_id"]
    pending, submitted, results = {}, set(), {}
    context = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, mp_context=context) as pool:
        while len(results) != len(groups):
            for scene, records in groups.items():
                if scene in submitted:
                    continue
                state = release / scene / "usd_status.json"
                if (state.exists() and json.loads(state.read_text()).get("status") == "verified"
                        and json.loads(state.read_text()).get("publication_recipe_version") == PUBLICATION_RECIPE_VERSION):
                    future = pool.submit(prepare_scene, (str(release), scene, records, str(final_release)))
                    pending[future] = scene
                    submitted.add(scene)
            for future in list(pending):
                if future.done():
                    result = future.result()
                    results[result["scene_id"]] = result
                    pending.pop(future)
                    print("GRIDS", result["scene_id"], len(result["grids"]), flush=True)
            write_json_atomic(release / "grid_progress.json", dict(scenes=len(results),
                target_scenes=len(groups), grids=sum(len(r["grids"]) for r in results.values()),
                target_grids=len(catalog["doorways"])))
            if len(results) != len(groups):
                time.sleep(5)
    grid_rows = {r["asset_id"]: r for result in results.values() for r in result["grids"]}
    for row in catalog["doorways"]:
        grid = grid_rows[row["asset_id"]]
        row["collision_grid"] = grid["final_path"]
        row["source_root_sha256"] = results[row["scene_id"]]["canonical_sha256"]
        if grid["bounds"] is not None:
            row["collision_grid_bounds_xy_m"] = grid["bounds"]
    catalog["compiled_scene_release"] = str(final_release)
    catalog["collision_simplification_release"] = manifest["release_id"]
    if file_sha256(catalog_path) != catalog_digest:
        raise ValueError("Formal catalog changed during preparation")
    write_json_atomic(release / "prepared_catalog.json", catalog)
    write_json_atomic(release / "catalog_preparation.json", dict(
        source_catalog_sha256=catalog_digest,
        prepared_catalog_sha256=file_sha256(release / "prepared_catalog.json"),
        doorways=len(grid_rows), scenes=len(results), verified=True))


if __name__ == "__main__":
    main()
