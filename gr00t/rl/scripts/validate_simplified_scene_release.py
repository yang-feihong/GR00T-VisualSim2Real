"""Audit complete release evidence and bind the exact publishable asset bank."""
import argparse
from collections import Counter
import copy
import csv
import hashlib
import json
from pathlib import Path
import time


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def validate(release, source_root):
    manifest_path = release / "source_manifest.json"
    manifest_sha = sha(manifest_path)
    manifest = read(manifest_path)
    assert len(manifest["scenes"]) == 262
    assert len({r["scene_id"] for r in manifest["scenes"]}) == 262
    assert read(release / "optimization_finished.json")["optimized"] == 262
    assert read(release / "usd_progress.json")["verified"] == 262
    assert read(release / "semantic_progress.json")["verified"] == 262
    grids = read(release / "grid_progress.json")
    assert (grids["scenes"], grids["grids"]) == (260, 1187)
    assert read(release / "main_smoke_validation.json")["passed"] is True
    assert read(release / "main_collision_parse_validation.json")["passed"] is True
    assert read(release / "physx_collision_child_probe_v3.json")["passed"] is True
    unit = read(release / "unit_validation.json")
    assert unit["passed"] is True and len(unit["code_sha256"]) >= 5
    repository = Path(__file__).resolve().parents[3]
    assert all(sha(repository / name) == digest for name, digest in unit["code_sha256"].items())
    pending = release / "prepared_catalog.json"
    catalog = read(pending)
    original_catalog = read(source_root / "door_assets/runtime_doorways.json")
    assert len(catalog["doorways"]) == 1187
    expected_catalog = copy.deepcopy(original_catalog)
    final_release = str(Path(original_catalog["compiled_scene_release"]).parent / manifest["release_id"])
    expected_catalog["compiled_scene_release"] = final_release
    expected_catalog["collision_simplification_release"] = manifest["release_id"]
    by_id = {r["asset_id"]: r for r in expected_catalog["doorways"]}
    physical_targets = {}
    for row in original_catalog["doorways"]:
        physical_targets.setdefault(row["scene_id"], set()).add("/Root" + row["scene_mechanism_path"])
    semantic_module = release / "recipe/semantic_backend_snapshot/gr00t/rl/scene/collision_semantics_refresh.py"
    semantic_algorithm = hashlib.sha256((sha(semantic_module) +
        sha(release / "recipe/support_semantic_categories.json")).encode()).hexdigest()
    scene_rows, canonical_hashes, semantic_hashes = [], {}, {}
    terminations, raw_statuses, orientation_actions = Counter(), Counter(), Counter()
    processed = source_triangles = published_triangles = changed = unchanged = 0
    maximum_observed_mm = maximum_export_error_m = 0.
    for row in manifest["scenes"]:
        scene = row["scene_id"]
        directory = release / scene
        usd = read(directory / "usd_status.json")
        receipt = read(directory / "canonical.json")
        assert usd["status"] == "verified" and usd["publication_recipe_version"] == manifest["publication_recipe_version"]
        canonical_hashes[scene] = sha(directory / "canonical.usdc")
        assert canonical_hashes[scene] == usd["canonical_sha256"] == receipt["canonical_sha256"]
        assert receipt["source_sha256"] == row["source_sha256"] == sha(directory / "original.usd")
        assert receipt["source_meshes"] == row["mesh_count_expected"]
        assert receipt["changed_meshes"] + receipt["unchanged_meshes"] == row["mesh_count_expected"]
        assert physical_targets.get(scene, set()).issubset({r["path"] for r in receipt["dynamic_mechanism_checks"]})
        state = read(directory / "optimization_status.json")
        assert state["status"] == "optimized"
        result_dir = release / "work" / Path(state["summary"]).parent.name
        arithmetic_seeds = None
        if manifest.get("algorithm", {}).get("step_mm") == .2:
            seed_path = directory / "one_mm_seeds.json"
            assert sha(seed_path) == manifest["one_mm_seed_sha256"][scene]
            arithmetic_seeds = read(seed_path)["records"]
        ranks, original_count, final_count = set(), 0, 0
        with (result_dir / "mesh_results.jsonl").open() as stream:
            for line in stream:
                result = json.loads(line)
                assert result["rank"] not in ranks
                ranks.add(result["rank"])
                assert result["status"] in ("simplified_validated", "kept_algorithm_converged", "kept_empty")
                assert result.get("observed_maximum_mm", 0.) <= .95
                if manifest.get("algorithm", {}).get("step_mm") == .2 and result["original_triangles"]:
                    assert result["algorithm"] == "ordinary_qem_arithmetic_0p2mm_v2"
                    trials = result["trials"]
                    assert trials and trials[0]["tick"] == 5
                    ticks = [trial["tick"] for trial in trials]
                    direction = 1 if trials[0]["accepted"] else -1
                    assert all(b - a == direction for a, b in zip(ticks, ticks[1:]))
                    assert all(abs(trial["tolerance_m"] - trial["tick"] * .0002) < 1e-12
                               for trial in trials)
                    valid = [trial for trial in trials if trial["accepted"]]
                    assert all(trial["maximum_mm"] <= .95 for trial in valid)
                    assert result["final_triangles"] == min(
                        [result["original_triangles"]] + [trial["triangles"] for trial in valid])
                    if direction == 1:
                        assert not trials[-1]["accepted"] or trials[-1].get("backend_converged")
                    else:
                        assert trials[-1]["accepted"] or ticks[-1] == 0
                    if result.get("reused_initial_1mm"):
                        seed = arithmetic_seeds[str(result["rank"])]
                        assert trials[0]["historical_record_sha256"] == seed["historical_record_sha256"]
                        assert trials[0]["accepted"] == seed["accepted"]
                maximum_observed_mm = max(maximum_observed_mm, result.get("observed_maximum_mm", 0.))
                original_count += result["original_triangles"]
                final_count += result["final_triangles"]
                raw_statuses[result["status"]] += 1
                terminations[result["termination"]] += 1
        assert len(ranks) == row["mesh_count_expected"]
        assert original_count == row["original_triangles_expected"]
        assert final_count == receipt["optimizer_triangles"]
        for edit in receipt["edits"]:
            error = edit["source_quantization_m"] + edit["exported_vertex_error_m"]
            assert error <= .00005
            maximum_export_error_m = max(maximum_export_error_m, error)
        orientation_actions.update(r["action"] for r in receipt["planar_orientation_checks"])
        semantic = read(directory / "semantic_status.json")
        assert semantic["verified"] and semantic["canonical_sha256"] == canonical_hashes[scene]
        assert semantic["algorithm_sha256"] == semantic_algorithm
        semantic_hashes[scene] = sha(directory / "semantic_status.json")
        semantic_meta = read(directory / "support_semantics/support_grids" / (scene + ".json"))
        assert semantic_meta["candidate_asset_count"] == len(semantic_meta["objects"])
        assert semantic_meta["source_sha256"] == canonical_hashes[scene]
        for obj in semantic_meta["objects"]:
            assert obj["qualified_center_samples"] > 0
            assert obj["height_min_m"] >= -.020001 and obj["height_max_m"] <= 1.050001
        if scene in physical_targets:
            grid_receipt = read(directory / "grid_status.json")
            assert grid_receipt["canonical_sha256"] == canonical_hashes[scene]
            for item in grid_receipt["grids"]:
                path = release / "grids" / scene / Path(item["staged_path"]).name
                assert sha(path) == item["sha256"]
                expected = by_id[item["asset_id"]]
                expected["source_root_sha256"] = canonical_hashes[scene]
                expected["collision_grid"] = item["final_path"]
                assert item["final_path"] == str(Path(final_release) / "grids" / scene / path.name)
                if item["bounds"] is not None:
                    expected["collision_grid_bounds_xy_m"] = item["bounds"]
        processed += len(ranks)
        source_triangles += original_count
        published_triangles += receipt["collision_triangles"]
        changed += receipt["changed_meshes"]
        unchanged += receipt["unchanged_meshes"]
        scene_rows.append(dict(scene_id=scene, meshes=len(ranks), original_triangles=original_count,
            published_triangles=receipt["collision_triangles"], changed_meshes=receipt["changed_meshes"],
            unchanged_meshes=receipt["unchanged_meshes"],
            reduction_percent=100. * (1. - receipt["collision_triangles"] / max(1, original_count)),
            semantic_regions=semantic["semantic_regions"],
            reprobed_support_cells=semantic["support_cells_tested"]))
    assert processed == manifest["total_expected_meshes"] == 659749
    assert source_triangles == sum(r["original_triangles_expected"] for r in manifest["scenes"])
    assert catalog == expected_catalog, "Door roster or policy changed beyond the permitted fingerprints/grids"
    smoke = read(release / "main_smoke_validation.json")
    assert all(r["canonical_sha256"] == canonical_hashes[smoke["scene_id"]] for r in smoke["checks"])
    assert sha(manifest_path) == manifest_sha, "Source manifest changed during verification"
    summary = dict(scenes=262, meshes=processed, original_triangles=source_triangles,
        published_triangles=published_triangles, reduction_percent=100. * (1. - published_triangles / source_triangles),
        changed_meshes=changed, unchanged_meshes=unchanged,
        raw_optimizer_statuses=dict(raw_statuses), termination_reasons=dict(terminations),
        planar_orientation_actions=dict(orientation_actions), maximum_observed_mm=maximum_observed_mm,
        maximum_export_error_m=maximum_export_error_m, doorways=1187, planning_grids=1187,
        reprobed_support_cells=sum(r["reprobed_support_cells"] for r in scene_rows))
    with (release / "scene_results.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(scene_rows[0]))
        writer.writeheader()
        writer.writerows(scene_rows)
    write(release / "release_summary.json", summary)
    result = dict(passed=True, release_id=manifest["release_id"], source_manifest_sha256=manifest_sha,
        canonical_sha256=canonical_hashes, semantic_status_sha256=semantic_hashes,
        prepared_catalog_sha256=sha(pending), summary=summary,
        main_smoke_sha256=sha(release / "main_smoke_validation.json"),
        physical_probe_sha256=sha(release / "physx_collision_child_probe_v3.json"),
        unit_validation_sha256=sha(release / "unit_validation.json"),
        geometry_standard=dict(sampled_bidirectional_limit_m=.00095, export_additional_limit_m=.00005,
                               continuous_hausdorff_proof=False),
        validation_scope="All Mesh/USD coverage and preserved opinions; all support grids; representative PhysX and 100-step main-entry checks")
    write(release / "runtime_validation.json", result)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    if args.wait:
        while True:
            try:
                done = (read(args.release / "optimization_finished.json")["optimized"] == 262
                    and read(args.release / "usd_progress.json")["verified"] == 262
                    and read(args.release / "semantic_progress.json")["verified"] == 262
                    and (args.release / "prepared_catalog.json").is_file())
                if done:
                    break
            except (FileNotFoundError, json.JSONDecodeError):
                pass
            time.sleep(5)
    print(json.dumps(validate(args.release, args.asset_root), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
