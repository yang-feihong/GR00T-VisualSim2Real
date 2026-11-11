"""Measure the complete adapted asset bank for the native runtime entrance.

This catalog describes asset geometry only. It contains no robot spawn library
and does not assert that the physical or robot acceptance has passed.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path


def measure(entry, grid_root):
    from gr00t.rl.vlnverse_doors.candidate_catalog import measure_candidate
    candidate = json.loads(Path(entry['result_path']).read_text())
    scene, name = entry['asset_id'].split(':')
    record = measure_candidate(candidate, entry['result_path'], grid_root / scene / (name + '.npz'))
    return record


def main():
    from gr00t.rl.vlnverse_doors.catalog import SCHEMA
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    entries = json.loads((args.root / 'summary.json').read_text())['results']
    rows, errors = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(measure, e, args.root / 'runtime_grids'): e for e in entries}
        for job in as_completed(jobs):
            try:
                rows.append(job.result())
            except Exception as error:
                errors.append(dict(asset_id=jobs[job]['asset_id'], error=str(error), error_type=type(error).__name__))
            if (len(rows) + len(errors)) % 100 == 0:
                print('CATALOG_MEASURED', len(rows), 'errors', len(errors), flush=True)
    audit = dict(target=len(entries), measured=len(rows), errors=errors,
                 physics_acceptance_claimed=False, robot_workflow_validated=False,
                 spawn_positions_generated=False, per_door_runtime_exceptions=False)
    (args.root / 'runtime_catalog_measurement.json').write_text(json.dumps(audit, indent=2) + '\n')
    if errors:
        raise RuntimeError('Catalog measurement incomplete; see runtime_catalog_measurement.json')
    catalog = dict(schema=SCHEMA, source_candidate_bank=str(args.root),
                   geometry_policy='adapted_native_candidate_required',
                   scene_corrections='mandatory', doorways=sorted(rows, key=lambda r: r['id']))
    destination = args.root / 'runtime_doorways.json'
    temporary = destination.with_suffix('.tmp')
    temporary.write_text(json.dumps(catalog, indent=2) + '\n')
    temporary.replace(destination)
    print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    main()
