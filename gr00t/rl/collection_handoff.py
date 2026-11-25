"""Resolve an explicit seed handoff's verified canonical dataset at launch time."""

import json
from pathlib import Path


def handoff_canonical(manifest, task, seeds):
    path = Path(manifest)
    if not path.exists():
        return None
    expected = sorted(seeds)
    matches = [row for row in json.loads(path.read_text())['batches']
               if row['task'] == task and sorted(row['seeds']) == expected]
    if not matches:
        return None
    if len(matches) != 1:
        raise ValueError('Ambiguous seed handoff manifest')
    root = matches[0].get('canonical')
    if root is None:
        return None
    root = Path(root)
    report = json.loads((root/'acceptance_report.json').read_text())
    if (sorted(report.get('requested_seeds', [])) != expected
            or report.get('total_episodes') != len(expected)
            or report.get('exceptions') or not report.get('accepted_episodes')
            or report.get('ee_recording_mode') != 'physical'
            or not (root/'workflow_source.json').is_file()
            or (root/'simulation_integrity_error.json').exists()):
        raise ValueError('Handoff canonical is incomplete or does not match the allocation')
    # The official launcher's full task, manifest and episode checks still apply.
    return str(root)
