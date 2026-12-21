"""Permanent target exclusions apply even to explicit IDs and historical replay."""
import copy
import hashlib
import json
from pathlib import Path

POLICY_PATH = Path(__file__).resolve().parents[1] / 'config/vlnverse/permanent_door_exclusions.json'
_POLICY = json.loads(POLICY_PATH.read_text())
EXCLUDED_DOORS = {row['asset_id']: row for row in _POLICY['doors']}


def exclusion_for(record):
    # Check both aliases: a stale or inconsistent asset_id must not hide the ID.
    return next((EXCLUDED_DOORS[key] for key in (record.get('asset_id'), record.get('id'))
                 if key in EXCLUDED_DOORS), None)


def require_allowed_target(record):
    excluded = exclusion_for(record)
    if excluded:
        raise ValueError('Permanently excluded VLNVerse door: ' + excluded['asset_id']
                         + ' — ' + excluded['reason_zh'])


def annotate_catalog(data):
    """Keep the recovery inventory intact, explicitly mark unavailable targets."""
    data = copy.deepcopy(data)
    for row in data['doorways']:
        excluded = exclusion_for(row)
        if excluded:
            row['target_eligibility'] = dict(allowed=False, permanent=True,
                                            reason_zh=excluded['reason_zh'],
                                            policy='permanent_door_exclusions.json')
    data['permanent_target_exclusions'] = list(EXCLUDED_DOORS)
    data['inventory_door_count'] = len(data['doorways'])
    data['eligible_target_count'] = sum(not exclusion_for(row) for row in data['doorways'])
    data['eligible_target_sha256'] = hashlib.sha256('\n'.join(sorted(
        row['asset_id'] for row in data['doorways'] if not exclusion_for(row))).encode()).hexdigest()
    return data
