"""Persistent native-door assets, independent of disposable experiment output."""

import os
from pathlib import Path


# The host mounts /mnt/data2/.../vlnverse_scenes at this container path.
# Native door derivatives belong to their scene asset store, not task code or
# disposable experiment output. Use the same override as source-scene loading.
ASSET_ROOT = Path(os.environ.get("VLNVERSE_SCENES_ROOT", "/datasets/vlnverse_scenes")) / "door_assets"
ACCEPTED_SELECTION_PATH = ASSET_ROOT / "accepted_selection.json"
RUNTIME_CATALOG_PATH = ASSET_ROOT / "runtime_doorways.json"


def load_accepted_roster(path=ACCEPTED_SELECTION_PATH):
    """Validate the immutable recovery scope before any offline phase writes."""
    import hashlib
    import json
    from .final_selection import FINAL_SELECTION_SHA256

    path = Path(path)
    rows = json.loads(path.read_text())['doorways']
    ids = sorted(row['asset_id'] for row in rows)
    if (len(ids) != 1187 or len(set(ids)) != 1187
            or hashlib.sha256('\n'.join(ids).encode()).hexdigest() != FINAL_SELECTION_SHA256):
        raise ValueError('Recovery requires the exact user-accepted 1187-door roster')
    excluded_path = path.parent / 'excluded_35.json'
    excluded = json.loads(excluded_path.read_text())['asset_ids']
    if len(excluded) != 35 or len(set(excluded)) != 35 or set(ids).intersection(excluded):
        raise ValueError('Recovery exclusion roster mismatch')
    return rows
