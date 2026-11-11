"""The user-accepted live door set; historical replay retains its own records."""
import hashlib
import json
from pathlib import Path

FINAL_CATALOG_PATH = Path(__file__).resolve().parents[3] / 'datasets/auto_open/vlnverse/final_selected_1187_20261111/runtime_doorways.json'
FINAL_SELECTION_SHA256 = '3c238daa1d0ef8c2dd0dce2eb5305d424023bd9c35fdf47128e39a75aea9cd6d'
INITIAL_CLEARANCE_RULE = 'full_enabled_panel_envelope_width_half_thickness_normal_vertical_2mm_v1'


def load_final_catalog(source=None):
    source = Path(source) if source is not None else FINAL_CATALOG_PATH
    if source.resolve() != FINAL_CATALOG_PATH.resolve():
        raise ValueError('Live VLNVerse tasks use only the final 1187-door catalog: ' + str(FINAL_CATALOG_PATH))
    data = json.loads(source.read_text())
    rows = data['doorways']
    ids = [r['asset_id'] for r in rows]
    digest = hashlib.sha256('\n'.join(sorted(ids)).encode()).hexdigest()
    if (data.get('schema') != 'vlnverse_doorways_v1'
            or data.get('selection_contract') != 'user_final_1187_v1'
            or data.get('initial_clearance_rule') != INITIAL_CLEARANCE_RULE
            or len(ids) != 1187 or len(set(ids)) != 1187
            or digest != FINAL_SELECTION_SHA256
            or any(r['id'] != r['asset_id'] or not r.get('native_candidate_result')
                   or r.get('task_environment', {}).get('classification') != 'interior'
                   or r.get('initial_clearance', {}).get('rule') != INITIAL_CLEARANCE_RULE
                   or r.get('initial_clearance', {}).get('geometric_verification_passed') is not True
                   for r in rows)):
        raise ValueError('Final VLNVerse selection identity mismatch')
    return data
