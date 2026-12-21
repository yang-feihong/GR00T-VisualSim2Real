"""Validate the frozen recovery inventory, then apply permanent target bans."""
import hashlib
import json
from pathlib import Path

from .asset_bank import RUNTIME_CATALOG_PATH
from .exclusions import EXCLUDED_DOORS, annotate_catalog, exclusion_for

FINAL_CATALOG_PATH = RUNTIME_CATALOG_PATH
# Frozen recovery/inventory identity; active target identity is catalog metadata
# after permanent exclusions, not this historical recovery roster digest.
FINAL_SELECTION_SHA256 = '3c238daa1d0ef8c2dd0dce2eb5305d424023bd9c35fdf47128e39a75aea9cd6d'
INITIAL_CLEARANCE_RULE = 'full_enabled_panel_envelope_width_half_thickness_normal_vertical_2mm_v1'


def load_final_catalog(source=None):
    source = Path(source) if source is not None else FINAL_CATALOG_PATH
    if source.resolve() != FINAL_CATALOG_PATH.resolve():
        raise ValueError('Live VLNVerse tasks use only the final asset inventory catalog: ' + str(FINAL_CATALOG_PATH))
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
    data = annotate_catalog(data)
    data['doorways'] = [row for row in data['doorways'] if not exclusion_for(row)]
    return data


PREFERRED_APPROACH_PATH = FINAL_CATALOG_PATH.parent / 'approach_both_sides_preferred_540.json'
PREFERRED_APPROACH_SHA256 = '4d59590592e8d0440d77f2179c473a134282437d1842c3f53643418f98679702'


def preferred_approach_ids(data):
    """Validate the frozen preferred pool, then apply permanent exclusions."""
    preferred = json.loads(PREFERRED_APPROACH_PATH.read_text())
    ids = [r['asset_id'] for r in preferred['doors']]
    digest = hashlib.sha256('\n'.join(sorted(ids)).encode()).hexdigest()
    if (len(ids) != 540 or len(set(ids)) != 540
            or digest != PREFERRED_APPROACH_SHA256
            or preferred['formal_roster_sha256'] != FINAL_SELECTION_SHA256
            or not set(ids).issubset({r['asset_id'] for r in data['doorways']} | set(EXCLUDED_DOORS))):
        raise ValueError('Preferred540 Approach door identity mismatch')
    return set(ids) - set(EXCLUDED_DOORS)
