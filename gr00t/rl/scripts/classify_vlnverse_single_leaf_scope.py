"""Separate user-excluded multi-leaf doors from supported and unknown source layouts."""
import argparse,json,csv
from pathlib import Path
from collections import Counter
from gr00t.rl.vlnverse_doors.source_contract import source_structure
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('datasets/auto_open/vlnverse/all_assets_v2'));a=p.parse_args()
records=[]
for path in sorted((a.root/'scenes').glob('*.json')):
 for asset in json.loads(path.read_text())['assets']:
  record={key:asset[key] for key in ('asset_id','scene_id','source_usd','source_prim','source_atlas_page','source_atlas_label','geometry_status')}
  record.update(source_structure(asset));records.append(record)
assert len(records)==2232
(a.root/'single_leaf_scope.json').write_text(json.dumps(dict(scope='single_leaf_only',assets=records),indent=2)+'\n')
summary=dict(scenes=262,total_assets=len(records),scope_counts=dict(Counter(r['scope_status'] for r in records)),
 original_opening_direction_is_not_changed=True,robot_push_pull_only_selects_spawn_side=True,
 unknown_structure_is_not_rejected=True,multi_leaf_exclusion='explicit_user_scope')
(a.root/'scope_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
with (a.root/'single_leaf_scope.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['asset_id','scene','original_page','original_label','source_prim','scope_status','leaf_count','reason'])
 for r in records:w.writerow([r['asset_id'],r['scene_id'],r['source_atlas_page'],r['source_atlas_label'],r['source_prim'],r['scope_status'],r.get('leaf_count'),r.get('reason','')])
print(json.dumps(summary,indent=2))
