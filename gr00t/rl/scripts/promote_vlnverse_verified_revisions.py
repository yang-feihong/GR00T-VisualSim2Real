"""Publish an asset manifest; never introduce per-door runtime rules.

Only a verified passing derivative replaces its baseline. Unresolved proposals
stay in their evidence banks until their benefit has actually been demonstrated.
"""
import argparse
import json
from pathlib import Path

from gr00t.rl.scripts.summarize_vlnverse_adaptation_progress import assess


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--progress',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();baseline=json.loads((a.root/'summary.json').read_text())['results']
    progress=json.loads(a.progress.read_text());by_id={r['asset_id']:r for r in progress['results']}
    if set(by_id)!={e['asset_id'] for e in baseline}:raise ValueError('promotion_scope_mismatch')
    rows=[];promoted=0
    for entry in baseline:
        row=by_id[entry['asset_id']];chosen=entry.copy()
        if row['category']=='reference_motion_passed':
            path=Path(row['selected_result']['candidate_result'])
            candidate=json.loads(path.read_text())
            if candidate['asset_id']!=entry['asset_id']:raise ValueError('promotion_asset_identity_mismatch')
            candidate_entry=dict(entry,result_path=str(path))
            verified=assess(candidate_entry,path.parent.parent,'physics_reach85_v5',
                            physics_result_path=row['selected_result']['physics_result'])
            if verified['category']!='reference_motion_passed':raise ValueError('promotion_acceptance_no_longer_valid')
            chosen=dict(candidate_entry,physics_acceptance_result=row['selected_result']['physics_result'])
            promoted+=str(path)!=entry['result_path']
        rows.append(chosen)
    a.output.mkdir(parents=True,exist_ok=True)
    summary=dict(total_candidates=len(rows),baseline=str(a.root),progress=str(a.progress),
                 verified_revisions_promoted=promoted,unresolved_revisions_promoted=False,
                 robot_workflow_validated=False,complete_objective=False,results=rows)
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='results'},indent=2))


if __name__=='__main__':main()
