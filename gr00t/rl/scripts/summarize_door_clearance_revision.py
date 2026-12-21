"""Export the committed current bank's per-door limits and traceable summary."""
import argparse
import csv
import json
from pathlib import Path

from gr00t.rl.vlnverse_doors.revision_publication import sha,read,write
from gr00t.rl.vlnverse_doors.exclusions import EXCLUDED_DOORS


def summarize(release,source_root):
    release,source_root=Path(release),Path(source_root)
    published=read(release/'publication.json')
    catalog=read(source_root/'door_assets/runtime_doorways.json')
    if (not published.get('published') or published.get('catalog_sha256')!=sha(source_root/'door_assets/runtime_doorways.json')
            or catalog.get('asset_revision',{}).get('release_id')!=release.name
            or read(release/'publication_transaction.json')['status']!='committed'):
        raise ValueError('Export only the exact committed current bank')
    rows=[]
    for record in catalog['doorways']:
        if record['asset_id'] in EXCLUDED_DOORS:
            continue
        metadata=record['geometric_opening_limit']
        evidence=read(metadata['evidence'])
        limiting=evidence['current_geometry'][evidence['limiting_category']]
        event=limiting.get('first_event')
        rows.append(dict(scene_id=record['scene_id'],door_label=record.get('atlas_label',''),
            asset_id=record['asset_id'],max_open_angle_deg=record['max_open_angle_deg'],
            geometric_clear_through_deg=metadata['geometric_clear_through_deg'],
            first_event_lower_deg=event['lower_deg'] if event else '',
            first_event_upper_deg=event['upper_deg'] if event else '',
            blocker=event['sample']['blocker_path'] if event else '',
            limiting_category=evidence['limiting_category'],angular_reserve_deg=.5,
            scan_cap_deg=180.,boundary_kind=metadata['boundary_kind'],
            mechanical_hinge_rating='unknown',minimum_pass_angle_deg=record.get('minimum_pass_angle_deg',''),
            passage_geometry_possible_at_limit=record.get('passage_geometry_possible_at_limit'),
            revision=release.name))
    if len(rows)!=1185 or len({row['asset_id'] for row in rows})!=1185:
        raise ValueError('Committed target export count mismatch')
    rows.sort(key=lambda item:(item['scene_id'],item['door_label'],item['asset_id']))
    path=release/'door_limits_1185.csv'
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    with path.open(encoding='utf-8-sig',newline='') as stream:
        loaded=list(csv.DictReader(stream))
    if ({row['asset_id']:float(row['max_open_angle_deg']) for row in loaded}
            !={row['asset_id']:row['max_open_angle_deg'] for row in rows}):
        raise ValueError('CSV roundtrip mismatch')
    below85=[row for row in rows if row['max_open_angle_deg']<85.]
    if below85:
        with (release/'door_working_limits_below85.csv').open('w',encoding='utf-8-sig',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(below85)
    scenes=[]
    for directory in sorted(release.glob('kujiale_*')):
        if not (directory/'clearance_status.json').exists():continue
        clearance=read(directory/'clearance_status.json')
        semantic=read(directory/'semantic_status.json')
        header=read(directory/'root_metadata_status.json')
        scenes.append(dict(scene_id=directory.name,modified_colliders=len(clearance['edits']),
            normal_static_colliders=clearance['static_colliders_verified'],
            fixed_kinematic_colliders=clearance.get('static_kinematic_colliders_verified',0),
            inherited_sampling_holds=len(semantic.get('inherited_sampling_holds',[])),
            new_unreviewed_semantic_regions_held=len(semantic.get('new_unreviewed_diagnostics_held',[])),
            retained_root_metadata_keys=header['retained_custom_metadata_keys']))
    summary=dict(published=True,passed=True,release_id=release.name,scenes=len(scenes),
        inventory_doors=1187,eligible_targets=1185,permanent_exclusions=list(EXCLUDED_DOORS),
        eligible_target_sha256=catalog['eligible_target_sha256'],catalog_sha256=published['catalog_sha256'],
        opening_side_total_clearance_m=.05,width_margin='one_current_panel_thickness_each_side',
        opposite_side_and_vertical_clearance_m=.002,
        working_limit_range_deg=[min(row['max_open_angle_deg'] for row in rows),max(row['max_open_angle_deg'] for row in rows)],
        working_limits_below90=sum(row['max_open_angle_deg']<90 for row in rows),
        working_limits_below85=len(below85),
        confirmed_geometric_first_events_below90=sum(row['first_event_upper_deg']!='' and row['first_event_upper_deg']<90 for row in rows),
        confirmed_geometric_first_events_below85=sum(row['first_event_upper_deg']!='' and row['first_event_upper_deg']<85 for row in rows),
        clear_to180_scan_cap=sum(row['boundary_kind']=='scan_lower_bound' for row in rows),
        angular_reserve_deg=.5,working_rounding='down_to_0.1_degree',
        mechanical_hinge_rating='unknown; not inferred from scene collision sweep',
        csv=str(path),csv_sha256=sha(path),scene_changes=scenes,
        validation=str(release/'prepublication_validation.json'),
        actual_physx_probe=str(release/'physx_validation.json'),
        unit_validation=str(release/'unit_validation.json'),
        rollback='python -m gr00t.rl.scripts.append_door_clearance_revision --phase rollback --release '+str(release))
    write(release/'revision_summary.json',summary)
    print(json.dumps({key:value for key,value in summary.items() if key!='scene_changes'},ensure_ascii=False))
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release',required=True,type=Path)
    parser.add_argument('--source-root',type=Path,default=Path('/datasets/vlnverse_scenes'))
    args=parser.parse_args();summarize(args.release,args.source_root)
