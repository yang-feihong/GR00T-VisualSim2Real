"""Batch reports retain exact snapshot identity without repeating mesh arrays."""
import copy,json
from gr00t.rl.simulator.isaacsim.asset_provenance import reference_asset_snapshots


def test_snapshot_reference_retains_hash_and_resolves_to_complete_payload(tmp_path):
    snapshot={'stage_prim_path':'/World/door','sha256':'pinned','prims':[{'points':list(range(1000))}]}
    row={'episode_index':0,'seed':73,'reasons':['stage_prefix'],
         'provenance':{'seed':73,'joint_positions':[.1,.2],'door_asset':snapshot}}
    original=copy.deepcopy(row)
    source=tmp_path/'shards/episode-seed73/meta/simulation_provenance.json'
    source.parent.mkdir(parents=True)
    source.write_text(json.dumps({'episodes':{'0':row['provenance']}}))
    shard=reference_asset_snapshots(row,path='meta/simulation_provenance.json',pointer_prefix='/episodes/0')
    batch=reference_asset_snapshots(shard,path='unused',pointer_prefix='unused',reference_prefix='shards/episode-seed73')
    asset=batch['provenance']['door_asset']
    assert asset['sha256']=='pinned' and 'prims' not in asset
    ref=asset['snapshot_reference'];resolved=json.loads((tmp_path/ref['path']).read_text())
    for key in ref['json_pointer'].split('/')[1:]:resolved=resolved[key]
    assert resolved==snapshot
    assert batch['provenance']['joint_positions']==[.1,.2]
    assert row==original


def test_legacy_shard_full_snapshot_points_to_existing_shard_report():
    row={'provenance':{'door_asset':{'stage_prim_path':'/door','sha256':'x','prims':[]}}}
    result=reference_asset_snapshots(row,path='shards/a/meta/acceptance_report.json',pointer_prefix='/quarantine/0/provenance',reference_prefix='shards/a')
    assert result['provenance']['door_asset']['snapshot_reference']=={
        'path':'shards/a/meta/acceptance_report.json','json_pointer':'/quarantine/0/provenance/door_asset'}
