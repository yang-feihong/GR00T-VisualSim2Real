"""Losslessly reference the audited CAD bank instead of storing duplicate meshes.

Generated geometry, UVs and transforms must audit identically before atomic
replacement. All referenced files stay inside the repository's ignored bank.
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


def compact_one(path):
    from pxr import Usd
    from gr00t.rl.vlnverse_doors.source_geometry import GEOMETRY_ATTRIBUTES
    from gr00t.rl.vlnverse_doors.native_articulation import audit_native_initial_geometry
    path=Path(path);result=json.loads(path.read_text());usd=result.get('generated_usd')
    if not usd:return None
    usd=Path(usd);source=json.loads(Path(result['source_checkpoint']).read_text())
    source_usd=Path(source['geometry_usd']).resolve()
    mapping={m['source_prim']:m['destination_prim'] for m in source['meshes']}
    mapping.update({m['path']:m['destination_prim'] for m in source.get('nonmesh_geometry',[])})
    rows=result.get('copied_geometry',result.get('assembly',{}).get('copied_geometry'))
    if not rows:raise ValueError('No complete geometry audit mapping: '+str(path))
    stage=Usd.Stage.Open(str(usd));audit_native_initial_geometry(stage,rows)
    before=usd.stat().st_size
    relative=os.path.relpath(source_usd,usd.resolve().parent)
    for row in rows:
        prim=stage.GetPrimAtPath(row['destination_prim'])
        for attribute in list(prim.GetAttributes()):
            name=attribute.GetName()
            if name in GEOMETRY_ATTRIBUTES or name.startswith('primvars:'):prim.RemoveProperty(name)
        prim.GetReferences().ClearReferences()
        prim.GetReferences().AddReference(relative,mapping[row['source_prim']])
    audit_native_initial_geometry(stage,rows)
    temporary=usd.with_name(usd.stem+'.compact_tmp.usdc')
    stage.GetRootLayer().Export(str(temporary))
    check=Usd.Stage.Open(str(temporary));audit=audit_native_initial_geometry(check,rows)
    after=temporary.stat().st_size
    if after<before:
        os.replace(temporary,usd)
    else:
        temporary.unlink();after=before
    return dict(asset_id=result['asset_id'],usd=str(usd),bytes_before=before,bytes_after=after,
        source_geometry_reference=relative,audit=audit)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('datasets/auto_open/vlnverse'))
    parser.add_argument('--workers',type=int,default=2);parser.add_argument('--limit',type=int,default=0)
    args=parser.parse_args();paths=[]
    for name in ('batch_hinge_probes','batch_handle_bindings'):
        paths.extend(sorted((args.root/name).glob('kujiale*/*.json')))
    if args.limit:paths=paths[:args.limit]
    output=args.root/'geometry_reference_compaction';output.mkdir(exist_ok=True);rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(compact_one,[str(p) for p in paths]):
            if result is None:continue
            rows.append(result)
            if len(rows)%100==0:print('COMPACTED',len(rows),flush=True)
    summary=dict(assets=len(rows),bytes_before=sum(r['bytes_before'] for r in rows),bytes_after=sum(r['bytes_after'] for r in rows),
        geometry_and_physics_values_changed=False,results=rows)
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='results'}),flush=True)


if __name__=='__main__':main()
