"""Preserve the current source's root camera/render metadata in the wrapper.

Layer custom data is not inherited by Sdf.Layer.GetRootLayer(). A new scene
entry must carry it explicitly. This step changes ONLY customLayerData, never
prim opinions, units, axes, variants, sublayer paths or collision data.
"""
import hashlib
import json
from pathlib import Path
import shutil


def verify(release,scene):
    from pxr import Sdf
    directory=Path(release)/scene
    original=Sdf.Layer.FindOrOpen(str(directory/'original_source.usd'))
    current=Sdf.Layer.FindOrOpen(str(directory/'canonical.usdc'))
    for key in ('defaultPrim','upAxis','metersPerUnit'):
        if original.pseudoRoot.GetInfo(key)!=current.pseudoRoot.GetInfo(key):
            raise ValueError('Current root metadata differs from the accepted source: '+scene+':'+key)
    expected=original.customLayerData
    actual=current.customLayerData
    if any(key not in actual or actual[key]!=value for key,value in expected.items()):
        raise ValueError('Accepted root camera/render/provenance metadata lost: '+scene)
    if actual.get('opening_clearance_revision')!=Path(release).name:
        raise ValueError('Root metadata has no current revision identity')
    return sorted(expected)


def preserve(release,scene):
    from pxr import Sdf
    from .revision_publication import sha,read,write
    release=Path(release);directory=release/scene
    original=Sdf.Layer.FindOrOpen(str(directory/'original_source.usd'))
    canonical=directory/'canonical.usdc'
    current=Sdf.Layer.FindOrOpen(str(canonical))
    status_path=directory/'root_metadata_status.json'
    if status_path.exists():
        verify(release,scene)
        status=read(status_path)
        # Later accepted passes may append a sublayer; this certificate records
        # its own metadata-only transition and must not overwrite those passes.
        return status
    for key in ('defaultPrim','upAxis','metersPerUnit'):
        if original.pseudoRoot.GetInfo(key)!=current.pseudoRoot.GetInfo(key):
            raise ValueError('Unexpected root placement contract before header preservation: '+scene)
    receipt_path=directory/'clearance_status.json'
    receipt=read(receipt_path)
    before_sha=sha(canonical)
    before_identity=hashlib.sha256(json.dumps(receipt['output_sha256'],sort_keys=True).encode()).hexdigest()
    layers={path:sha(path) for path in current.subLayerPaths}
    sublayers=list(current.subLayerPaths)
    if len(current.rootPrims):
        raise ValueError('Scene entry should contain header/sublayers only')
    expected=dict(original.customLayerData)
    actual=dict(current.customLayerData)
    if any(key in actual and actual[key]!=value for key,value in expected.items()):
        raise ValueError('Root custom metadata has a conflicting later change')
    shutil.copy2(canonical,directory/'canonical_before_root_metadata.usdc')
    shutil.copy2(receipt_path,directory/'clearance_status_before_root_metadata.json')
    actual.update(expected)
    actual.update(opening_clearance_revision=release.name,
                  opening_clearance_input_sha256=receipt['source_sha256'])
    current.customLayerData=actual
    current.Save()
    after_sha=sha(canonical)
    if list(current.subLayerPaths)!=sublayers or any(sha(p)!=v for p,v in layers.items()):
        raise ValueError('Non-geometric header preservation changed a referenced layer')
    preserved=verify(release,scene)
    receipt['output_sha256'][str(canonical)]=after_sha
    receipt['canonical_sha256']=after_sha
    receipt['root_metadata_preservation']=str(status_path)
    write(receipt_path,receipt)
    identity=hashlib.sha256(json.dumps(receipt['output_sha256'],sort_keys=True).encode()).hexdigest()
    status=dict(scene_id=scene,status='verified',canonical_before_sha256=before_sha,
        canonical_after_sha256=after_sha,retained_custom_metadata_keys=preserved,
        referenced_layers_sha256_unchanged=layers,
        prim_opinions_units_axes_variants_and_sublayers_unchanged=True,
        original_collision_input_identity=before_identity,new_collision_input_identity=identity,
        measurement_rebinding='only exact previous collision-input identities; retain original evidence',
        rebound_measurements=[])
    # Reuse a measurement ONLY if its complete collision-layer identity matches.
    # Keep both the original evidence and this metadata-only certificate.
    results=release/'analysis/results'
    archive=release/'analysis/root_header_original_evidence'
    archive.mkdir(parents=True,exist_ok=True)
    if results.exists():
        for path in results.glob(scene+'_*.json'):
            evidence=read(path)
            if (evidence.get('source_scene_sha256')!=before_sha
                    or evidence.get('angle_input_collision_identity')!=before_identity):
                continue
            backup=archive/(path.stem+'_'+before_sha[:12]+'.json')
            if not backup.exists():shutil.copy2(path,backup)
            evidence['source_scene_sha256']=after_sha
            evidence['angle_input_collision_identity']=identity
            evidence['metadata_only_source_rebinding']=dict(original_evidence=str(backup),
                certificate=str(status_path),no_geometry_or_distance_queries_changed=True)
            write(path,evidence)
            status['rebound_measurements'].append(evidence['asset_id'])
    cache=release/'analysis/cache'
    meta=cache/(scene+'_surfaces.json')
    if meta.exists():
        info=read(meta)
        if (info.get('source_sha256')==before_sha
                and info.get('append_collision_identity')==before_identity):
            info.update(source_sha256=after_sha,append_collision_identity=identity,
                        metadata_only_source_rebinding=str(status_path))
            write(meta,info)
            scope=cache/(scene+'_sweep_scope.json')
            if scope.exists():
                index=read(scope)
                if index.get('source_sha256')==before_sha:
                    index.update(source_sha256=after_sha,metadata_only_source_rebinding=str(status_path))
                    write(scope,index)
    write(status_path,status)
    return status
