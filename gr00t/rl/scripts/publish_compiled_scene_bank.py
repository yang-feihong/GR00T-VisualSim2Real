"""Prepare canonical scene layers and grids, then publish the verified bank."""
import argparse
import concurrent.futures
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import time


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    if path.name == 'runtime_doorways.json':
        from gr00t.rl.vlnverse_doors.exclusions import annotate_catalog
        value = annotate_catalog(value)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    if path.exists():
        previous = path.stat()
        os.chown(temporary, previous.st_uid, previous.st_gid)
        temporary.chmod(previous.st_mode & 0o777)
    temporary.replace(path)


def grid_job(record):
    import ctypes
    import gc
    from gr00t.rl.vlnverse_doors.candidate_catalog import build_candidate_grid
    build_candidate_grid(record)
    gc.collect()
    ctypes.CDLL(None).malloc_trim(0)
    return record


def relocate(value, old, new):
    if isinstance(value, str):
        return new + value[len(old):] if value.startswith(old + '/') else value
    if isinstance(value, list):
        return [relocate(item, old, new) for item in value]
    if isinstance(value, dict):
        return {key: relocate(item, old, new) for key, item in value.items()}
    return value


def portable_path(value, source):
    marker = '/' + source.parent.name + '/'
    normalized = value.replace('\\', '/')
    if marker in normalized:
        suffix = normalized.split(marker, 1)[1]
        local = source.parent / suffix
        if '..' not in Path(suffix).parts and local.is_file() and not Path(value).is_file():
            return str(local)
    return value


def resume_grids(args, catalog_path):
    """Resume an interrupted preparation without recomposing canonical layers."""
    started = time.perf_counter()
    release = args.release
    original_hash = digest(catalog_path)
    catalog = json.loads((release / 'runtime_doorways.json').read_text())
    prepared = {}
    for scene in sorted({row['scene_id'] for row in catalog['doorways']}):
        directory = release / scene
        clearance = json.loads((directory / 'clearance.json').read_text())
        source = Path(clearance['source'])
        target = directory / 'canonical.usdc'
        if digest(source) != clearance['source_sha256'] or not target.is_file():
            raise ValueError('Incomplete or changed canonical preparation: ' + scene)
        prepared[scene] = dict(source=str(source), old_sha256=digest(source),
            prepared=str(target), sha256=digest(target))
    if len(prepared) != 260 or len(catalog['doorways']) != 1187:
        raise ValueError('Incomplete canonical roster')
    pending = []
    for row in catalog['doorways']:
        info = prepared[row['scene_id']]
        row.update(source_usd=info['prepared'], scene_usd_path=info['prepared'],
            collision_scene_usd=info['prepared'], source_root_sha256=info['sha256'],
            collision_grid=str(release / 'grids' / row['scene_id'] / (row['asset_id'].split(':')[-1] + '.npz')))
        grid = Path(row['collision_grid'])
        grid.parent.mkdir(parents=True, exist_ok=True)
        if not grid.is_file() or grid.stat().st_mtime_ns < Path(info['prepared']).stat().st_mtime_ns:
            pending.append(row)
    context = multiprocessing.get_context('spawn')
    by_id = {row['asset_id']: row for row in catalog['doorways']}
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, mp_context=context) as pool:
        for index, result in enumerate(pool.map(grid_job, pending), 1):
            by_id[result['asset_id']] = result
            print('PREPARED_GRID', len(catalog['doorways']) - len(pending) + index, 1187, flush=True)
    catalog['doorways'] = [by_id[row['asset_id']] for row in catalog['doorways']]
    write_json(release / 'prepared_catalog.json', catalog)
    if digest(catalog_path) != original_hash:
        raise ValueError('Formal catalog changed during preparation')
    write_json(release / 'publication.json', dict(status='prepared', published=False,
        scenes=prepared, original_catalog_sha256=original_hash,
        elapsed_s=time.perf_counter() - started))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bank', required=True, type=Path)
    parser.add_argument('--release', required=True, type=Path)
    parser.add_argument('--asset-root', default=Path('/datasets/vlnverse_scenes'), type=Path)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--publish', action='store_true')
    parser.add_argument('--resume-prepared-scenes', action='store_true')
    args = parser.parse_args()
    from pxr import Sdf, Usd, UsdUtils
    catalog_path = args.asset_root / 'door_assets/runtime_doorways.json'
    release = args.release
    receipt_path = release / 'publication.json'
    if args.resume_prepared_scenes and not receipt_path.exists():
        resume_grids(args, catalog_path)
    if not receipt_path.exists():
        started = time.perf_counter()
        staged = json.loads((args.bank / 'runtime_doorways.json').read_text())
        if not staged.get('diagnostic_only') or staged.get('published') is not False:
            raise ValueError('Expected an unpublished bank')
        if not release.exists():
            shutil.copytree(args.bank, release)
        # USD APIs preserve composition, variants, typed data and relative paths.
        for path in sorted(release.rglob('*')):
            if path.suffix in ('.usda', '.usdc'):
                layer = Sdf.Layer.FindOrOpen(str(path))
                UsdUtils.ModifyAssetPaths(layer, lambda value: relocate(value, str(args.bank), str(release)))
                layer.Save()
            elif path.suffix == '.json':
                write_json(path, relocate(json.loads(path.read_text()), str(args.bank), str(release)))
        catalog = json.loads((release / 'runtime_doorways.json').read_text())
        old_hash = digest(catalog_path)
        scenes = sorted({row['scene_id'] for row in catalog['doorways']})
        if len(scenes) != 260 or len(catalog['doorways']) != 1187:
            raise ValueError('Unexpected publication roster')
        prepared = {}
        for scene in scenes:
            directory = release / scene
            manifest = json.loads((directory / 'definitions.json').read_text())
            for definition in manifest['doors']:
                definition['definition_sha256'] = digest(definition['definition'])
            write_json(directory / 'definitions.json', manifest)
            clearance = json.loads((directory / 'clearance.json').read_text())
            source = Path(clearance['source'])
            if digest(source) != clearance['source_sha256']:
                raise ValueError('Source changed since compilation: ' + str(source))
            target = directory / 'canonical.usdc'
            if target.exists():
                layer = Sdf.Layer.FindOrOpen(str(target))
            else:
                stage = Usd.Stage.Open(str(directory / 'scene.usda'))
                layer = UsdUtils.FlattenLayerStack(stage)
            UsdUtils.ModifyAssetPaths(layer, lambda value: portable_path(value, source))
            if not layer.Export(str(target)):
                raise ValueError('Canonical layer export failed: ' + scene)
            if str(source) in Sdf.Layer.FindOrOpen(str(target)).GetExternalReferences():
                raise ValueError('Canonical layer would reference itself: ' + scene)
            shutil.copy2(source, directory / ('original' + source.suffix))
            prepared[scene] = dict(source=str(source), old_sha256=digest(source),
                prepared=str(target), sha256=digest(target))
        for row in catalog['doorways']:
            scene = prepared[row['scene_id']]
            row.update(source_usd=scene['prepared'], scene_usd_path=scene['prepared'],
                collision_scene_usd=scene['prepared'], source_root_sha256=scene['sha256'],
                collision_grid=str(release / 'grids' / row['scene_id'] / (row['asset_id'].split(':')[-1] + '.npz')))
            Path(row['collision_grid']).parent.mkdir(parents=True, exist_ok=True)
        context = multiprocessing.get_context('spawn')
        completed = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, mp_context=context) as pool:
            jobs = [pool.submit(grid_job, row) for row in catalog['doorways']]
            for job in concurrent.futures.as_completed(jobs):
                completed.append(job.result())
                print('PREPARED_GRID', len(completed), len(jobs), flush=True)
        by_id = {row['asset_id']: row for row in completed}
        catalog['doorways'] = [by_id[row['asset_id']] for row in catalog['doorways']]
        write_json(release / 'prepared_catalog.json', catalog)
        write_json(receipt_path, dict(status='prepared', published=False, scenes=prepared,
            original_catalog_sha256=old_hash, elapsed_s=time.perf_counter() - started))
    if not args.publish:
        return
    receipt = json.loads(receipt_path.read_text())
    if receipt.get('published'):
        raise ValueError('Release already published')
    if digest(catalog_path) != receipt['original_catalog_sha256']:
        raise ValueError('Formal catalog changed during preparation')
    catalog = json.loads((release / 'prepared_catalog.json').read_text())
    from gr00t.rl.vlnverse_doors.revision_publication import require_revision_preserved
    require_revision_preserved(json.loads(catalog_path.read_text()), catalog)
    for info in receipt['scenes'].values():
        if digest(info['source']) != info['old_sha256'] or digest(info['prepared']) != info['sha256']:
            raise ValueError('Scene changed during preparation')
    for scene in receipt['scenes']:
        path = release / scene / 'definitions.json'
        manifest = json.loads(path.read_text())
        for definition in manifest['doors']:
            definition['definition_sha256'] = digest(definition['definition'])
        write_json(path, manifest)
    shutil.copy2(catalog_path, release / 'original_catalog.json')
    replaced = []
    try:
        for scene, info in receipt['scenes'].items():
            source = Path(info['source'])
            temporary = source.with_name(source.name + '.publishing')
            shutil.copy2(info['prepared'], temporary)
            previous = source.stat()
            os.chown(temporary, previous.st_uid, previous.st_gid)
            temporary.chmod(previous.st_mode & 0o777)
            temporary.replace(source)
            replaced.append((scene, info))
        for row in catalog['doorways']:
            info = receipt['scenes'][row['scene_id']]
            row.update(source_usd=info['source'], scene_usd_path=info['source'],
                       collision_scene_usd=info['source'])
        catalog.update(published=True, diagnostic_only=False, compiled_scene_release=str(release))
        write_json(catalog_path, catalog)
        from gr00t.rl.vlnverse_doors.runtime import resolve_records
        from gr00t.rl.simulator.isaacsim.vlnverse_scene import discover_vlnverse_scenes
        from gr00t.rl.vlnverse_doors.exclusions import exclusion_for
        resolve_records([dict(row) for row in catalog['doorways'] if not exclusion_for(row)])
        shared = [scene for scene in discover_vlnverse_scenes(args.asset_root)
                  if scene.scene_id in receipt['scenes']]
        for scene in shared:
            if scene.usd_path.resolve() != Path(receipt['scenes'][scene.scene_id]['source']).resolve():
                raise ValueError('Pick and door tasks resolved different source scenes')
        receipt['shared_pick_scenes'] = len(shared)
    except BaseException:
        for scene, info in reversed(replaced):
            shutil.copy2(release / scene / ('original' + Path(info['source']).suffix), info['source'])
        shutil.copy2(release / 'original_catalog.json', catalog_path)
        raise
    receipt.update(status='published', published=True, catalog_sha256=digest(catalog_path))
    write_json(receipt_path, receipt)
    write_json(release / 'runtime_doorways.json', catalog)
    progress = json.loads((release / 'progress.json').read_text())
    progress.update(status='published', published=True)
    write_json(release / 'progress.json', progress)
    for temporary in (release / 'grids').rglob('tmp*.npz'):
        temporary.unlink()
    owner = args.asset_root.stat()
    for path in [release, *release.rglob('*')]:
        os.chown(path, owner.st_uid, owner.st_gid)
    print('PUBLISHED_SCENES', len(receipt['scenes']), 'DOORS', len(catalog['doorways']), flush=True)


if __name__ == '__main__':
    main()
