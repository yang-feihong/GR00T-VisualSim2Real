"""Read-only composed-USD mesh counts; run in an environment providing pxr."""
import argparse
import concurrent.futures
import json
import multiprocessing
from pathlib import Path
import time


def count_scene(path_string):
    import numpy as np
    from pxr import Usd, UsdGeom, UsdPhysics

    path = Path(path_string)
    started = time.monotonic()
    result = dict(scene=path.parent.name, source=str(path),
                  meshes=0, vertices=0, triangles=0, collision_meshes=0,
                  collision_vertices=0, collision_triangles=0,
                  enabled_collision_prims=0, inherited_collision_meshes=0)
    try:
        stage = Usd.Stage.Open(str(path))
        if stage is None:
            raise ValueError('USD stage could not be opened')
        for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not False:
                    result['enabled_collision_prims'] += 1
            if not prim.IsA(UsdGeom.Mesh):
                continue
            mesh = UsdGeom.Mesh(prim)
            counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
            triangles = int(np.maximum(counts - 2, 0).sum())
            points = mesh.GetPointsAttr().Get()
            vertices = len(points) if points is not None else 0
            result['meshes'] += 1
            result['vertices'] += vertices
            result['triangles'] += triangles
            collider = prim
            while collider and not collider.HasAPI(UsdPhysics.CollisionAPI):
                collider = collider.GetParent()
            if collider and UsdPhysics.CollisionAPI(collider).GetCollisionEnabledAttr().Get() is not False:
                result['collision_meshes'] += 1
                result['collision_vertices'] += vertices
                result['collision_triangles'] += triangles
                result['inherited_collision_meshes'] += int(collider != prim)
        result['status'] = 'ok'
    except Exception as exc:
        result.update(status='error', error=repr(exc))
    result['seconds'] = round(time.monotonic() - started, 3)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    paths = sorted(Path(args.root).glob('kujiale_*/start_result_navigation.usd'))
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    # Processes isolate USD stages and avoid schema-registry thread contention.
    started = time.monotonic()
    with concurrent.futures.ProcessPoolExecutor(
            max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = {pool.submit(count_scene, str(path)): path for path in paths}
        with (output / 'progress.jsonl').open('w') as stream:
            rows = []
            for future in concurrent.futures.as_completed(futures):
                row = future.result()
                rows.append(row)
                stream.write(json.dumps(row) + '\n')
                stream.flush()
                print(f"{len(rows)}/{len(paths)} {row['scene']} {row['status']} "
                      f"collision_triangles={row['collision_triangles']}", flush=True)
    payload = dict(root=args.root, scenes=len(paths), workers=args.workers,
                   elapsed_s=time.monotonic()-started,
                   rows=sorted(rows, key=lambda row: row['scene']))
    (output / 'scene_triangle_counts.json').write_text(json.dumps(payload, indent=2))


if __name__ == '__main__':
    main()
