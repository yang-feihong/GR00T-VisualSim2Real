"""Install authored rigid objects without replacing their compound collision geometry.

The planning cache is the boolean union boundary of the deployed convex parts.
An invisible Scan provides the legacy visual-bounds interface for multi-material
objects; rendering continues to use their original, separately bound meshes.
"""
from pathlib import Path
import hashlib
import json
import shutil

import numpy as np
from scipy.spatial import ConvexHull

SCHEMA = 'authored_compound_asset_v1'


def visual_meshes(asset):
    """Read authored per-part materials for the existing catalog renderer."""
    import trimesh
    from PIL import Image
    from pxr import Usd, UsdGeom, UsdShade
    stage = Usd.Stage.Open(asset['usd_path'])
    meshes = []
    for path in asset['visual_mesh_paths']:
        prim = stage.GetPrimAtPath(path)
        surface = UsdGeom.Mesh(prim)
        vertices = np.array(surface.GetPointsAttr().Get())
        faces = np.array(surface.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        shader = material.ComputeSurfaceSource()[0]
        color = shader.GetInput('diffuseColor')
        connected = color.GetConnectedSource()
        image = None
        if connected:
            file = UsdShade.Shader(connected[0].GetPrim()).GetInput('file').Get()
            image = Image.open(file.resolvedPath or str(Path(asset['usd_path']).parent / file.path)).convert('RGBA')
        rgb = [1, 1, 1] if connected else list(color.Get() or (.8, .8, .8))
        opacity = shader.GetInput('opacity').Get()
        opacity = float(opacity if opacity is not None else 1.)
        uv_attr = UsdGeom.PrimvarsAPI(surface).GetPrimvar('st')
        uv = np.asarray(uv_attr.ComputeFlattened()) if uv_attr and uv_attr.HasValue() else None
        if uv is not None and uv_attr.GetInterpolation() == 'faceVarying':
            vertices = vertices[faces].reshape(-1, 3)
            faces = np.arange(len(vertices)).reshape(-1, 3)
        pbr = trimesh.visual.material.PBRMaterial(
            baseColorTexture=image, baseColorFactor=np.array([*rgb, opacity]),
            metallicFactor=float(shader.GetInput('metallic').Get() or 0.),
            roughnessFactor=float(shader.GetInput('roughness').Get() or .5),
            alphaMode='BLEND' if opacity < .99 else 'OPAQUE', doubleSided=True)
        visual = trimesh.visual.texture.TextureVisuals(uv=uv, material=pbr)
        mesh = trimesh.Trimesh(vertices, faces, visual=visual, process=False)
        normals = surface.GetNormalsAttr().Get()
        if normals is not None and len(normals) == len(vertices):
            mesh.vertex_normals = np.asarray(normals)
        meshes.append(mesh)
    return meshes


def transform_geometry(stage, scale, rotation, center):
    """Bake one transform into every visual and physical mesh, including normals."""
    from pxr import Gf, UsdGeom, UsdPhysics
    vertices = None
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        points = (np.asarray(mesh.GetPointsAttr().Get()) * scale) @ rotation.T - center
        mesh.GetPointsAttr().Set(points.astype(np.float32).tolist())
        mesh.CreateExtentAttr().Set([Gf.Vec3f(*points.min(0)), Gf.Vec3f(*points.max(0))])
        normals = mesh.GetNormalsAttr().Get()
        if normals:
            normals = (np.asarray(normals) / scale) @ rotation.T
            normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-15)
            mesh.GetNormalsAttr().Set(normals.astype(np.float32).tolist())
        if str(prim.GetPath()) == '/Object/Scan':
            vertices = points
    # Preserve the native mass distribution used by the resting-pose review.
    # Recomputing from convex proxies would move fruit COM toward their stalks.
    mass = UsdPhysics.MassAPI(stage.GetDefaultPrim())
    diagonal = np.asarray(mass.GetDiagonalInertiaAttr().Get(), dtype=float)
    com = np.asarray(mass.GetCenterOfMassAttr().Get(), dtype=float)
    if diagonal.shape == (3,) and (diagonal > 0).all() and np.isfinite(com).all():
        from scipy.spatial.transform import Rotation
        axes = mass.GetPrincipalAxesAttr().Get()
        quaternion = np.array([*axes.GetImaginary(), axes.GetReal()])
        basis = (Rotation.from_quat(quaternion).as_matrix()
                 if np.linalg.norm(quaternion) > 1e-12 else np.eye(3))
        inertia = (basis * diagonal) @ basis.T
        moment = np.eye(3) * (np.trace(inertia) / 2) - inertia
        moment = rotation @ (moment * scale[:, None] * scale[None, :]) @ rotation.T * np.prod(scale)
        inertia = np.eye(3) * np.trace(moment) - moment
        values, basis = np.linalg.eigh(inertia)
        if np.linalg.det(basis) < 0:
            basis[:, 0] *= -1
        q = Rotation.from_matrix(basis).as_quat()
        mass.CreateCenterOfMassAttr().Set(Gf.Vec3f(*((com * scale) @ rotation.T - center)))
        mass.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(*values))
        mass.CreatePrincipalAxesAttr().Set(Gf.Quatf(float(q[3]), Gf.Vec3f(*q[:3])))
    else:
        for attr in [mass.GetCenterOfMassAttr(), mass.GetDiagonalInertiaAttr(), mass.GetPrincipalAxesAttr()]:
            if attr:
                attr.Block()
    if vertices is None:
        raise ValueError('Authored object is missing its Scan bounds mesh')
    return vertices


def install(name, source_directory, destination_root, record, *, category, family,
            object_zh, source_group, appearance):
    """Create a self-contained native library entry; publish only when complete."""
    import trimesh
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
    source_directory, destination_root = Path(source_directory), Path(destination_root)
    target = destination_root / name
    source_path = source_directory / 'object.usda'
    signature = hashlib.sha256(source_path.read_bytes()).hexdigest()
    if target.exists():
        meta = json.loads((target / 'asset.json').read_text())
        if meta.get('authored_source_sha256') != signature:
            raise ValueError(f'{name}: installed source differs; preserve the existing review')
        annotations = dict(category=category, geometry_family=record.get('family'))
        if any(meta.get(k) != v for k, v in annotations.items()):
            meta.update(annotations)
            temp = target / 'asset.json.tmp'
            temp.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + '\n')
            temp.replace(target / 'asset.json')
        return meta
    temporary = destination_root / ('.install_' + name)
    if temporary.exists():
        shutil.rmtree(temporary)  # Unpublished staging only; installed assets are immutable.
    temporary.mkdir(parents=True, exist_ok=False)
    shutil.copy2(source_path, temporary / 'object.usda')
    for image in source_directory.rglob('*'):
        if image.is_file() and image.suffix.lower() in {'.png', '.jpg', '.jpeg'} and '_pbr_render_meshes' not in image.parts:
            dest = temporary / image.relative_to(source_directory)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(image, dest)
    stage = Usd.Stage.Open(str(temporary / 'object.usda'))
    if stage.GetDefaultPrim().GetPath() != Sdf.Path('/Object'):
        raise ValueError('Authored rigid bodies must use /Object')
    cache = UsdGeom.XformCache()
    visual_paths, colliders = [], []
    for prim in list(stage.Traverse()):
        if not prim.IsA(UsdGeom.Gprim):
            continue
        prim_path = str(prim.GetPath())
        transform = np.array(cache.GetLocalToWorldTransform(prim)).T
        collision = prim.HasAPI(UsdPhysics.CollisionAPI)
        if prim.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim)
            counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
            if not np.all(counts == 3):
                raise ValueError('Authored meshes must already be triangulated')
            part = trimesh.Trimesh(np.array(mesh.GetPointsAttr().Get()),
                                   np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3),
                                   process=True)
            if not np.allclose(transform, np.eye(4), atol=1e-12):
                part.apply_transform(transform)
                points = trimesh.transform_points(np.array(mesh.GetPointsAttr().Get()), transform)
                mesh.GetPointsAttr().Set(points.astype(np.float32).tolist())
                normals = mesh.GetNormalsAttr().Get()
                if normals:
                    normals = np.asarray(normals) @ np.linalg.inv(transform[:3, :3])
                    normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-15)
                    mesh.GetNormalsAttr().Set(normals.astype(np.float32).tolist())
                mesh.ClearXformOpOrder()
        elif collision and (prim.IsA(UsdGeom.Cylinder) or prim.IsA(UsdGeom.Cube)):
            if prim.IsA(UsdGeom.Cylinder):
                cylinder = UsdGeom.Cylinder(prim)
                if cylinder.GetAxisAttr().Get() != 'Z':
                    raise ValueError('Expected an authored Z-axis cylinder')
                # 64 sides: <0.03 mm deviation for source radii; <=128 vertices.
                part = trimesh.creation.cylinder(radius=float(cylinder.GetRadiusAttr().Get()),
                                                 height=float(cylinder.GetHeightAttr().Get()), sections=64)
            else:
                part = trimesh.creation.box(extents=[float(UsdGeom.Cube(prim).GetSizeAttr().Get())] * 3)
            part.apply_transform(transform)
            path = str(prim.GetPath())
            stage.RemovePrim(path)
            mesh = UsdGeom.Mesh.Define(stage, path)
            mesh.CreatePointsAttr(part.vertices.astype(np.float32).tolist())
            mesh.CreateFaceVertexCountsAttr([3] * len(part.faces))
            mesh.CreateFaceVertexIndicesAttr(part.faces.reshape(-1).tolist())
            mesh.CreateSubdivisionSchemeAttr('none')
            mesh.CreatePurposeAttr('guide')
            UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr('convexHull')
        else:
            raise ValueError(f'Unsupported authored primitive: {prim.GetPath()}')
        if collision:
            # USD float32 serialization can make coplanar source triangles appear
            # microscopically nonconvex. Match PhysX's authored convexHull rule.
            origin = part.vertices.mean(0)
            span = float(np.ptp(part.vertices, axis=0).max())
            # Hull construction at unit scale avoids deleting small calyx triangles
            # with trimesh's absolute face-area tolerance in metre coordinates.
            points = np.unique(np.round((part.vertices - origin) / span, 6), axis=0)
            hull = ConvexHull(points)
            faces = hull.simplices.copy()
            normals = np.cross(points[faces[:, 1]] - points[faces[:, 0]],
                               points[faces[:, 2]] - points[faces[:, 0]])
            flip = np.einsum('ij,ij->i', normals, hull.equations[:, :3]) < 0
            faces[flip] = faces[flip, ::-1]
            part = trimesh.Trimesh(points, faces, process=False)
            part.remove_unreferenced_vertices()
            if not part.is_volume or len(part.vertices) > 255:
                raise ValueError(f'Invalid convex collision part: {prim.GetPath()}')
            part.vertices = part.vertices * span + origin
            mesh = UsdGeom.Mesh(stage.GetPrimAtPath(prim_path))
            mesh.GetPointsAttr().Set(part.vertices.astype(np.float32).tolist())
            mesh.GetFaceVertexCountsAttr().Set([3] * len(part.faces))
            mesh.GetFaceVertexIndicesAttr().Set(part.faces.reshape(-1).tolist())
            mesh.GetNormalsAttr().Clear()
            colliders.append(part)
        else:
            visual_paths.append(str(prim.GetPath()))
    if not colliders or not visual_paths:
        raise ValueError('Both visible geometry and deployed collision parts are required')
    if '/Object/Scan' not in visual_paths:
        points, faces, offset = [], [], 0
        for path in visual_paths:
            mesh = UsdGeom.Mesh(stage.GetPrimAtPath(path))
            v = np.asarray(mesh.GetPointsAttr().Get())
            points.extend(v.tolist())
            faces.extend((np.asarray(mesh.GetFaceVertexIndicesAttr().Get()) + offset).tolist())
            offset += len(v)
        aggregate = UsdGeom.Mesh.Define(stage, '/Object/Scan')
        aggregate.CreatePointsAttr(points)
        aggregate.CreateFaceVertexCountsAttr([3] * (len(faces) // 3))
        aggregate.CreateFaceVertexIndicesAttr(faces)
        aggregate.CreateVisibilityAttr('invisible')
        aggregate.CreateSubdivisionSchemeAttr('none')
    # Exact CSG boundary removes interior faces and retains arch/tube/bend cavities.
    bounds = np.vstack([p.bounds for p in colliders])
    origin = (bounds.min(0) + bounds.max(0)) / 2
    span = float(np.ptp(bounds, axis=0).max())
    normalized = []
    for part in colliders:
        copy = part.copy()
        copy.vertices = (copy.vertices - origin) / span
        normalized.append(copy)
    if len(normalized) == 1:
        union = normalized[0]
    else:
        from manifold3d import Manifold, Mesh64
        solids = [Manifold(Mesh64(np.asarray(p.vertices, dtype=np.float64),
                                  np.asarray(p.faces, dtype=np.uint64))) for p in normalized]
        while len(solids) > 1:
            solids = [solids[i] + solids[i + 1] if i + 1 < len(solids) else solids[i]
                      for i in range(0, len(solids), 2)]
        boundary = solids[0].to_mesh64()
        # Do not run trimesh's default near-vertex merge over the CSG result:
        # it can open holes at submicrometre edges around tiny calyx parts.
        union = trimesh.Trimesh(boundary.vert_properties[:, :3], boundary.tri_verts, process=False)
    if not union.is_volume:
        raise ValueError(f'{name}: collision union is not a closed positive volume')
    union.vertices = union.vertices * span + origin
    np.save(temporary / 'collision_support.npy', np.asarray(union.vertices, dtype=np.float32))
    np.save(temporary / 'collision_faces.npy', np.asarray(union.faces, dtype=np.int32))
    np.savez(temporary / 'collision_parts.npz',
             **{f'part_{i:02d}_vertices': np.asarray(p.vertices) for i, p in enumerate(colliders)},
             **{f'part_{i:02d}_faces': np.asarray(p.faces) for i, p in enumerate(colliders)})
    stage.GetRootLayer().Save()
    visual = np.asarray(UsdGeom.Mesh(stage.GetPrimAtPath('/Object/Scan')).GetPointsAttr().Get())
    metadata = dict(name=name, instance_id=name, category=category, family=family,
                    object_zh=object_zh, source='authored_photo_models',
                    asset_schema=SCHEMA, collision='authored_compound_hulls',
                    collision_part_count=len(colliders), planning_collision='boolean_union_of_deployed_parts',
                    visual_mesh_paths=visual_paths, preserve_authored_materials=True,
                    size_m=np.ptp(visual, axis=0).tolist(), mass_kg=float(record['mass_kg']),
                    mass_status='placeholder_not_measured', scale=1.,
                    usd_path=str(target / 'object.usda'),
                    collision_support_path=str(target / 'collision_support.npy'),
                    collision_faces_path=str(target / 'collision_faces.npy'),
                    collision_support_vertices=len(union.vertices), source_group=source_group,
                    appearance=appearance, authored_source_id=record['source_id'],
                    geometry_family=record.get('family'),
                    authored_source_directory=str(source_directory), authored_source_sha256=signature,
                    source_photos=record.get('source_photos', []),
                    source_page='user supplied reference photos; authored reconstruction',
                    usage_scope='local_research', batch='photo_objects_20261204')
    (temporary / 'asset.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + '\n')
    (temporary / 'source_record.json').write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n')
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary.rename(target)
    print('INSTALLED', name, 'colliders', len(colliders), 'planning_faces', len(union.faces), flush=True)
    return metadata
