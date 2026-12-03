"""Robot collision samples and quaternion geometry, independent of task."""
import math
import numpy as np

# Task-local gripper geometry: authored jaw hulls and TCP only.
# Sharing link06 with the arm does not make every link06 collider a jaw.
ROBOT_COLLIDER_SPECS = (
    ("link06", "fixed_finger", ("fixed_convex_023", "fixed_convex_024")),
    ("gripperMover", "moving_finger", ("moving_convex_000",)),
    ("link06", "fixed_contact_surfaces", ("link06/collisions/fixed_convex_",)),
    ("gripperMover", "moving_contact_surfaces", ("grippermover/collisions/moving_convex_",)),
    ("gripper_link", "tcp", ("gripper_link/collisions",)),
    ("link06", "fixed_palm", ("fixed_convex_000", "fixed_convex_001", "fixed_convex_017")),
)


def is_gripper_collider(path):
    """Identify authored jaw/TCP colliders, independent of their rigid body."""
    path = str(path).lower()
    return any(token.lower() in path for _, label, tokens in ROBOT_COLLIDER_SPECS
               if label in ('fixed_contact_surfaces', 'moving_contact_surfaces', 'tcp')
               for token in tokens)


def _quat_rotate_np(quat, vector):
    """Rotate a 3-D vector by a wxyz quaternion."""
    quat = np.asarray(quat, dtype=np.float32)
    vector = np.asarray(vector, dtype=np.float32)
    w, x, y, z = quat
    vx, vy, vz = vector
    cross_x = y * vz - z * vy
    cross_y = z * vx - x * vz
    cross_z = x * vy - y * vx
    nested_x = y * cross_z - z * cross_y
    nested_y = z * cross_x - x * cross_z
    nested_z = x * cross_y - y * cross_x
    return np.array(
        (
            vx + 2.0 * (w * cross_x + nested_x),
            vy + 2.0 * (w * cross_y + nested_y),
            vz + 2.0 * (w * cross_z + nested_z),
        ),
        dtype=np.float32,
    )


def _quat_rotate_inverse_np(quat, vector):
    conjugate = np.asarray(quat, dtype=np.float32).copy()
    conjugate[1:] *= -1.0
    return _quat_rotate_np(conjugate, vector)


def _quat_rotate_points_np(quat, points):
    quat = np.asarray(quat, dtype=np.float32)
    points = np.asarray(points, dtype=np.float32)
    q_vec = quat[1:]
    q = np.broadcast_to(q_vec, points.shape)
    return points + 2.0 * (quat[0] * np.cross(q, points) + np.cross(q, np.cross(q, points)))


def _quat_mul_np(left, right):
    lw, lx, ly, lz = np.asarray(left, dtype=np.float32)
    rw, rx, ry, rz = np.asarray(right, dtype=np.float32)
    return np.array(
        [
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ],
        dtype=np.float32,
    )


def _quat_conjugate_np(quat):
    output = np.asarray(quat, dtype=np.float32).copy()
    output[1:] *= -1.0
    return output


def _quat_axis_angle_np(axis, angle):
    """Return a wxyz quaternion rotating by ``angle`` about ``axis``."""
    axis = np.asarray(axis, dtype=np.float32)
    axis = axis / max(float(np.linalg.norm(axis)), 1.0e-8)
    half = 0.5 * float(angle)
    return np.array(
        [
            math.cos(half),
            axis[0] * math.sin(half),
            axis[1] * math.sin(half),
            axis[2] * math.sin(half),
        ],
        dtype=np.float32,
    )


class ColliderGeometry:
    """Small point-cloud representation of the loaded USD collision geometry.

    The point cloud is deliberately sampled from the collision prims, not from
    visual meshes or rigid-body origins.  It is used for deterministic target
    placement and conservative clearance checks; PhysX remains responsible for
    the final contact response.
    """

    def __init__(
        self,
        name,
        body_name,
        points_body,
        source_paths,
        triangles_body=None,
        convex_parts_body=None,
    ):
        self.name = name
        self.body_name = body_name
        self.points_body = np.asarray(points_body, dtype=np.float32)
        self.source_paths = list(source_paths)
        self.convex_parts_body = (
            [self.points_body]
            if convex_parts_body is None
            else [np.asarray(part, dtype=np.float32) for part in convex_parts_body]
        )
        self.triangles_body = (
            np.empty((0, 3, 3), dtype=np.float32)
            if triangles_body is None
            else np.asarray(triangles_body, dtype=np.float32)
        )
        if (
            self.points_body.ndim != 2
            or self.points_body.shape[1] != 3
            or not len(self.points_body)
        ):
            raise RuntimeError(f"empty collision geometry for {name}: {source_paths}")

    def world_points(self, body_pose):
        pos = np.asarray(body_pose[:3], dtype=np.float32)
        quat = np.asarray(body_pose[3:7], dtype=np.float32)
        return _quat_rotate_points_np(quat, self.points_body) + pos

    def bounds(self):
        return self.points_body.min(axis=0), self.points_body.max(axis=0)


def _read_collider_points(stage, body_prim, tokens):
    """Read sampled points from all collision descendants matching tokens."""
    from pxr import Gf, Usd, UsdGeom

    body_xf = UsdGeom.Xformable(body_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    inv_body_xf = body_xf.GetInverse()
    points = []
    paths = []
    triangles = []
    parts = []
    for prim in Usd.PrimRange(body_prim, Usd.TraverseInstanceProxies()):
        path_text = str(prim.GetPath())
        low = path_text.lower()
        if "/collisions/" not in low:
            continue
        if not any(token in low for token in tokens):
            continue
        local_points = None
        if prim.IsA(UsdGeom.Mesh):
            raw = UsdGeom.Mesh(prim).GetPointsAttr().Get() or []
            if raw:
                local_points = [Gf.Vec3d(p) for p in raw]
        elif prim.IsA(UsdGeom.Cube):
            size = float(UsdGeom.Cube(prim).GetSizeAttr().Get() or 1.0) * 0.5
            local_points = [
                Gf.Vec3d(x, y, z)
                for x in (-size, size)
                for y in (-size, size)
                for z in (-size, size)
            ]
        elif prim.IsA(UsdGeom.Cylinder):
            cylinder = UsdGeom.Cylinder(prim)
            radius = float(cylinder.GetRadiusAttr().Get())
            half = float(cylinder.GetHeightAttr().Get()) / 2
            axis = "XYZ".index(str(cylinder.GetAxisAttr().Get()))
            radial_axes = [i for i in range(3) if i != axis]
            ring = np.zeros((2, 64, 3))
            angles = np.arange(64) * (2 * np.pi / 64)
            ring[:, :, radial_axes[0]] = radius * np.cos(angles)
            ring[:, :, radial_axes[1]] = radius * np.sin(angles)
            ring[0, :, axis], ring[1, :, axis] = -half, half
            local_points = [Gf.Vec3d(*p) for p in ring.reshape(-1, 3)]
        elif prim.IsA(UsdGeom.Capsule):
            capsule = UsdGeom.Capsule(prim)
            radius = float(capsule.GetRadiusAttr().Get() or 0.0)
            height = float(capsule.GetHeightAttr().Get() or 0.0) * 0.5
            # Conservative extrema for a Z-axis capsule.  The generated
            # robot asset uses capsules only as small wrist colliders.
            local_points = [
                Gf.Vec3d(x, y, z)
                for x in (-radius, radius)
                for y in (-radius, radius)
                for z in (-height, height)
            ]
        if local_points:
            xf = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            transformed = [inv_body_xf.Transform(xf.Transform(p)) for p in local_points]
            if prim.IsA(UsdGeom.Mesh):
                mesh = UsdGeom.Mesh(prim)
                indices = list(mesh.GetFaceVertexIndicesAttr().Get() or [])
                counts = list(mesh.GetFaceVertexCountsAttr().Get() or [])
                vertices = np.asarray(transformed, dtype=np.float32)
                center = vertices.mean(axis=0)
                offset = 0
                for count in counts:
                    face = indices[offset : offset + count]
                    for index in range(1, count - 1):
                        triangle = vertices[[face[0], face[index], face[index + 1]]].copy()
                        normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
                        if np.dot(normal, triangle.mean(axis=0) - center) < 0:
                            triangle = triangle[[0, 2, 1]]
                        if np.dot(normal, normal) > 1e-16:
                            triangles.append(triangle)
                    offset += count
            # Large jaw meshes are reduced to a deterministic hull sample.
            stride = max(1, len(transformed) // 1024)
            part = np.asarray(transformed[::stride], dtype=np.float32)
            points.extend(part)
            # Preserve every authored collision vertex for exact hand queries.
            parts.append(np.asarray(transformed, dtype=np.float32))
            paths.append(path_text)
    if not points:
        return None
    return ColliderGeometry("", body_prim.GetName(), np.asarray(points), paths, triangles, parts)


def read_gripper_colliders(stage=None, root=None, *, scopes=None):
    """Read authored jaw/TCP geometry through the shared source definition.

    Points, triangles and convex parts remain in each owning body's frame.
    ``fixed_finger``/``moving_finger`` are distal contact pads; contact-surface
    scopes contain the complete jaws. No arm collider belongs to these scopes.
    With no stage, read the deployed asset; otherwise use the supplied robot
    root (or the stage default prim). ``scopes`` selects semantic names only.
    """
    from pxr import Usd
    if stage is None:
        from gr00t.rl.utils.b2z1_asset import ROBOT_USD
        stage = Usd.Stage.Open(str(ROBOT_USD))
    if stage is None:
        raise RuntimeError('Unable to open robot collision asset')
    root = stage.GetDefaultPrim() if root is None else root
    if not root or not root.IsValid():
        raise ValueError('Gripper geometry requires a valid robot root')
    requested = {label for _, label, _ in ROBOT_COLLIDER_SPECS} if scopes is None else set(scopes)
    unknown = requested - {label for _, label, _ in ROBOT_COLLIDER_SPECS}
    if unknown:
        raise ValueError(f'Unknown gripper geometry scopes: {sorted(unknown)}')
    bodies = {p.GetName().lower(): p for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies())}
    result = {}
    for body_name, label, tokens in ROBOT_COLLIDER_SPECS:
        if label not in requested:
            continue
        body = bodies.get(body_name.lower())
        if body is None:
            raise ValueError(f'Missing gripper body {body_name} below {root.GetPath()}')
        geometry = _read_collider_points(stage, body, tokens)
        if geometry is None:
            raise ValueError(f'Missing gripper collision geometry {label} below {body.GetPath()}')
        geometry.name = label
        result[label] = geometry
    return result
