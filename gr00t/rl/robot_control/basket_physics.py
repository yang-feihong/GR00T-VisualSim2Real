"""An external fixed basket body, independent of articulation self filtering.

Visuals and the source USD stay unchanged. Partition the existing base mass
properties so the welded assembly retains exactly its original mass and inertia.
"""
import numpy as np


def _parallel_axis(offset):
    return np.dot(offset, offset) * np.eye(3) - np.outer(offset, offset)


def partition_mass(mass, center, inertia, boxes):
    """Assign 1 kg of the existing assembly to its basket shell, preserving totals."""
    volumes = np.array([8 * np.prod(half) for _, _, half in boxes])
    weights = volumes / volumes.sum()
    basket_mass = min(1.0, mass * 0.1)
    basket_center = sum(w * c for w, (c, _, _) in zip(weights, boxes))
    basket_inertia = sum(
        basket_mass * w * (axes @ np.diag((np.sum(half**2) - half**2) / 3) @ axes.T
                           + _parallel_axis(c - basket_center))
        for w, (c, axes, half) in zip(weights, boxes)
    )
    base_mass = mass - basket_mass
    base_center = (mass * center - basket_mass * basket_center) / base_mass
    base_inertia = (inertia - basket_inertia
                    - basket_mass * _parallel_axis(basket_center - center)
                    - base_mass * _parallel_axis(base_center - center))
    if np.linalg.eigvalsh(base_inertia).min() <= 0:
        raise ValueError('Basket mass partition would make base inertia nonphysical')
    return (base_mass, base_center, base_inertia), (basket_mass, basket_center, basket_inertia)


def install_basket_body(stage, robot_path):
    """Run after robot spawning, before PhysX initialization. No simulator steps."""
    from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdShade

    base = stage.GetPrimAtPath(robot_path + '/base_link')
    source = stage.GetPrimAtPath(robot_path + '/base_link/back_box_collisions')
    if not source:
        return False
    basket_path = robot_path.rsplit('/', 1)[0] + '/RobotBasket'
    existing = stage.GetPrimAtPath(basket_path)
    if existing:
        # Whole-environment clones inherit env_0's newly installed basket.
        # Reuse it only when USD remapped the mount to this robot correctly.
        mount = UsdPhysics.FixedJoint(stage.GetPrimAtPath(basket_path + '/Mount'))
        if (stage.GetRootLayer().GetPrimAtPath(basket_path) is None
                and existing.HasAPI(UsdPhysics.RigidBodyAPI) and mount
                and mount.GetBody0Rel().GetTargets() == [base.GetPath()]
                and mount.GetBody1Rel().GetTargets() == [existing.GetPath()]
                and base.GetCustomDataByKey('gr00tBasketOriginal') is not None):
            return True
        raise ValueError('Basket body already installed: ' + basket_path)
    colliders = [p for p in Usd.PrimRange(source) if p.HasAPI(UsdPhysics.CollisionAPI)]
    if not colliders or any(not p.IsA(UsdGeom.Cube) for p in colliders):
        raise ValueError('Expected deployed basket cube colliders')
    cache = UsdGeom.XformCache()
    base_world = cache.GetLocalToWorldTransform(base)
    inverse = base_world.GetInverse()
    boxes, transforms = [], []
    for prim in colliders:
        transform = cache.GetLocalToWorldTransform(prim) * inverse
        matrix = np.asarray(transform).T
        scale = np.linalg.norm(matrix[:3, :3], axis=0)
        axes = matrix[:3, :3] / scale
        half = scale * float(UsdGeom.Cube(prim).GetSizeAttr().Get()) / 2
        boxes.append((matrix[:3, 3], axes, half))
        transforms.append(transform)
    old_mass = UsdPhysics.MassAPI(base)
    mass = old_mass.GetMassAttr().Get()
    center = np.array(old_mass.GetCenterOfMassAttr().Get(), dtype=float)
    axes = np.asarray(Gf.Matrix3d(Gf.Quatd(old_mass.GetPrincipalAxesAttr().Get()))).T
    inertia = axes @ np.diag(old_mass.GetDiagonalInertiaAttr().Get()) @ axes.T
    # Spawned environments may inherit env_0 opinions. Always partition the
    # unsplit assembly, even when a source environment was already processed.
    original = base.GetCustomDataByKey('gr00tBasketOriginal')
    if original is None:
        base.SetCustomDataByKey('gr00tBasketOriginal', {
            'mass': float(mass), 'center': Gf.Vec3d(*center),
            'inertia': Gf.Matrix3d(inertia)})
    else:
        mass, center, inertia = (float(original['mass']),
                                np.array(original['center']), np.array(original['inertia']))
    base_props, basket_props = partition_mass(mass, center, inertia, boxes)
    basket = UsdGeom.Xform.Define(stage, basket_path)
    parent_world = cache.GetLocalToWorldTransform(basket.GetPrim().GetParent())
    basket.AddTransformOp().Set(base_world * parent_world.GetInverse())
    body = basket.GetPrim()
    UsdGeom.Imageable(body).MakeInvisible()  # Original basket mesh remains on the welded base.
    UsdPhysics.RigidBodyAPI.Apply(body)
    PhysxSchema.PhysxContactReportAPI.Apply(body).CreateThresholdAttr(0.0)
    props = PhysxSchema.PhysxRigidBodyAPI.Apply(body)
    props.CreateSolverPositionIterationCountAttr(64)
    props.CreateSolverVelocityIterationCountAttr(8)
    for prim, transform in zip(colliders, transforms):
        cube = UsdGeom.Cube.Define(stage, basket_path + '/' + prim.GetName())
        cube.CreateSizeAttr(UsdGeom.Cube(prim).GetSizeAttr().Get())
        cube.AddTransformOp().Set(transform)
        dest = cube.GetPrim()
        UsdPhysics.CollisionAPI.Apply(dest).CreateCollisionEnabledAttr(True)
        PhysxSchema.PhysxCollisionAPI.Apply(dest)
        for attr in prim.GetAttributes():
            if attr.GetName().startswith('physxCollision:') and attr.HasAuthoredValueOpinion():
                dest.CreateAttribute(attr.GetName(), attr.GetTypeName()).Set(attr.Get())
        material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial('physics')
        if material:
            UsdShade.MaterialBindingAPI.Apply(dest).Bind(material, UsdShade.Tokens.strongerThanDescendants, 'physics')
        # Keep source geometry available to passive planning readers; only its
        # physical shape is replaced. Never leave duplicate active colliders.
        UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
    for prim, (m, c, tensor) in ((base, base_props), (body, basket_props)):
        values, vectors = np.linalg.eigh(tensor)
        if np.linalg.det(vectors) < 0:
            vectors[:, 0] *= -1
        api = UsdPhysics.MassAPI.Apply(prim)
        api.CreateMassAttr(float(m))
        api.CreateCenterOfMassAttr(Gf.Vec3f(*c))
        api.CreateDiagonalInertiaAttr(Gf.Vec3f(*values))
        api.CreatePrincipalAxesAttr(Gf.Quatf(Gf.Matrix3d(vectors.T).ExtractRotation().GetQuat()))
    joint = UsdPhysics.FixedJoint.Define(stage, basket_path + '/Mount')
    joint.CreateBody0Rel().SetTargets([base.GetPath()])
    joint.CreateBody1Rel().SetTargets([body.GetPath()])
    joint.CreateLocalPos0Attr(Gf.Vec3f(0))
    joint.CreateLocalPos1Attr(Gf.Vec3f(0))
    joint.CreateLocalRot0Attr(Gf.Quatf(1))
    joint.CreateLocalRot1Attr(Gf.Quatf(1))
    joint.CreateExcludeFromArticulationAttr(True)
    # Only the mounting pair is excluded, not the gripper, arm or legs.
    joint.CreateCollisionEnabledAttr(False)
    return True
