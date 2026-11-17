"""Reuse SDK parsing for static scene units, including rooms with mechanisms."""


def _static_sibling_identity(identity, relative):
    """Changes outside a static subtree cannot alter that subtree's colliders."""
    if not (isinstance(identity, tuple) and len(identity) == 2
            and isinstance(identity[0], str) and isinstance(identity[1], tuple)):
        return identity
    replacements = []
    for change in identity[1]:
        if isinstance(change, tuple) and len(change) == 2 and change[0] == 'dynamic_mechanisms':
            # A selected dynamic entity cannot be inside a static sibling.
            # Static/dynamic variants preserve the exact same source geometry.
            continue
        if not isinstance(change, str) or not change.startswith('/'):
            return identity
        if (change == relative or change.startswith(relative + '/')
                or relative.startswith(change + '/')):
            replacements.append(change)
    return identity[0], tuple(replacements)


def partition_around_dynamic_owners(stage, units):
    """Keep whole dynamic owners intact; reuse their independent static siblings."""
    from pxr import Usd, UsdPhysics
    from gr00t.rl.scene.mechanism_assets import PHYSICS_VARIANT, applied_schema_names

    result = []
    plans = {}
    for root, identity in units:
        root_prim = stage.GetPrimAtPath(root)
        registered = root_prim.GetCustomDataByKey('scene_mechanism_paths') or ()
        state = tuple((relative, stage.GetPrimAtPath(root + relative).GetVariantSet(PHYSICS_VARIANT).GetVariantSelection())
                      for relative in registered)
        key = identity, state
        if key in plans:
            result.extend((root + relative, asset) for relative, asset in plans[key])
            continue
        begin = len(result)
        nodes = list(Usd.PrimRange(root_prim, Usd.TraverseInstanceProxies()))
        owners, dynamic_ancestors, collider_ancestors, compound = set(), set(), set(), set()

        def ancestors(path, output):
            while path.startswith(root):
                output.add(path)
                if path == root:
                    break
                path = path.rsplit('/', 1)[0]

        for prim in nodes:
            path = str(prim.GetPath())
            if (prim.HasAPI(UsdPhysics.RigidBodyAPI) or prim.HasAPI(UsdPhysics.ArticulationRootAPI)
                    or prim.IsA(UsdPhysics.Joint)):
                owners.add(path)
                ancestors(path, dynamic_ancestors)
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                compound.add(path)
                if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not False:
                    ancestors(path, collider_ancestors)
            if 'PhysxMeshMergeCollisionAPI' in applied_schema_names(prim):
                compound.add(path)
        if not owners:
            result.append((root, identity))
            plans[key] = [('', identity)]
            continue

        def walk(prim):
            path = str(prim.GetPath())
            relative = path[len(root):]
            if path not in dynamic_ancestors:
                if path in collider_ancestors:
                    result.append((path, ('static-sibling', _static_sibling_identity(identity, relative), relative)))
                return
            # Splitting within a body, articulation, joint or compound collider
            # could change ownership or duplicate shapes. Leave it unreplicated.
            if path in owners or path in compound:
                result.append((path, ('dynamic-owner', identity, relative)))
                return
            for child in prim.GetFilteredChildren(Usd.TraverseInstanceProxies()):
                walk(child)

        walk(stage.GetPrimAtPath(root))
        plans[key] = [(path[len(root):], asset) for path, asset in result[begin:]]
    return result


class StaticRoomReplication:
    def __init__(self, stage, groups):
        import omni.physx
        from pxr import UsdUtils

        self.groups = groups
        self.targets = ()
        self.stage_id = UsdUtils.StageCache.Get().Insert(stage).ToLongInt()
        self.interface = omni.physx.get_physx_replicator_interface()
        self.interface.register_replicator(
            self.stage_id, self._exclude, self._replicate, self._rename
        )

    def _exclude(self, stage_id):
        return [path for _, targets in self.groups for path in targets]

    def _replicate(self, stage_id):
        for source, targets in self.groups:
            self.targets = targets
            self.interface.replicate(stage_id, source, len(targets), False, False)
        self.targets = ()

    def _rename(self, path, index):
        return self.targets[index]

    def close(self):
        if self.stage_id is not None:
            self.interface.unregister_replicator(self.stage_id)
            self.stage_id = None


def register_static_room_replication(stage, scene_roots):
    from pxr import Usd, UsdPhysics

    from .scene_partition import partition_static_scene_roots
    units = partition_around_dynamic_owners(stage, partition_static_scene_roots(stage, scene_roots))
    by_asset = {}
    for path, asset in units:
        by_asset.setdefault(asset, []).append(path)
    groups = []
    for paths in by_asset.values():
        if len(paths) < 2:
            continue
        root = stage.GetPrimAtPath(paths[0])
        if any(
            prim.HasAPI(UsdPhysics.RigidBodyAPI)
            or prim.HasAPI(UsdPhysics.ArticulationRootAPI)
            or prim.IsA(UsdPhysics.Joint)
            for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies())
        ):
            continue
        groups.append((paths[0], tuple(paths[1:])))
    result = StaticRoomReplication(stage, groups) if groups else None
    if result is not None and hasattr(result, '__dict__'):
        result.total_units = len(units)
        result.parsed_source_units = len(units) - sum(len(targets) for _, targets in groups)
    return result
