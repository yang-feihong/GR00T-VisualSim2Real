"""Group only static-scene selection; episode randomization keeps its own seed."""

from gr00t.rl.simulator.isaacsim.vlnverse_selection import select_scene_key


def select_pick_scene(records, seed):
    records = sorted(records, key=lambda record: record.scene_id)
    if not records:
        raise ValueError("Cannot select a pick scene from an empty catalog")
    selected = select_scene_key([record.scene_id for record in records], seed)
    return next(record for record in records if record.scene_id == selected)


class PreparationSceneCache:
    """Reuse one immutable GPU scene across a seed group without keeping all rooms."""

    def __init__(self):
        self.path = None
        self.geometry = None

    def get(self, record, cache_root):
        from gr00t.rl.scene.scene_geometry import read_scene_triangles, static_scene_geometry

        path = str(record.usd_path)
        if path != self.path:
            self.geometry = None
            self.path = None
            points, faces, labels, support_ids = read_scene_triangles(
                record.usd_path, cache_root, return_labels=True, return_support_ids=True
            )
            self.geometry = static_scene_geometry(
                points, faces, labels=labels, support_ids=support_ids, ground_plane_z_m=0.0
            )
            self.path = path
        return self.geometry


class AdmissionSceneCache:
    """Borrow already-loaded, scene-local BVHs; admission must never rebuild a room."""

    def __init__(self, episodes, geometries):
        self.geometries = {}
        for episode, geometry in zip(episodes, geometries, strict=True):
            self.geometries[str(episode["scene_usd_path"])] = geometry.source

    def get(self, record, cache_root):
        return self.geometries[str(record.usd_path)]
