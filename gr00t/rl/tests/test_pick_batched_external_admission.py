"""External object support admission matches each original scene under padded batching."""

import pytest
import torch

from gr00t.rl.scene.batched_geometry import BatchedSceneGeometry
from gr00t.rl.pick.distractors import object_category
from gr00t.rl.pick.external_initialization import ExternalAdmissionInputs, scene_object_checks_batch
from gr00t.rl.scene.geometry_views import TranslatedGeometry
from gr00t.rl.scene.scene_geometry import SURFACE_NAMES, SceneGeometry
from gr00t.rl.pick.tensor_planning import episode_in_world

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU scene admission")


def reference_object_checks(episode, state, geometry):
    """Independent box-bottom support calculation for these synthetic scenes."""
    descriptors = [episode, *episode.get("distractors", [])]
    poses = torch.cat((state["object_state"][:, None], state["distractor_states"]), 1)
    positions = poses[..., :3]
    ends = positions.clone()
    ends[..., 2] = -0.20
    hits, _, _ = geometry.rays(positions, ends)
    labels = torch.where(
        (geometry.last_hit_types == 5) & (hits[..., 2] < 0.12), 0, geometry.last_hit_types
    )
    expected = labels.new_tensor(
        [SURFACE_NAMES.index(item["support_type"]) for item in descriptors]
    )
    categories = [object_category(item["asset"]) for item in descriptors]
    category_ids = labels.new_tensor([sorted(set(categories)).index(name) for name in categories])
    pairs = category_ids[None] * len(SURFACE_NAMES) + labels
    duplicate = pairs[..., :, None] == pairs[..., None, :]
    duplicate &= ~torch.eye(len(descriptors), device=poses.device, dtype=torch.bool)[None]
    initial = positions.new_tensor([item["object_position"] for item in descriptors])
    half_height = positions.new_tensor([item["asset"]["size_m"][2] / 2 for item in descriptors])
    error = positions[..., 2] - half_height - hits[..., 2]
    stable = (poses[..., 7:10].norm(dim=-1) < 0.03) & (poses[..., 10:13].norm(dim=-1) < 0.15)
    return {
        "object_support_labels_match": (labels == expected).all(-1),
        "all_objects_supported": (error.abs() < 0.02).all(-1),
    }, {
        "actual_support_type_ids": labels.cpu().tolist(),
        "object_support_error_m": error.cpu().tolist(),
        "all_object_speeds_m_s": poses[..., 7:10].norm(dim=-1).cpu().tolist(),
    }


def inputs():
    points = torch.tensor(
        [[-2, -2, 0], [2, -2, 0], [2, 2, 0], [-2, 2, 0]], device="cuda", dtype=torch.float32
    )
    faces = torch.tensor([[0, 1, 2], [0, 2, 3]], device="cuda")
    rooms = [
        SceneGeometry(points, faces, labels=torch.zeros(2, device="cuda", dtype=torch.long)),
        SceneGeometry(
            points + points.new_tensor([0, 0, 0.5]),
            faces,
            labels=torch.ones(2, device="cuda", dtype=torch.long),
        ),
        SceneGeometry(points, faces),
    ]
    origins = points.new_tensor([[0, 0, 0], [5, 4, 0], [-5, 0, 0]])

    def descriptor(category, support, position):
        return dict(
            asset={"name": category, "category": category, "size_m": [0.06] * 3},
            support_type=support,
            object_position=position,
            support_z=0.5 if support == "table" else 0.0,
        )

    episodes = [
        descriptor("orange", "floor", [0.3, -0.2, 0.03]),
        descriptor("orange", "table", [0.3, -0.2, 0.53]),
        descriptor("bottle", "floor", [0.3, -0.2, 0.03]),
    ]
    episodes[0]["distractors"] = [descriptor("apple", "floor", [-0.3, 0.2, 0.03])]
    episodes[1]["distractors"] = [descriptor("orange", "table", [-0.3, 0.2, 0.53])]
    for episode in episodes:
        episode.update(base_xy=[0, 0], station_xy=[0, 0])
    metadata = ExternalAdmissionInputs(episodes, origins, 2)
    root = points.new_zeros(3, 13)
    root[:, :3], root[:, 3] = origins, 1
    root[:, 2] = 0.53
    poses = points.new_zeros(3, 2, 13)
    poses[..., :3], poses[..., 3] = metadata.initial_positions, 1
    poses[2, 1] = torch.nan
    poses[0, 1, 7] = 0.04
    poses[1, 0, 2] += 0.03
    state = dict(root_states=root, object_state=poses[:, 0], distractor_states=poses[:, 1:])
    geometry = BatchedSceneGeometry(rooms, torch.arange(3, device="cuda"), origins)
    return episodes, origins, metadata, state, rooms, geometry


def test_external_admission_matches_scalar_gates_metrics_and_unobserved_slots(monkeypatch):
    episodes, origins, metadata, state, rooms, geometry = inputs()

    def forbidden(*args, **kwargs):
        raise AssertionError(
            "External admission must not serialize decisions inside GPU predicates"
        )

    with monkeypatch.context() as scope:
        for name in ("item", "cpu", "tolist"):
            scope.setattr(torch.Tensor, name, forbidden)
        checks, metrics = scene_object_checks_batch(state, geometry, metadata)
    assert metrics["all_objects_stable"].tolist() == [False, True, True]
    assert metrics["object_category_support_pairs_unique"].tolist() == [True, False, True]
    assert checks["all_objects_supported"].tolist() == [True, False, True]
    assert checks["object_support_labels_match"].all()
    for row in range(3):
        local = {key: value[row : row + 1] for key, value in state.items()}
        count = metadata.counts[row]
        local["distractor_states"] = local["distractor_states"][:, : count - 1]
        expected, expected_metrics = reference_object_checks(
            episode_in_world(episodes[row], origins[row]),
            local,
            TranslatedGeometry(rooms[row], origins[row]),
        )
        for key, value in expected.items():
            torch.testing.assert_close(checks[key][row : row + 1], value)
        for key in ("actual_support_type_ids", "object_support_error_m", "all_object_speeds_m_s"):
            torch.testing.assert_close(
                metrics[key][row : row + 1, :count],
                torch.tensor(expected_metrics[key], device="cuda"),
            )
    assert metrics["actual_support_type_ids"][2, 1] == -1
    assert torch.isnan(metrics["object_support_error_m"][2, 1])


def test_external_admission_is_independent_of_scene_order_and_padded_objects():
    episodes, origins, metadata, state, _, geometry = inputs()
    checks, metrics = scene_object_checks_batch(state, geometry, metadata)
    order = torch.tensor([2, 0, 1], device="cuda")
    shuffled = ExternalAdmissionInputs([episodes[i] for i in (2, 0, 1)], origins[order], 2)
    result, values = scene_object_checks_batch(
        {key: value[order] for key, value in state.items()}, geometry.select(order), shuffled
    )
    for key, value in checks.items():
        torch.testing.assert_close(result[key], value[order])
    for key, value in metrics.items():
        torch.testing.assert_close(values[key], value[order], equal_nan=True)


def test_settled_support_is_independent_of_initial_center_height():
    episodes, origins, metadata, state, _, geometry = inputs()
    # Both table objects are now supported; identical categories remain diagnostic.
    state["object_state"][1, 2] -= 0.03
    state["distractor_states"][0, 0, 7] = 0
    for episode in episodes:
        episode["object_position"][2] += 0.10
        for other in episode.get("distractors", []):
            other["object_position"][2] += 0.10
    metadata = ExternalAdmissionInputs(episodes, origins, 2)
    checks, metrics = scene_object_checks_batch(state, geometry, metadata)
    assert checks["all_objects_supported"].all()
    assert not metrics["object_category_support_pairs_unique"][1]
    assert "object_category_support_pairs_unique" not in checks


def test_shared_physical_contact_limit_and_stability():
    from gr00t.rl.pick.admission_policy import physical_checks

    checks = physical_checks(
        torch.tensor([True, True, True, True]),
        torch.tensor([15, 15, 15, 14]),
        torch.tensor([15, 15, 15, 15]),
        torch.tensor([5.0, 19.9, 20.0, 0.0]),
    )
    assert checks["no_unexpected_nonfoot_contact"].tolist() == [True, True, False, True]
    assert checks["all_objects_stable_15_frames"].tolist() == [True, True, True, False]


@pytest.mark.parametrize("backend", ["native", "packet"])
def test_original_support_instance_accepts_toppling_but_rejects_other_table_and_floor(backend):
    # Two separate tables of the same category, with a floor beyond them.
    vertices, faces, labels, instances = [], [], [], []
    for center, height, category, instance in [(0, 0.5, 1, 11), (2, 0.5, 1, 22), (4, 0, 0, 0)]:
        offset = len(vertices)
        vertices.extend([[center+x, y, height] for x,y in [(-0.8,-1),(0.8,-1),(0.8,1),(-0.8,1)]])
        faces.extend([[offset,offset+1,offset+2],[offset,offset+2,offset+3]])
        labels.extend([category]*2)
        instances.extend([instance]*2)
    from gr00t.rl.scene.scene_geometry import static_scene_geometry
    room = static_scene_geometry(vertices, faces, device="cuda", labels=labels,
                                 support_ids=instances, backend=backend)
    episodes = [dict(asset={"name":"block", "size_m":[0.06,0.06,0.10]},
                     support_type="table", object_position=[0,0,0.55]) for _ in range(3)]
    origins = torch.zeros(3,3,device="cuda")
    metadata = ExternalAdmissionInputs(episodes,origins,1)
    root = torch.zeros(3,13,device="cuda"); root[:,3] = 1
    objects = root.clone()
    objects[:,:3] = objects.new_tensor([[0.3,0,0.53],[2,0,0.55],[4,0,0.05]])
    # First block has fallen onto its side while remaining on the original table.
    objects[0,3:7] = objects.new_tensor([2**-0.5,2**-0.5,0,0])
    geometry = BatchedSceneGeometry([room],torch.zeros(3,device="cuda",dtype=torch.long),origins)
    checks, metrics = scene_object_checks_batch(
        dict(root_states=root,object_state=objects,distractor_states=objects.new_empty(3,0,13)),
        geometry,metadata)
    assert checks["all_objects_supported"].all()
    assert checks["original_support_instance_preserved"].tolist() == [True,False,False]
    assert checks["object_support_labels_match"].tolist() == [True,True,False]
    assert metrics["expected_support_instance_ids"].flatten().tolist() == [11,11,11]
    assert metrics["actual_support_instance_ids"].flatten().tolist() == [11,22,0]


@pytest.mark.parametrize('actual_type,actual_height,expected',[('floor',0.001,True),('floor',-0.05,False),('table',0.0,False)])
def test_same_floor_level_accepts_scene_ground_alias_but_not_furniture_or_other_level(actual_type,actual_height,expected):
    state_points=torch.zeros(1,8,3,device='cuda')
    origins=torch.zeros(1,3,device='cuda')
    episodes=[dict(asset={'name':'cube','size_m':[.06]*3},support_type='floor',object_position=[0,0,.03])]
    metadata=ExternalAdmissionInputs(episodes,origins,1)
    class Geometry:
        def rays(self,starts,ends):
            hits=starts.clone();hits[...,2]=0;hits[:,0,2]=actual_height
            self.last_hit_support_ids=torch.tensor([[17,0]],device='cuda')
            self.last_hit_types=torch.tensor([[1 if actual_type=='table' else 0,0]],device='cuda')
            return hits,torch.ones_like(hits),torch.zeros(starts.shape[:-1],device='cuda')
    poses=torch.zeros(1,13,device='cuda');poses[:,3]=1;poses[:,2]=.03
    checks,_=scene_object_checks_batch(dict(root_states=poses,object_state=poses,distractor_states=poses.new_empty(1,0,13)),Geometry(),metadata)
    assert bool(checks['original_support_instance_preserved'][0])==expected
