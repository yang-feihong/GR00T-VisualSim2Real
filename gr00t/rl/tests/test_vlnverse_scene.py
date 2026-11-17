import json

import numpy as np
from PIL import Image

from gr00t.rl.simulator.isaacsim.vlnverse_scene import (
    discover_vlnverse_scenes,
)


def _make_scene(root, scene_id, *, with_navigation=True):
    scene_dir = root / scene_id
    scene_dir.mkdir()
    (scene_dir / "start_result_navigation.usd").write_text(
        '#usda 1.0\n(defaultPrim = "Root" metersPerUnit = 1 upAxis = "Z")\ndef Xform "Root" {}\n',
        encoding="utf-8",
    )
    if with_navigation:
        occupancy = np.full((21, 21), 255, dtype=np.uint8)
        occupancy[[0, -1], :] = 0
        occupancy[:, [0, -1]] = 0
        Image.fromarray(occupancy).save(scene_dir / "occupancy.png")
        (scene_dir / "occupancy.json").write_text(
            json.dumps(
                {
                    "scale": 0.1,
                    "lower": [-1.05, -1.05, 0.0],
                    "upper": [1.05, 1.05, 1.0],
                }
            ),
            encoding="utf-8",
        )
        (scene_dir / "rooms.json").write_text("[]", encoding="utf-8")
    return scene_dir


def test_discovery_does_not_require_navigation_sidecars(tmp_path):
    _make_scene(tmp_path, "kujiale_0002", with_navigation=False)
    _make_scene(tmp_path, "kujiale_0001")
    records = discover_vlnverse_scenes(tmp_path)
    assert [record.scene_id for record in records] == ['kujiale_0001', 'kujiale_0002']
    records = discover_vlnverse_scenes(tmp_path, require_navigation_metadata=True)
    assert [record.scene_id for record in records] == ["kujiale_0001"]
    assert records[0].has_navigation_metadata
