"""Legacy mass/friction grip-force estimates must not reject prepared scenes."""

import json
import math

import pytest

from gr00t.rl.pick import prepare_batch


@pytest.mark.parametrize("task", ["external", "basket"])
def test_preparation_does_not_reject_legacy_grip_force_bound(tmp_path, monkeypatch, task):
    episodes = {
        seed: {
            "seed": seed,
            "asset": {
                "name": f"object_{seed}",
                "size_m": [0.03, 0.03, 0.03],
                "mass_kg": 0.1,
                "grip_aperture_bound_rad": math.pi if seed == 1 else 1.0,
            },
        }
        for seed in range(3)
    }
    monkeypatch.setattr(prepare_batch, f"prepare_{task}_batch", lambda *a, **kw: episodes)
    output = tmp_path / "prepared.json"
    monkeypatch.setattr(
        "sys.argv",
        ["prepare_batch", "--seeds", "0", "1", "2", "--task", task, "--output", str(output)],
    )
    prepare_batch.main()
    rows = json.loads(output.read_text())
    assert rows[0]["episode"] == episodes[0]
    assert rows[2]["episode"] == episodes[2]
    assert rows[1]["episode"] == episodes[1]
    assert not hasattr(prepare_batch, "validate_episode_grip_force")
