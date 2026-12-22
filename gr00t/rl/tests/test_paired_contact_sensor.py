"""Check SDK view pairing without starting a simulator."""
from pathlib import Path
from types import ModuleType, SimpleNamespace
import runpy
import sys

import pytest


def load_sensor(monkeypatch, paths, *, filter_count=1):
    calls = []

    class Physics:
        def create_rigid_contact_view(self, pattern, filter_patterns=(), max_contact_data_count=0):
            calls.append((pattern, filter_patterns, max_contact_data_count))
            return SimpleNamespace(sensor_paths=pattern, filter_count=filter_count)

    physics = Physics()

    class ContactSensor:
        def __init__(self, cfg):
            self.cfg = cfg

        def _initialize_impl(self):
            self._body_physx_view = SimpleNamespace(prim_paths=paths)
            self.view = physics.create_rigid_contact_view(
                self.cfg.prim_path, self.cfg.filter_prim_paths_expr, 1024,
            )

    sensors = ModuleType("isaaclab.sensors")
    sensors.ContactSensor = ContactSensor
    manager = ModuleType("isaacsim.core.simulation_manager")
    manager.SimulationManager = SimpleNamespace(get_physics_sim_view=lambda: physics)
    monkeypatch.setitem(sys.modules, "isaaclab.sensors", sensors)
    monkeypatch.setitem(sys.modules, "isaacsim.core.simulation_manager", manager)
    path = Path(__file__).parents[1] / "robot_control/paired_contact_sensor.py"
    cls = runpy.run_path(str(path))["PairedTargetContactSensor"]

    class Config:
        prim_path = "/World/envs/env_.*/Robot/link06"
        filter_prim_paths_expr = ["/World/envs/env_.*/VlnverseScene/InteractiveDoors/.*/door_handle"]

        def replace(self, **fields):
            return SimpleNamespace(prim_path=self.prim_path, **fields)

    return cls, Config(), physics, calls


@pytest.mark.parametrize("provider", ["VlnverseScene", "ManualScene"])
def test_pairing_uses_environment_identity_in_sdk_body_order(monkeypatch, provider):
    paths = [f"/World/envs/env_{i}/Robot/link06" for i in (2, 0, 1)]
    targets = [f"/World/envs/env_{i}/{provider}/InteractiveDoors/Door_{i}" for i in range(3)]
    cls, cfg, physics, calls = load_sensor(monkeypatch, paths)
    original = physics.create_rigid_contact_view
    sensor = cls(cfg, targets)
    sensor._initialize_impl()
    assert calls == [(paths, [[targets[i] + "/door_handle"] for i in (2, 0, 1)], 1024)]
    assert physics.create_rigid_contact_view == original


@pytest.mark.parametrize("failure", ["environment", "filter_count"])
def test_invalid_pairing_fails_and_restores_sdk_constructor(monkeypatch, failure):
    paths = ["/World/envs/env_0/Robot/link06"]
    targets = [f"/World/envs/env_{1 if failure == 'environment' else 0}/VlnverseScene/InteractiveDoors/Door_a"]
    cls, cfg, physics, _ = load_sensor(monkeypatch, paths, filter_count=2 if failure == "filter_count" else 1)
    original = physics.create_rigid_contact_view
    with pytest.raises(RuntimeError):
        cls(cfg, targets)._initialize_impl()
    assert physics.create_rigid_contact_view == original
