"""Keep each jaw's contact view paired with its environment's target body."""
import re

from isaaclab.sensors import ContactSensor
from isaacsim.core.simulation_manager import SimulationManager


class PairedTargetContactSensor(ContactSensor):
    def __init__(self, cfg, target_paths):
        self._target_paths = tuple(str(path) + "/door_handle" for path in target_paths)
        if not self._target_paths:
            raise ValueError("Target contact sensors require explicit target paths")
        # ContactSensor uses this field to allocate filtered force/point buffers.
        # The view below supplies the complete per-sensor mapping to PhysX.
        super().__init__(cfg.replace(filter_prim_paths_expr=[self._target_paths[0]]))

    def _initialize_impl(self):
        physics = SimulationManager.get_physics_sim_view()
        original = physics.create_rigid_contact_view

        def create(pattern, filter_patterns=(), max_contact_data_count=0):
            paths = [str(path) for path in self._body_physx_view.prim_paths]
            targets = [self._target_paths[int(path.split("/env_", 1)[1].split("/", 1)[0])]
                       for path in paths]
            if len(paths) != len(self._target_paths):
                raise RuntimeError("Expected exactly one jaw sensor per target environment")
            for sensor, target in zip(paths, targets):
                sensor_environment = re.match(r"^(.*?/env_\d+)(?:/|$)", sensor)
                target_environment = re.match(r"^(.*?/env_\d+)(?:/|$)", target)
                if (sensor_environment is None or target_environment is None
                        or sensor_environment[1] != target_environment[1]):
                    raise RuntimeError("Contact sensor/target environment mismatch")
            view = original(paths, filter_patterns=[[target] for target in targets],
                            max_contact_data_count=max_contact_data_count)
            if list(view.sensor_paths) != paths or view.filter_count != 1:
                raise RuntimeError("Contact view did not preserve explicit target pairing")
            return view

        # SDK sensor initialization is synchronous. Reuse its buffer allocation
        # and point/history handling, replacing only view construction.
        physics.create_rigid_contact_view = create
        try:
            super()._initialize_impl()
        finally:
            physics.create_rigid_contact_view = original
