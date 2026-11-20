"""IsaacLab's default plane with the same authored asset loaded locally."""
import logging
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.terrains import TerrainImporter


GROUND_USD = Path(__file__).parent / 'assets/isaac_ground/default_environment.usd'


class LocalGroundPlaneImporter(TerrainImporter):
    def import_ground_plane(self, name: str, size: tuple[float, float] = (2.0e6, 2.0e6)):
        # Match TerrainImporter.import_ground_plane's prim, material, size and
        # color contract. Only the identical source asset's location changes.
        prim_path = self.cfg.prim_path + f'/{name}'
        if prim_path in self.terrain_prim_paths:
            raise ValueError(f'A terrain with the name {name!r} already exists. Existing terrains: {self.terrain_names}.')
        self.terrain_prim_paths.append(prim_path)
        color = (0.0, 0.0, 0.0)
        if self.cfg.visual_material is not None:
            material = self.cfg.visual_material.to_dict()
            if 'diffuse_color' in material:
                color = material['diffuse_color']
            else:
                logging.getLogger(__name__).warning('Ground plane material has no diffuse_color; using black.')
        ground = sim_utils.GroundPlaneCfg(usd_path=str(GROUND_USD),
            physics_material=self.cfg.physics_material, size=size, color=color)
        ground.func(prim_path, ground)
