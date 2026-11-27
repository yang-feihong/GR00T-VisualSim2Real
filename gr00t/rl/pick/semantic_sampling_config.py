"""One configurable semantic distribution for external objects and destinations."""
from dataclasses import dataclass
import json
import math
from pathlib import Path

CATEGORIES = ('furniture_on', 'furniture_beside', 'windowsill', 'wall_beside', 'wall_corner', 'door_beside')
RELATIONS = ('on', 'beside_floor', 'windowsill_on', 'beside_wall_floor', 'corner_floor', 'beside_door_floor')
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / 'config/pick/support_sampling.json'
NON_FLOOR = (0, 2)


@dataclass(frozen=True)
class SemanticSamplingConfig:
    weights: tuple
    assets_root: str | None = None
    cache_root: str | None = None

    def __post_init__(self):
        if len(self.weights) != len(CATEGORIES) or any(not math.isfinite(w) or w < 0 for w in self.weights) or sum(self.weights) <= 0:
            raise ValueError('Six finite non-negative semantic weights with positive total are required')

    def serialize(self):
        return dict(category_weights=dict(zip(CATEGORIES, self.weights, strict=True)), assets_root=self.assets_root, cache_root=self.cache_root)

    @classmethod
    def from_dict(cls, value):
        weights = value['category_weights']
        if set(weights) != set(CATEGORIES):
            raise ValueError(f'category_weights must specify exactly {CATEGORIES}')
        root = value.get('assets_root')
        return cls(tuple(float(weights[k]) for k in CATEGORIES), None if root is None else str(root), value.get("cache_root"))


def load_sampling_config(path=None):
    config_path = Path(path or DEFAULT_CONFIG).expanduser().resolve()
    value = json.loads(config_path.read_text())
    for key in ('assets_root','cache_root'):
        if value.get(key) is not None:
            root = Path(value[key]).expanduser()
            value[key] = str((config_path.parent / root).resolve()) if not root.is_absolute() else str(root)
    return SemanticSamplingConfig.from_dict(value)
