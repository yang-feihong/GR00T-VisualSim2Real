"""Scalar scene-door randomization, independent of CAD generation and tasks."""
import numpy as np


PHYSICS_RECIPE_FIELDS = (
    'rand_door_width', 'rand_door_height', 'rand_door_handle_height', 'rand_door_handle_width',
    'door_weight', 'rand_door_weight', 'rand_door_handle_type', 'door_handle_type',
    'rand_door_open_lr', 'door_open_lr', 'rand_door_open_io', 'door_open_io',
    'rand_total_wall_height', 'rand_axle_length', 'rand_handle_length', 'rand_hook_length',
    'rand_handle_radius', 'rand_spawn_hook',
    'rand_hinge_joint_friction', 'rand_hinge_drive_damping', 'rand_hinge_drive_max_force',
    'rand_handle_drive_max_force',
)


def physics_recipe(cfg):
    """Offline serialization: all numeric asset choices remain in the USD."""
    parameters = {name: getattr(cfg, name) for name in PHYSICS_RECIPE_FIELDS}
    for name in ('hinge_friction_range', 'hinge_resistance_mixture',
                 'joint_dynamics_policy', 'handle_drive_stiffness_range'):
        if hasattr(cfg, name):
            parameters[name] = getattr(cfg, name)
    return dict(schema='native_door_scalar_randomization_v1', stream='door_physics',
                parameters=parameters)


def apply_asset_physics_randomization(prim, episode_seed):
    """Retain asset mass sampling; apply the current shared joint policy."""
    import json
    from types import SimpleNamespace
    from pxr import UsdPhysics
    from .door_dynamics import POLICY, author_joint_dynamics
    from legged_gym.utils.episode_rng import stream_seed

    recipe = json.loads(prim.GetCustomDataByKey('scene_mechanism_randomization'))
    if recipe['schema'] != 'native_door_scalar_randomization_v1':
        raise ValueError('Unsupported asset physics randomization recipe')
    cfg = SimpleNamespace(**recipe['parameters'], random_seed=stream_seed(episode_seed, recipe['stream']))
    values = sample_native_door_physics(cfg, current_joint_dynamics=True)
    stage = prim.GetStage()
    root = str(prim.GetPath())
    hinge = stage.GetPrimAtPath(root + prim.GetCustomDataByKey('scene_hinge_joint_path'))
    handle = stage.GetPrimAtPath(root + prim.GetCustomDataByKey('scene_handle_joint_path'))
    panel_targets = UsdPhysics.Joint(hinge).GetBody1Rel().GetTargets() if hinge else ()
    panel = stage.GetPrimAtPath(panel_targets[0]) if len(panel_targets) == 1 else None
    if not hinge or not handle or not panel:
        raise ValueError('Compiled scene mechanism has incomplete physical bodies')
    UsdPhysics.MassAPI(panel).GetMassAttr().Set(values['doorWeight'])
    author_joint_dynamics(hinge, handle, values)
    for key, value in values.items():
        prim.SetCustomDataByKey(key, value if key in ('doorWeight', 'hingeResistanceBand') else float(np.float32(value)))
    prim.SetCustomDataByKey('jointDynamicsPolicy', POLICY)
    return values


def sample_hinge_resistance(cfg, rng=None):
    """Current uniform draw, or replay an older scalar recipe's draw order."""
    rng = np.random if rng is None else rng
    if hasattr(cfg, 'hinge_friction_range'):
        from .door_dynamics import sample_hinge_friction
        return 0, sample_hinge_friction(rng, cfg), 0., 0.
    mixture = cfg.hinge_resistance_mixture
    if not mixture:
        raise ValueError('hinge_resistance_mixture must contain at least one band')
    weights = np.asarray([band[0] for band in mixture], dtype=np.float64)
    if np.any(weights < 0.) or not np.isfinite(weights).all() or weights.sum() <= 0.:
        raise ValueError('hinge resistance weights must be finite, non-negative, and non-zero')
    band = int(rng.choice(len(mixture), p=weights / weights.sum()))
    _, friction, damping, maximum = mixture[band]
    for name, interval in (('joint friction', friction), ('drive damping', damping), ('max damping torque', maximum)):
        if len(interval) != 2 or interval[0] < 0. or interval[1] < interval[0]:
            raise ValueError('invalid hinge %s range: %s' % (name, interval))
    return band, float(rng.uniform(*friction)), float(rng.uniform(*damping)), float(rng.uniform(*maximum))


def sample_native_door_physics(cfg, *, current_joint_dynamics=False):
    """Replay only legacy scalar draws; never build throwaway geometry.

    Native CAD fixes the first four dimensions. The remaining ignored draws
    preserve the original stream before hinge/handle physics is sampled.
    """
    fixed = ('rand_door_width', 'rand_door_height', 'rand_door_handle_height', 'rand_door_handle_width')
    if any(getattr(cfg, name) is None for name in fixed) or cfg.random_seed is None:
        raise ValueError('Compiled native physics requires fitted dimensions and an episode seed')
    rng = np.random.RandomState(int(cfg.random_seed) % (2**32))
    mass = (float(rng.uniform(*cfg.door_weight)) if cfg.rand_door_weight is None else float(cfg.rand_door_weight))
    for override, choices in (('rand_door_handle_type', 'door_handle_type'),
                              ('rand_door_open_lr', 'door_open_lr'), ('rand_door_open_io', 'door_open_io')):
        if getattr(cfg, override) is None:
            rng.choice(getattr(cfg, choices))
    for override, interval in (('rand_total_wall_height', (2.4, 3.)),
                               ('rand_axle_length', (.18, .21)), ('rand_handle_length', (.11, .14)),
                               ('rand_hook_length', (.04, .06)), ('rand_handle_radius', (.011, .015))):
        if getattr(cfg, override) is None:
            rng.uniform(*interval)
    rng.uniform(.03, .05)
    # Legacy panel subdivision shares the physical stream, even for native
    # CAD where those generated shapes are hidden. Keep that historical order.
    rng.uniform(.04, .08)
    subdivisions = rng.randint(0, 5)
    if subdivisions <= 2:
        rng.uniform(.1, .15)
    rng.uniform(0., .15)
    if cfg.rand_spawn_hook is None:
        rng.rand()
    if rng.rand() < .5:
        rng.uniform(.05, .1)
    if current_joint_dynamics or getattr(cfg, 'joint_dynamics_policy', None) is not None:
        from .door_dynamics import POLICY, sample_joint_dynamics
        if getattr(cfg, 'joint_dynamics_policy', POLICY) != POLICY:
            raise ValueError('Unsupported joint dynamics policy: ' + str(cfg.joint_dynamics_policy))
        # Old compiled recipes retain their mass draw, while their joint
        # settings use the current shared policy without sampling old bands.
        return dict(doorWeight=mass, **sample_joint_dynamics(
            cfg.random_seed, None if current_joint_dynamics else cfg))
    band, friction, damping, maximum = sample_hinge_resistance(cfg, rng)
    friction = friction if cfg.rand_hinge_joint_friction is None else cfg.rand_hinge_joint_friction
    damping = damping if cfg.rand_hinge_drive_damping is None else cfg.rand_hinge_drive_damping
    maximum = maximum if cfg.rand_hinge_drive_max_force is None else cfg.rand_hinge_drive_max_force
    handle = (float(rng.uniform(1., 2.)) if cfg.rand_handle_drive_max_force is None else cfg.rand_handle_drive_max_force)
    values = dict(doorWeight=mass, hingeResistanceBand=band, hingeJointFriction=float(friction),
                hingeDriveDamping=float(damping), hingeDriveMaxForce=float(maximum),
                hingeDriveStiffness=0., handleDriveMaxForce=float(handle))
    return values
