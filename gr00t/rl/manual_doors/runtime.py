"""Select the single manual Door232 target for every episode seed."""
import copy


def scene_slot_origins(count, spacing, *, device='cpu'):
    """Bound float32 contact error independently of the increasing seed range."""
    import math
    import torch

    if count < 1 or spacing < 250.:
        raise ValueError('Manual scene slots require a positive count and at least 250m spacing')
    columns = math.ceil(math.sqrt(count))
    rows = math.ceil(count / columns)
    indices = torch.arange(count, device=device)
    origins = torch.zeros((count, 3), dtype=torch.float32, device=device)
    origins[:, 0] = (indices % columns - (columns - 1) / 2) * spacing
    origins[:, 1] = (indices // columns - (rows - 1) / 2) * spacing
    if origins[:, :2].abs().max().item() > 1000.:
        raise ValueError('Manual scene pool exceeds the 1km float32 precision budget; reduce env count')
    return origins


def configure_scene(cfg, args):
    from isaaclab.assets import ArticulationCfg
    from isaaclab.actuators import ImplicitActuatorCfg
    from .asset import default_scene, prepare_scene
    from .articulation import ARTICULATION_ROOT
    if getattr(args, 'doorway_id', None) not in (None, 'Door232', 'manual:Door232'):
        raise ValueError('manual collection only supports Door232')
    if getattr(args, 'door_scene_id', None) not in (None, 'manual_dressed_soldiers'):
        raise ValueError('manual collection only supports the dressed-soldiers scene')
    n = int(args.num_envs)
    cfg.manual_door232 = True
    record = dict(prepare_scene(getattr(args, 'manual_scene_usd', None) or default_scene()),
                  scene_articulation_root=ARTICULATION_ROOT.lstrip('/'))
    snapshots = getattr(args, 'doorman_source_asset_snapshots', None)
    cfg.scene_mechanism_snapshots = snapshots
    cfg.scene_mechanism_targets = [f'/World/envs/env_{i}/ManualScene/CentralEntrance/Door232' for i in range(n)]
    door = ArticulationCfg(prim_path='/World/envs/env_.*/ManualScene/CentralEntrance/Door232',
        articulation_root_prim_path=ARTICULATION_ROOT, spawn=None,
        init_state=ArticulationCfg.InitialStateCfg(pos=tuple(record['center']),rot=tuple(record['root_quat'])),
        actuators={'native': ImplicitActuatorCfg(joint_names_expr=['.*'],stiffness=None,damping=None)})
    cfg.doorman_door_groups = [(door, list(range(n)))]
    cfg.doorman_initial_root_states = [tuple(record['center'])+tuple(record['root_quat'])+(0.,)*6]*n
    cfg.vlnverse_doorways = [copy.deepcopy(record) for _ in range(n)]
    cfg.vlnverse_door_motion = args.door_motion
    cfg.vlnverse_episode_seeds = list(args.episode_seeds) if getattr(args,'episode_seeds',None) is not None else list(range(int(args.seed or 0),int(args.seed or 0)+n))
    for row in cfg.vlnverse_doorways: row['task_motion'] = args.door_motion
    cfg.scene.env_spacing = max(float(cfg.scene.env_spacing), 250.)
    cfg.scene.replicate_physics = False
    args.vlnverse_doorways = cfg.vlnverse_doorways
