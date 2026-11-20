"""Opening task environment construction, shared by live control and diagnostics."""


def create_door_environment(args, configure_cfg=None):
    from legged_gym.envs.manip_loco.manip_loco import ManipLocoIsaacLab
    from legged_gym.utils.helpers import build_env_cfg

    cfg = build_env_cfg(args, for_play=True)
    if configure_cfg is not None:
        configure_cfg(cfg)
    if getattr(args, "seed", None) is not None and hasattr(cfg, "seed"):
        cfg.seed = int(args.seed)
    if bool(cfg.env.teleop_mode):
        cfg.episode_length_s = 10000.0
    if getattr(args, "door_scene", "doorman") == "doorman" and cfg.terrain.terrain_type == "plane":
        from gr00t.rl.auto_open.local_ground import LocalGroundPlaneImporter

        cfg.terrain.class_type = LocalGroundPlaneImporter
    environment_type = ManipLocoIsaacLab
    if getattr(args, "door_scene", "doorman") == "vlnverse":
        from gr00t.rl.vlnverse_doors.environment import VlnverseDoorEnvironment

        environment_type = VlnverseDoorEnvironment
    return environment_type(cfg), cfg
