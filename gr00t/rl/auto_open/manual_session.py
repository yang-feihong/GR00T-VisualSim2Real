"""Retain a fixed Door232 scene while replacing every episode's task state."""
from contextlib import nullcontext
import json
import os
from pathlib import Path

_runner = None
_batch = 0


def appearance_context(runner):
    layer = getattr(runner, '_episode_appearance_layer', None)
    if layer is None:
        return nullcontext()
    from pxr import Usd
    return Usd.EditContext(runner.env.sim.stage, layer)


def acquire_runner(args, factory):
    global _runner, _batch
    if not getattr(args, '_persistent_scene', False):
        return factory(args)
    if args.door_scene != 'manual' or args.task_kind != 'door':
        raise ValueError('Persistent scene collection requires manual Door232')
    reused = _runner is not None
    if not reused:
        _runner = factory(args)
        from pxr import Sdf
        layer = Sdf.Layer.CreateAnonymous('collection_episode_appearance')
        # All episode appearance opinions live in one disposable layer. Clearing
        # it restores native materials, including colored -> original transitions.
        stage = _runner.env.sim.stage
        stage.GetSessionLayer().subLayerPaths.insert(0, layer.identifier)
        _runner._episode_appearance_layer = layer
    runner = _runner
    env = runner.env
    active_count = len(args.episode_seeds)
    replay = getattr(args, 'replay_source_dataset_dir', None) is not None
    if active_count != env.num_envs and not replay:
        raise ValueError('Persistent scene pool size changed')
    if active_count > env.num_envs:
        # A service whose very first request was shorter than its camera pool
        # can grow once when a full wave arrives. Never shrink for a tail wave.
        runner.args.clear_stage_on_close = True
        runner.close()
        _runner = None
        return acquire_runner(args, factory)
    runner._episode_appearance_layer.Clear()
    runner.args = args
    runner.timestamp = 0
    runner._rgb_camera_dumped = False
    runner._reset_timing_stats()
    env.reset_policy_history_on_reset = True
    env.cfg.seed = int(args.seed)
    previous_seeds = list(env.cfg.vlnverse_episode_seeds)
    scene_seeds = list(args.episode_seeds) + previous_seeds[active_count:]
    env.cfg.doorman_episode_seeds = scene_seeds
    env.cfg.vlnverse_episode_seeds = scene_seeds
    args.vlnverse_doorways = env.vlnverse_doorways[:active_count]
    # Rejection history belongs to an episode, not to a physical scene slot.
    for name in ('_doorman_rejected_reset_poses', '_doorman_rejected_reset_valid'):
        value = getattr(env, name, None)
        if value is not None:
            value.zero_()
    if reused:
        if replay:
            # Restore each new episode's captured door before validating the
            # source scene. Pool slots are not permanently bound to a seed.
            from pxr import Gf, UsdPhysics
            from gr00t.rl.simulator.isaacsim.asset_snapshot_restore import restore_asset_snapshot
            from gr00t.rl.manual_doors.articulation import configure_fixed_base
            snapshots = args.doorman_source_asset_snapshots
            targets = env.cfg.scene_mechanism_targets[:active_count]
            origins = env.scene.env_origins.detach().cpu().tolist()
            for row, (path, snapshot) in enumerate(zip(targets, snapshots, strict=True)):
                restore_asset_snapshot(env.sim.stage, path, snapshot)
                configure_fixed_base(env.sim.stage, path)
                fixed = UsdPhysics.FixedJoint(env.sim.stage.GetPrimAtPath(path + '/source_frame/fixed_joint'))
                fixed.GetLocalPos0Attr().Set(Gf.Vec3f(*[
                    a + b for a, b in zip(env.vlnverse_doorways[row]['center'], origins[row])]))
        else:
            from gr00t.rl.manual_doors.physics import author_episode_dynamics
            for target, seed in zip(env.cfg.scene_mechanism_targets, args.episode_seeds, strict=True):
                author_episode_dynamics(env.sim.stage, target, seed)
        from gr00t.rl.manual_doors.physics import sync_retained_dynamics
        sync_retained_dynamics(env, active_count)
        from gr00t.rl.simulator.isaacsim.scene_brightness import randomize_scene_brightness
        brightness = randomize_scene_brightness(
            env.sim.stage, env.scene_assembly.roots[:active_count], args.episode_seeds,
            recorded=getattr(args, 'scene_brightness_records', None))
        env.scene_brightness[:active_count] = brightness
        env.scene_assembly.brightness = env.scene_brightness
    _batch += 1
    receipt = dict(pid=os.getpid(), batch=_batch, scene_reused=reused,
                   source_fingerprint_sha256=os.environ.get('AUTO_OPEN_SOURCE_FINGERPRINT'),
                   seeds=list(args.episode_seeds), scene_identity=id(env.sim.stage),
                   active_environments=active_count, pool_environments=env.num_envs,
                   robot_identity=id(env.robot), door_identity=id(env.door),
                   origins=env.scene.env_origins.detach().cpu().tolist(),
                   brightness_seeds=[r.get('episode_seed') if r else None
                                     for r in env.scene_brightness])
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    (Path(args.output_dir)/'persistent_scene.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print('[persistent-scene] '+json.dumps(receipt), flush=True)
    return runner
