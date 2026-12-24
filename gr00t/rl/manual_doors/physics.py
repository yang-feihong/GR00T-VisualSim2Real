"""Per-seed manual-door physics, including updates to retained scene slots."""
from gr00t.rl.scene.door_dynamics import (
    POLICY, author_joint_dynamics, author_metadata, sample_joint_dynamics,
)


def author_episode_dynamics(stage, target, episode_seed):
    from legged_gym.utils.episode_rng import stream_seed

    root = stage.GetPrimAtPath(target)
    values = sample_joint_dynamics(stream_seed(episode_seed, 'door_physics'))
    author_joint_dynamics(stage.GetPrimAtPath(target + '/source_frame/hinge_joint'),
                          stage.GetPrimAtPath(target + '/door_panel/handle_joint'), values)
    author_metadata(root, values)
    root.SetCustomDataByKey('jointDynamicsPolicy', POLICY)
    return values


def sync_retained_dynamics(env, active_count):
    """USD edits alone do not update an already-created PhysX articulation.

    Read the authored values after sampling OR snapshot restoration. Update
    both PhysX and implicit-actuator buffers, retaining inactive tail slots.
    """
    import torch
    from pxr import UsdPhysics

    stage = env.sim.stage
    for asset, rows in zip(env.door.assets, env.door.group_env_ids, strict=True):
        local_ids = torch.nonzero(rows < active_count, as_tuple=False).flatten()
        if not local_ids.numel():
            continue
        joints = [asset.joint_names.index(name) for name in ('hinge_joint', 'handle_joint')]
        values = {key: [] for key in ('stiffness', 'damping', 'limit', 'friction')}
        for row in rows[local_ids].detach().cpu().tolist():
            target = env.cfg.scene_mechanism_targets[row]
            prims = [stage.GetPrimAtPath(target + suffix) for suffix in
                     ('/source_frame/hinge_joint', '/door_panel/handle_joint')]
            drives = [UsdPhysics.DriveAPI(prim, 'angular') for prim in prims]
            values['stiffness'].append([drive.GetStiffnessAttr().Get() for drive in drives])
            values['damping'].append([drive.GetDampingAttr().Get() for drive in drives])
            values['limit'].append([drive.GetMaxForceAttr().Get() for drive in drives])
            values['friction'].append([prim.GetAttribute('physxJoint:jointFriction').Get() for prim in prims])
        values = {key: asset.data.joint_pos.new_tensor(value) for key, value in values.items()}
        for key, method in (('stiffness', asset.write_joint_stiffness_to_sim),
                            ('damping', asset.write_joint_damping_to_sim),
                            ('limit', asset.write_joint_effort_limit_to_sim),
                            ('friction', asset.write_joint_friction_coefficient_to_sim)):
            method(values[key], joint_ids=joints, env_ids=local_ids)
        for actuator in asset.actuators.values():
            if not actuator.is_implicit_model:
                raise ValueError('Retained manual doors require implicit actuators')
            indices = list(range(len(asset.joint_names)))[actuator.joint_indices] if isinstance(
                actuator.joint_indices, slice) else list(actuator.joint_indices)
            for column, joint in enumerate(joints):
                if joint not in indices:
                    continue
                index = indices.index(joint)
                for name, key in (('stiffness', 'stiffness'), ('damping', 'damping'),
                                  ('effort_limit', 'limit'), ('effort_limit_sim', 'limit')):
                    getattr(actuator, name)[local_ids, index] = values[key][:, column]
