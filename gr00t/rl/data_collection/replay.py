"""Task-independent recorded-frame render scheduling."""


def restore_robot_state(robot, joint_position, joint_velocity, *, root_state=None,
                        root_pose=None, root_velocity=None):
    """Write recorded state without advancing physics or publishing commands.

    Both existing recording formats are accepted: complete 13-value root state
    and separate root pose/velocity. Task actors are restored by their adapter.
    """
    if root_state is not None:
        if root_pose is not None or root_velocity is not None:
            raise ValueError("Supply either root state or pose/velocity")
        robot.write_root_state_to_sim(root_state)
    else:
        if root_pose is None or root_velocity is None:
            raise ValueError("Root pose and velocity are both required")
        robot.write_root_pose_to_sim(root_pose)
        robot.write_root_velocity_to_sim(root_velocity)
    robot.write_joint_state_to_sim(joint_position, joint_velocity)


def refresh_restored_scene(env, actors):
    """Refresh buffers after all actor writes; never call a policy or sim.step."""
    env.sim.forward()
    env.robot.update(float(env.dt))
    for actor in actors:
        actor.update(float(env.dt))

def render_frame_batches(lengths, pool_size):
    """Keep each camera slot on one episode until that episode ends."""
    if pool_size < 1:
        raise ValueError("Replay render batch size must be positive")
    for start in range(0, len(lengths), pool_size):
        rows = range(start, min(start + pool_size, len(lengths)))
        for frame in range(max(lengths[row] for row in rows)):
            yield frame, [row for row in rows if frame < lengths[row]]
