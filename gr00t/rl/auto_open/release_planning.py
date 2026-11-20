"""Contact release certification with the actual changing gripper aperture."""
import torch

from gr00t.rl.auto_open.joint_grasp import world_boxes,HANDLE_CONTACT_TOLERANCE_M
from gr00t.rl.robot_control.path_acceptance import SceneContactDeparture, contact_departure
from gr00t.rl.robot_control.precision import planning_precision


@planning_precision
def release_path_clear(planner, state, rows, positions, orientations, lengths, apertures, *, diagnostics=None):
    """Keep scene padding; test the selected lever against actual jaw surfaces.

    The selected lever is intentional initial contact, not a solid obstacle for
    the enclosing jaw OBB. Its two physical surface gaps must depart within the
    same one-second grace, never re-enter the contact band after confirmed
    separation, and finish without penetration.
    """
    scene, lever, model = planner.joint_grasp_scene, planner.joint_grasp_lever, planner.joint_grasp_model
    scene.update(state)
    lever.update(state)
    capacity = positions.shape[1]
    active = torch.arange(capacity, device=rows.device)[None] < lengths[:, None]
    initial = world_boxes(model, positions[:, 0], orientations[:, 0], apertures[:, 0])
    history = SceneContactDeparture(scene, rows, initial, positions.new_full((3,), .003), capacity)
    gaps = positions.new_full((len(rows), 2, capacity), torch.inf)
    owner, tick = torch.where(active)
    for begin in range(0, len(owner), 128):
        own, sample = owner[begin:begin+128], tick[begin:begin+128]
        p, q, angle = positions[own, sample], orientations[own, sample], apertures[own, sample]
        corners = world_boxes(model, p, q, angle)
        history.observe(own, sample, corners, positions.new_full((3,), .003), float(planner.pregrasp_environment.dt))
        fixed, moving, _, _ = lever.gaps(rows[own], model, p, q, angle, maximum_distance=.02)
        gaps[own, 0, sample], gaps[own, 1, sample] = fixed, moving
    dt = float(planner.pregrasp_environment.dt)
    # A micrometre-scale positive gap is still within the grasp contact band,
    # not a confirmed separation. Use that same band to end the inherited
    # contact state; after separation the band cannot be re-entered. The final
    # selected-handle surface gap remains strictly nonpenetrating, as before.
    tolerance=HANDLE_CONTACT_TOLERANCE_M
    target_clear = contact_departure((gaps-tolerance).flatten(0, 1),
        active[:, None].expand_as(gaps).flatten(0, 1), dt,
        endpoint_clearance_m=-tolerance).reshape(len(rows), 2).all(-1)
    scene_clear = history.finish(lengths, dt)
    if diagnostics is not None:
        endpoint=(lengths-1).clamp(0,capacity-1)
        diagnostics.update(scene_clear=scene_clear, target_clear=target_clear,
            confirmed_separation_clearance_m=positions.new_full((len(rows),),tolerance),
            initial_target_gaps_m=gaps[:,:,0],
            minimum_target_gaps_m=gaps.amin(-1),
            endpoint_target_gaps_m=gaps.gather(2,endpoint[:,None,None].expand(-1,2,1)).squeeze(-1))
        separated=((gaps>tolerance)&active[:,None]).cummax(-1).values
        diagnostics['target_separation_confirmed']=separated.any(-1)
        diagnostics['target_reentered_contact_band']=(
            separated&active[:,None]&(gaps<=tolerance)).any(-1)
    return scene_clear & target_clear
