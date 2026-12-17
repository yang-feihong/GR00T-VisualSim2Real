"""Paired geometric, temporal and oscillation metrics from passive physical traces.

Uses BEFORE measurement: the observation available when this tick's reference is
issued. All speed/lag analysis uses reference position; no recorded actions are
substituted with physical targets. Contact remains unlabelled unless explicit.
"""

import argparse
import json
from pathlib import Path
import numpy as np

DT = 0.02


def stats(a):
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    return (
        dict(
            n=len(a),
            mean=float(a.mean()),
            median=float(np.median(a)),
            p95=float(np.quantile(a, 0.95)),
            max=float(a.max()),
        )
        if len(a)
        else dict(n=0)
    )


def project(actual, ref):
    d = np.diff(ref, axis=0)
    length = np.linalg.norm(d, axis=-1)
    valid = length > 1e-7
    starts = np.flatnonzero(valid)
    if not len(starts):
        return None
    d = d[valid]
    a = ref[:-1][valid]
    length = length[valid]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ref, axis=0), axis=-1))]
    out = []
    for i in range(0, len(actual), 128):
        rel = actual[i : i + 128, None] - a[None]
        u = np.clip((rel * d[None]).sum(-1) / (length**2)[None], 0, 1)
        residual = rel - u[..., None] * d
        k = np.linalg.norm(residual, axis=-1).argmin(-1)
        r = np.arange(len(k))
        fraction = u[r, k]
        tangent = d[k] / length[k, None]
        out.append(
            (s[starts[k]] + fraction * length[k], (starts[k] + fraction) * DT, tangent, starts[k], fraction)
        )
    return tuple(np.concatenate([o[k] for o in out]) for k in range(5))


def smooth(a, width=25):
    pad = np.pad(a, ((width // 2, width // 2), (0, 0)), mode="edge")
    return np.stack(
        [np.convolve(pad[:, k], np.ones(width) / width, "valid") for k in range(a.shape[1])], axis=-1
    )


def metrics(ref, actual, command, timed_index=None):
    """Measure a 50 Hz trace, retaining geometric and timing errors separately.

    timed_index is the original planner's sample index. Unlike observation time,
    it does not advance while a reference governor inserts a hold. Comparing
    both clocks prevents pacing from appearing to remove its own time cost.
    """
    error = actual - ref
    n = len(ref)
    duration = n * DT
    res = error - smooth(error)
    fft = np.fft.rfft(res, axis=0)
    freq = np.fft.rfftfreq(n, DT)
    band = (freq >= 1) & (freq <= 10)
    # Parseval RMS. Odd/even Nyquist is outside this 1-10 Hz band.
    band_rms = np.sqrt(2 * (np.abs(fft[band]) ** 2).sum() / n**2)
    states = np.zeros(3)
    crossings = 0
    for sample in res:
        sign = np.where(sample > 0.0005, 1, np.where(sample < -0.0005, -1, 0))
        crossings += int(((sign != 0) & (states != 0) & (sign != states)).sum())
        states = np.where(sign != 0, sign, states)
    spans = []
    for i in range(max(1, n - 24)):
        spans.append(np.linalg.norm(np.ptp(res[i : i + 25], axis=0)))
    correction = command - ref
    jitter = correction - smooth(correction)
    velocity = np.diff(command, axis=0) / DT
    velocity_ripple = velocity - smooth(velocity) if len(velocity) else np.zeros((1, 3))
    acceleration = np.diff(velocity, axis=0) / DT
    result = dict(
        ticks=n,
        rmse_mm=float(np.sqrt((error**2).sum(-1).mean()) * 1000),
        end_error_mm=float(np.linalg.norm(error[-1]) * 1000),
        ripple_rms_mm=float(np.sqrt((res**2).sum(-1).mean()) * 1000),
        ripple_band_1_10hz_rms_mm=float(band_rms * 1000),
        ripple_reversal_per_s=crossings / duration,
        ripple_window_span_p95_mm=float(np.quantile(spans, 0.95) * 1000),
        command_ripple_rms_mm=float(np.sqrt((jitter**2).sum(-1).mean()) * 1000),
        command_velocity_ripple_rms_mm_s=float(np.sqrt((velocity_ripple**2).sum(-1).mean()) * 1000),
        command_acceleration_rms_m_s2=(
            float(np.sqrt((acceleration**2).sum(-1).mean())) if len(acceleration) else 0.0
        ),
        correction_max_mm=float(np.linalg.norm(correction, axis=-1).max() * 1000),
        finite=bool(np.isfinite(actual).all() and np.isfinite(command).all()),
        low=bool(ref[:, 2].min() < 0.30),
    )
    projection = project(actual, ref)
    if projection is None:
        return result
    sproj, tproj, near_tangent, segment, fraction = projection
    # Use nearest nonzero reference segment at each issuing tick for synchronous
    # tangential/normal decomposition. At holds, retain the closest moving segment.
    d = np.diff(ref, axis=0)
    ln = np.linalg.norm(d, axis=-1)
    moving = np.flatnonzero(ln > 1e-7)
    nearest = moving[np.abs(np.arange(n)[:, None] - moving[None]).argmin(-1)]
    tangent = d[nearest] / ln[nearest, None]
    axial = (error * tangent).sum(-1)
    lateral = error - axial[:, None] * tangent
    arclength = np.r_[0, np.cumsum(ln)]
    lag = arclength - sproj
    projected = ref[segment] + fraction[:, None] * d[segment]
    residual = actual - projected
    cross = residual - (residual * near_tangent).sum(-1, keepdims=True) * near_tangent
    cross_norm = np.linalg.norm(cross, axis=-1)
    # Delay is undefined in stationary holds. Exclude endpoint-clipped projections
    # and require reference >5 mm/s to avoid converting tiny motions to huge times.
    speed = np.r_[ln / DT, 0]
    valid = (speed > 0.005) & (tproj > DT) & (tproj < (n - 2) * DT)
    delay = (np.arange(n) * DT - tproj)[valid] * 1000
    if timed_index is None:
        timed_index = np.arange(n)
    projected_nominal_time = (
        timed_index[segment] - timed_index[0] + fraction * (timed_index[segment + 1] - timed_index[segment])
    ) * DT
    nominal_delay = (np.arange(n) * DT - projected_nominal_time)[valid] * 1000
    result.update(
        along_rmse_mm=float(np.sqrt((axial**2).mean()) * 1000),
        along_lag_mean_mm=float((-axial).mean() * 1000),
        along_abs_p95_mm=float(np.quantile(np.abs(axial), 0.95) * 1000),
        lateral_rmse_mm=float(np.sqrt((lateral**2).sum(-1).mean()) * 1000),
        lateral_p95_mm=float(np.quantile(np.linalg.norm(lateral, axis=-1), 0.95) * 1000),
        lateral_max_mm=float(np.linalg.norm(lateral, axis=-1).max() * 1000),
        geometric_rmse_mm=float(
            np.sqrt(((actual - (ref[segment] + fraction[:, None] * d[segment])) ** 2).sum(-1).mean()) * 1000
        ),
        cross_track_rmse_mm=float(np.sqrt((cross_norm**2).mean()) * 1000),
        cross_track_p95_mm=float(np.quantile(cross_norm, 0.95) * 1000),
        cross_track_max_mm=float(cross_norm.max() * 1000),
        cross_track_over_5mm_fraction=float((cross_norm > 0.005).mean()),
        cross_track_over_10mm_fraction=float((cross_norm > 0.010).mean()),
        path_lag_rmse_mm=float(np.sqrt((lag**2).mean()) * 1000),
        path_lag_mean_mm=float(lag.mean() * 1000),
        delay_samples=int(valid.sum()),
        delay_valid_fraction=float(valid.mean()),
        delay_median_ms=float(np.median(delay)) if len(delay) else None,
        delay_p95_ms=float(np.quantile(delay, 0.95)) if len(delay) else None,
        nominal_delay_median_ms=float(np.median(nominal_delay)) if len(nominal_delay) else None,
        nominal_delay_p95_ms=float(np.quantile(nominal_delay, 0.95)) if len(nominal_delay) else None,
        lateral_over_5mm_fraction=float((np.linalg.norm(lateral, axis=-1) > 0.005).mean()),
        lateral_over_10mm_fraction=float((np.linalg.norm(lateral, axis=-1) > 0.010).mean()),
    )
    for label, mask in [("low_frames", ref[:, 2] < 0.30), ("first_half", arclength <= arclength[-1] * 0.5)]:
        if not mask.any():
            continue
        result[label + "_ticks"] = int(mask.sum())
        result[label + "_rmse_mm"] = float(np.sqrt((error[mask] ** 2).sum(-1).mean()) * 1000)
        result[label + "_cross_track_rmse_mm"] = float(np.sqrt((cross_norm[mask] ** 2).mean()) * 1000)
        result[label + "_along_rmse_mm"] = float(np.sqrt((axial[mask] ** 2).mean()) * 1000)
        result[label + "_ripple_rms_mm"] = float(np.sqrt((res[mask] ** 2).sum(-1).mean()) * 1000)
    return result


def read(root, seeds=None):
    root = Path(root)
    summaries = {}
    rows = []
    execution = {}
    assert (root / "exit_code").read_text().strip() == "0", root
    for file in root.glob("logs/rank*-control/seed_*/summary.json"):
        v = json.loads(file.read_text())
        s = int(v["seed"])
        if seeds is None or s in seeds:
            summaries[str(s)] = {
                k: v.get(k) for k in ("success", "failure", "failed_stage", "workflow_retries")
            }
    for file in root.glob("logs/rank*-control/motion_measurement.npz"):
        with np.load(file) as z:
            for col, seed in enumerate(z["seed"]):
                seed = int(seed)
                if seeds is not None and seed not in seeds:
                    continue
                planned = read_planned_paths(root, seed)
                execution[str(seed)] = float(
                    ((z["stage"][:, col] != 7) & (z["stage"][:, col] != 8)).sum() * DT
                )
                for stage in (2, 14):
                    mask = z["active"][:, col] & (z["stage"][:, col] == stage)
                    for visit in np.unique(z["visit"][mask, col]):
                        take = mask & (z["visit"][:, col] == visit)
                        ref = z["reference"][take, col].astype(float)
                        actual = z["before"][take, col].astype(float)
                        cmd = z["command"][take, col].astype(float)
                        item = metrics(ref, actual, cmd, z["index"][take, col])
                        full_path = planned.get((stage, int(visit)))
                        if full_path is not None:
                            item.update(
                                planned_metrics(
                                    full_path,
                                    z["index"][take, col],
                                    ref,
                                    actual,
                                    terminal_actual=z["actual"][take, col][-1],
                                )
                            )
                        item["end_error_mm"] = float(
                            np.linalg.norm(z["actual"][take, col][-1] - ref[-1]) * 1000
                        )
                        item["governor_pause_s"] = (
                            float(z["reference_paused"][take, col].sum() * DT)
                            if "reference_paused" in z
                            else 0.0
                        )
                        item.update(
                            seed=seed,
                            stage=stage,
                            visit=int(visit),
                            duration_s=float(take.sum() * DT),
                            stage_duration_s=float(
                                ((z["stage"][:, col] == stage) & (z["visit"][:, col] == visit)).sum() * DT
                            ),
                            stalled=bool(z["stalled"][take, col][-1]),
                            exited=bool(z["next_stage"][take, col][-1] != stage),
                        )
                        rows.append(item)
    return dict(
        root=str(root),
        success=sum(bool(v["success"]) for v in summaries.values()),
        requested=len(summaries),
        summaries=summaries,
        measurements=rows,
        execution_time_s=execution,
    )


def read_planned_paths(root, seed):
    """Recover physical geometry, including unexecuted terminal waypoints.

    Insertion logs command and physical paths in that order; its final native
    trajectory is the independent physical path. Stage instance IDs distinguish
    retries while retaining the opening/motion plans in the same visit.
    """
    folder = root / "shards" / f"episode-seed{seed}" / "episodes" / "episode_000000"
    if not (folder / "planning.json").exists():
        return {}
    plans = json.loads((folder / "planning.json").read_text())
    instances = {2: [], 14: []}
    result = {}
    with np.load(folder / "arrays.npz") as arrays:
        for plan in plans:
            stage = {"MOVE_TO_GRASP": 2, "AXIAL_INSERT": 14}.get(plan["stage"])
            if stage is None:
                continue
            instance = plan["stage_instance_id"]
            if instance not in instances[stage]:
                instances[stage].append(instance)
            visit = instances[stage].index(instance) + 1
            for trajectory in plan["trajectories"]:
                if trajectory["label"] != "native_execution_reference" or not trajectory["accepted"]:
                    continue
                channel = trajectory["channels"]["ee_position_reference_m"]
                result[stage, visit] = arrays[channel["array"]].astype(float)
    return result


def planned_metrics(path, index, ref, actual, terminal_actual=None):
    """Compare against the complete original path and its unpaused clock."""
    clipped = np.minimum(index, len(path) - 1)
    # Basket tilt translates the whole upper reference. Remove the current
    # translation from observations before projecting onto its stored geometry.
    shift = ref - path[clipped]
    local_actual = actual - shift
    terminal = actual[-1] if terminal_actual is None else terminal_actual
    result = dict(
        planned_samples=len(path),
        path_completion_fraction=float(clipped[-1] / max(1, len(path) - 1)),
        goal_error_mm=float(np.linalg.norm(terminal - shift[-1] - path[-1]) * 1000),
        plan_index_overflow=bool((index >= len(path)).any()),
    )
    nominal = np.minimum(np.arange(len(actual)) + index[0], len(path) - 1)
    result["nominal_schedule_rmse_mm"] = float(
        np.sqrt(((local_actual - path[nominal]) ** 2).sum(-1).mean()) * 1000
    )
    projection = project(local_actual, path)
    if projection is None:
        return result
    _, projected_time, tangent, segment, fraction = projection
    delta = np.diff(path, axis=0)
    lengths = np.linalg.norm(delta, axis=-1)
    moving = np.flatnonzero(lengths > 1e-7)
    current_segment = moving[np.abs(clipped[:, None] - moving[None]).argmin(-1)]
    current_tangent = delta[current_segment] / lengths[current_segment, None]
    along = ((actual - ref) * current_tangent).sum(-1)
    normal = actual - ref - along[:, None] * current_tangent
    normal_norm = np.linalg.norm(normal, axis=-1)
    projected = path[segment] + fraction[:, None] * delta[segment]
    residual = local_actual - projected
    cross = residual - (residual * tangent).sum(-1, keepdims=True) * tangent
    cross_norm = np.linalg.norm(cross, axis=-1)
    result.update(
        planned_along_rmse_mm=float(np.sqrt((along**2).mean()) * 1000),
        planned_normal_rmse_mm=float(np.sqrt((normal_norm**2).mean()) * 1000),
        planned_normal_p95_mm=float(np.quantile(normal_norm, 0.95) * 1000),
        planned_along_abs_p95_mm=float(np.quantile(np.abs(along), 0.95) * 1000),
        planned_along_lag_mean_mm=float(-along.mean() * 1000),
        planned_cross_track_rmse_mm=float(np.sqrt((cross_norm**2).mean()) * 1000),
        planned_cross_track_p95_mm=float(np.quantile(cross_norm, 0.95) * 1000),
        planned_cross_track_max_mm=float(cross_norm.max() * 1000),
        planned_cross_track_over_5mm_fraction=float((cross_norm > 0.005).mean()),
        planned_cross_track_over_10mm_fraction=float((cross_norm > 0.010).mean()),
    )
    valid = np.linalg.norm(delta[segment], axis=-1) / DT > 0.005
    valid &= lengths[np.minimum(clipped, len(delta) - 1)] / DT > 0.005
    # A position repeated during a planner-owned dwell has no unique nominal
    # timestamp. Exclude projections onto its boundary rather than choosing the
    # first occurrence and counting the planned dwell as feedback latency.
    dwell_before = (segment > 0) & (lengths[np.maximum(segment - 1, 0)] <= 1e-7)
    dwell_after = (segment < len(delta) - 1) & (lengths[np.minimum(segment + 1, len(delta) - 1)] <= 1e-7)
    valid &= ~((fraction <= 1e-6) & dwell_before)
    valid &= ~((fraction >= 1 - 1e-6) & dwell_after)
    valid &= (projected_time > DT) & (projected_time < (len(path) - 2) * DT)
    delay = ((np.arange(len(actual)) + index[0]) * DT - projected_time)[valid] * 1000
    result["planned_nominal_delay_samples"] = int(valid.sum())
    result["planned_nominal_delay_median_ms"] = float(np.median(delay)) if len(delay) else None
    result["planned_nominal_delay_p95_ms"] = float(np.quantile(delay, 0.95)) if len(delay) else None
    low = ref[:, 2] < 0.30
    if low.any():
        result["low_frames_planned_normal_rmse_mm"] = float(np.sqrt((normal_norm[low]**2).mean()) * 1000)
        result["low_frames_planned_along_rmse_mm"] = float(np.sqrt((along[low]**2).mean()) * 1000)
        result["low_frames_planned_cross_track_rmse_mm"] = float(
            np.sqrt((cross_norm[low] ** 2).mean()) * 1000
        )
    return result


def compare(b, n):
    bm = {(r["seed"], r["stage"], r["visit"]): r for r in b["measurements"]}
    nm = {(r["seed"], r["stage"], r["visit"]): r for r in n["measurements"]}
    results = {}
    for stage in (2, 14):
        for group in ["all", "low"]:
            common = sorted(
                k
                for k in bm.keys() & nm.keys()
                if k[1:] == (stage, 1) and (group == "all" or (bm[k]["low"] and nm[k]["low"]))
            )
            keys = sorted(
                {
                    key
                    for k in common
                    for key, value in bm[k].items()
                    if isinstance(value, (float, int))
                    and not isinstance(value, bool)
                    and key not in ["seed", "stage", "visit", "ticks"]
                }
            )
            table = {}
            for key in keys:
                valid = [k for k in common if bm[k].get(key) is not None and nm[k].get(key) is not None]
                if valid:
                    table[key] = dict(
                        baseline=stats([bm[k][key] for k in valid]),
                        candidate=stats([nm[k][key] for k in valid]),
                        delta=stats([nm[k][key] - bm[k][key] for k in valid]),
                    )
            results[f"{stage}_{group}"] = dict(pairs=len(common), seeds=[k[0] for k in common], metrics=table)
    seeds = sorted(b["summaries"].keys() & n["summaries"].keys(), key=int)
    results["outcome"] = dict(
        n=len(seeds),
        baseline=sum(bool(b["summaries"][s]["success"]) for s in seeds),
        candidate=sum(bool(n["summaries"][s]["success"]) for s in seeds),
        regression=[
            int(s) for s in seeds if b["summaries"][s]["success"] and not n["summaries"][s]["success"]
        ],
        improvement=[
            int(s) for s in seeds if not b["summaries"][s]["success"] and n["summaries"][s]["success"]
        ],
    )
    common = [
        s
        for s in seeds
        if b["summaries"][s]["success"]
        and n["summaries"][s]["success"]
        and s in b["execution_time_s"]
        and s in n["execution_time_s"]
    ]
    results["common_success_time_s"] = {
        key: stats(values)
        for key, values in [
            ("baseline", [b["execution_time_s"][s] for s in common]),
            ("candidate", [n["execution_time_s"][s] for s in common]),
            ("delta", [n["execution_time_s"][s] - b["execution_time_s"][s] for s in common]),
        ]
    }
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--baseline", required=True)
    p.add_argument("--candidate", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--seeds", type=int, nargs="+")
    a = p.parse_args()
    b, n = read(a.baseline, a.seeds), read(a.candidate, a.seeds)
    c = compare(b, n)
    Path(a.output).write_text(json.dumps(dict(baseline=b, candidate=n, comparison=c), indent=2) + "\n")
    print(json.dumps(c, indent=2))
