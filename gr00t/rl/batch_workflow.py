"""Shared persistent GPU-rank process supervision for every collection task."""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from gr00t.rl.data_collection.cancellation import CollectionCancelled, shutdown_grace_s
from gr00t.rl.filesystem_lease import FileHeartbeat

_launch_heartbeat = FileHeartbeat()


class BatchRankError(RuntimeError):
    def __init__(self, message, exit_code):
        super().__init__(message)
        self.exit_code = 128 - exit_code if exit_code < 0 else exit_code


def bind_rank_parent_lifetime():
    """Managed Linux ranks cannot outlive a killed or crashed supervisor."""
    expected = os.environ.get("AUTO_OPEN_MANAGED_RANK_PARENT_PID")
    if not os.environ.get("AUTO_OPEN_LAUNCH_LEASE") and expected is None:
        return False
    if sys.platform != "linux":
        raise RuntimeError("Managed GPU rank lifetime binding requires Linux")
    import ctypes

    parent = os.getppid()
    libc = ctypes.CDLL(None, use_errno=True)
    # PR_SET_PDEATHSIG also covers uncatchable supervisor death, unlike traps.
    if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    if parent == 1 or os.getppid() != parent or (expected is not None and parent != int(expected)):
        os.kill(os.getpid(), signal.SIGKILL)
    return True


def check_launch_lease():
    lease = os.environ.get("AUTO_OPEN_LAUNCH_LEASE")
    if lease:
        path = Path(lease)
        if not path.is_file():
            raise InterruptedError(f"Collection batch launcher lease removed: {path}")
        try:
            age = _launch_heartbeat.age(path)
        except FileNotFoundError as error:
            raise InterruptedError(f"Collection batch launcher lease removed: {path}") from error
        # Large USD loads can delay the host heartbeat under memory/I/O pressure.
        # Explicit removal and parent-death binding still stop abandoned workers.
        if age > 120:
            raise InterruptedError(f"Collection batch launcher heartbeat expired: age={age:.1f}s lease={path}")


def aggregate_interrupted_shards(root, seeds, arguments, elapsed):
    """Reuse normal shard aggregation after workers finish their abort writes."""
    available = [seed for seed in seeds if (root / 'shards' / f'episode-seed{seed}' /
                                           'meta/acceptance_report.json').is_file()]
    if not available:
        return []
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument('--task_kind', default='door')
    for name in ('camera_mount_position_noise_m', 'camera_mount_rotation_noise_deg',
                 'camera_focal_scale_noise_fraction', 'camera_principal_point_noise_px',
                 'camera_distortion_noise_fraction'):
        parser.add_argument('--' + name, type=float, default=0.)
    options, _ = parser.parse_known_args(arguments)
    values = vars(options)
    task = values.pop('task_kind')
    from gr00t.rl.data_collection.dataset_review import aggregate_standard_shards
    aggregate_standard_shards(root, available, **values, collection_wall_time_s=int(elapsed),
                              task_name='auto_open' if task == 'door' else task)
    return available


def rank_command(entry, arguments, root, seeds):
    return [
        sys.executable,
        str(entry),
        *arguments,
        "--seed",
        str(seeds[0]),
        "--episode_seeds",
        *map(str, seeds),
        "--batched_envs",
        str(len(seeds)),
        "--output_dir",
        str(root),
    ]


def configure_output_paths(args):
    """Always collect both tasks under one dataset root, with separate rank logs."""
    from gr00t.rl.data_collection.output_layout import resolve_arguments_output
    root = Path(args.output_dir) if args.output_dir is not None else resolve_arguments_output(args)
    print(f'[workflow] dataset output: {root}', flush=True)
    args.dataset_dir = root / "shards"
    args.output_dir = root / "logs" / f"rank{int(os.environ.get('AUTO_OPEN_RANK', '0'))}-control"
    args.dataset_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    from gr00t.rl.startup_timing import get_startup_timing
    get_startup_timing().configure(args.output_dir / 'startup.pid{pid}.jsonl')


def replay_environment_limit(arguments, configured_limit):
    """Bound replay scene allocation as well as the camera sidecar pool."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--replay_source_dataset_dir")
    parser.add_argument("--replay_render_batch_size", type=int, default=8)
    options, _ = parser.parse_known_args(arguments)
    if options.replay_source_dataset_dir is None:
        return configured_limit
    if options.replay_render_batch_size < 1:
        raise ValueError("replay_render_batch_size must be positive")
    if configured_limit is not None and configured_limit < 1:
        raise ValueError("max_envs_per_rank must be positive")
    return min(configured_limit or options.replay_render_batch_size,
               options.replay_render_batch_size)


def replay_scene_groups(arguments, seeds):
    """Keep independent large VLNVerse room BVHs out of the same render wave."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument('--replay_source_dataset_dir', type=Path)
    options, _ = parser.parse_known_args(arguments)
    groups = {}
    if options.replay_source_dataset_dir is not None:
        for seed in seeds:
            path = options.replay_source_dataset_dir / 'shards' / f'episode-seed{seed}' / 'meta/simulation_provenance.json'
            if path.is_file():
                metadata = json.loads(path.read_text())
                record = metadata.get('episodes', {}).get('0', {}).get('vlnverse_doorway')
                if record is not None:
                    groups[seed] = record['scene_id']
    return groups


def run_rank_batches(
    root,
    seeds,
    gpu_ids,
    *,
    entry,
    arguments=(),
    check_launcher=None,
    require_summary=True,
    max_envs_per_rank=None,
    popen=subprocess.Popen,
    timeouts=None,
):
    from gr00t.rl.task_runtime import BatchIdentity
    from gr00t.rl.rank_health import RankHealth, RankTimeouts, process_snapshot, request_process_trace

    root = Path(root)
    seeds = tuple(seeds)
    timeouts = RankTimeouts.from_environment() if timeouts is None else timeouts
    is_replay = replay_environment_limit(arguments, None) is not None
    max_envs_per_rank = replay_environment_limit(arguments, max_envs_per_rank)
    assignments = BatchIdentity.partition(seeds, gpu_ids)
    if max_envs_per_rank is not None and max_envs_per_rank < 1:
        raise ValueError("max_envs_per_rank must be positive")
    scene_groups = replay_scene_groups(arguments, seeds) if is_replay else {}
    waves = []
    for _, rank_seeds in assignments:
        groups = {}
        for seed in rank_seeds:
            groups.setdefault(scene_groups.get(seed), []).append(seed)
        width = max_envs_per_rank or len(rank_seeds)
        waves.append([group[start:start + width] for group in groups.values()
                      for start in range(0, len(group), width)])
    (root / "logs").mkdir(parents=True, exist_ok=True)
    (root / "shards").mkdir(parents=True, exist_ok=True)
    (root / "rank_assignment.json").write_text(
        json.dumps(
            {
                "strategy": "contiguous",
                "requested_seeds": seeds,
                "ranks": [
                    {
                        "rank": rank,
                        "gpu": gpu,
                        "seeds": rank_seeds,
                        "simultaneous_environments": max(map(len, waves[rank]), default=0),
                        "waves": waves[rank],
                    }
                    for rank, (gpu, rank_seeds) in enumerate(assignments)
                ],
            },
            indent=2,
        )
        + "\n"
    )
    processes, previous = [], {}
    started = time.monotonic()
    interrupted = False
    wave_indices = [0] * len(assignments)
    console_offsets = [0] * len(assignments)
    console_tails = [""] * len(assignments)
    health = [None] * len(assignments)
    last_health_write = float("-inf")
    replay_backoffs = []

    def retry_replay_oom(rank, marker):
        current = wave_indices[rank]
        failed_seeds = waves[rank][current]
        if not is_replay or len(failed_seeds) <= 1:
            return False
        process = processes[rank]
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass
        finally:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
        # Keep the failed attempt, including any partial shards, outside the
        # publication inputs. Canonical source tables are never touched.
        archive = root / "logs" / "replay-oom" / f"attempt-{len(replay_backoffs) + 1}"
        archive.mkdir(parents=True)
        for path in [root / "logs" / f"rank{rank}.console.log",
                     root / "logs" / f"rank{rank}-control",
                     *(root / "shards" / f"episode-seed{seed}" for seed in failed_seeds)]:
            if path.exists():
                path.rename(archive / path.name)
        width = max(1, len(failed_seeds) // 2)
        affected_scene = scene_groups.get(failed_seeds[0])
        remaining = []
        for wave in waves[rank][current:]:
            if scene_groups.get(wave[0]) == affected_scene:
                remaining.extend(wave[start:start + width] for start in range(0, len(wave), width))
            else:
                remaining.append(wave)
        waves[rank][current:] = remaining
        event = dict(rank=rank, gpu=assignments[rank][0], marker=marker,
                     failed_seeds=failed_seeds, next_environment_limit=width,
                     scene_id=affected_scene, archive=str(archive), canonical_recomputed=False)
        replay_backoffs.append(event)
        manifest_path = root / "rank_assignment.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["ranks"][rank].update(waves=waves[rank],
                                     simultaneous_environments=max(map(len, remaining)))
        manifest["replay_memory_backoffs"] = replay_backoffs
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        console_offsets[rank] = 0
        previous.pop(rank, None)
        print(f"[workflow] replay OOM: rank={rank} retrying the affected scene "
              f"with at most {width} environments; archived {archive}", flush=True)
        processes[rank] = launch(rank)
        return True

    def record_fault(rank, details):
        if details.get('reason') == 'rank_stalled':
            details = dict(details, stack_trace=request_process_trace(processes[rank].pid))
            if details['stack_trace']['requested']:
                # Let faulthandler write its signal-safe trace before teardown.
                time.sleep(0.2)
        details = dict(details, rank=rank, gpu=assignments[rank][0],
                       pid=processes[rank].pid, wave=wave_indices[rank] + 1,
                       seeds=waves[rank][wave_indices[rank]], entire_batch_invalid=True,
                       process=process_snapshot(processes[rank].pid),
                       console_tail=console_tails[rank])
        (root / "logs" / f"rank{rank}.watchdog_error.json").write_text(
            json.dumps(details, indent=2) + "\n"
        )

    def launch(rank):
        gpu = assignments[rank][0]
        rank_seeds = waves[rank][wave_indices[rank]]
        if max_envs_per_rank is not None:
            output = root / "logs" / f"rank{rank}-control"
            output.mkdir(exist_ok=True)
            summary = output / "summary.json"
            if summary.exists():
                summary.rename(output / f"summary.wave{wave_indices[rank] - 1}.json")
            (output / "rank_wave.json").write_text(json.dumps(dict(
                wave=wave_indices[rank] + 1, total_waves=len(waves[rank]), seeds=rank_seeds
            )) + "\n")
            (output / "progress.txt").write_text(
                f"stage=RANK_STARTUP wave={wave_indices[rank] + 1}/{len(waves[rank])}\n"
            )
        command = rank_command(entry, arguments, root, rank_seeds)
        if os.environ.get('AUTO_OPEN_PERSISTENT_WORKER_ROOT'):
            command = [sys.executable, '-m', 'gr00t.rl.auto_open.persistent', 'client', '--', *command]
        health[rank] = RankHealth(root / "logs" / f"rank{rank}-control", time.monotonic(), timeouts)
        console_tails[rank] = ""
        mode = "a" if wave_indices[rank] else "w"
        with (root / "logs" / f"rank{rank}.console.log").open(mode) as log:
            process = popen(
                command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu),
                         AUTO_OPEN_MANAGED_RANK_PARENT_PID=str(os.getpid()),
                         AUTO_OPEN_RANK_STARTED_NS=str(time.time_ns()),
                         AUTO_OPEN_RANK_WAVE=str(wave_indices[rank]+1),
                         AUTO_OPEN_STARTUP_TIMING_FILE=str(root / 'logs' / f'rank{rank}.wave{wave_indices[rank]+1}.startup.pid{{pid}}.jsonl'),
                         AUTO_OPEN_RANK=str(rank)),
            )
        print(f"[workflow] rank={rank} gpu={gpu} pid={process.pid} "
              f"environments={len(rank_seeds)} wave={wave_indices[rank] + 1}/{len(waves[rank])}",
              flush=True)
        return process

    def stop(signum, frame):
        nonlocal interrupted
        interrupted = True

    saved = {
        sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
    }
    try:
        for rank in range(len(assignments)):
            processes.append(launch(rank))
        unfinished = set(range(len(processes)))
        while unfinished:
            if check_launcher is not None:
                check_launcher()
            check_launch_lease()
            if interrupted:
                raise InterruptedError("Collection batch launcher stopped")
            failures = []
            for rank in tuple(unfinished):
                status = processes[rank].poll()
                console = root / "logs" / f"rank{rank}.console.log"
                with console.open(errors="replace") as stream:
                    stream.seek(console_offsets[rank])
                    fresh = stream.read(256 * 1024)
                    console_offsets[rank] = stream.tell()
                chunk = console_tails[rank] + fresh
                console_tails[rank] = chunk[-8192:]
                fatal = next((marker for marker in (
                    "alloc_device_async: out of memory", "CUDA_ERROR_OUT_OF_MEMORY",
                    "CUDA out of memory", "CUDA error: out of memory",
                    "Warp CUDA error 2: out of memory",
                    "CUDA error: an illegal memory access", "CUDA error: illegal memory access",
                    "CUDA_ERROR_ILLEGAL_ADDRESS",
                ) if marker in chunk), None)
                if fatal is not None:
                    oom = "out of memory" in fatal.lower() or fatal == "CUDA_ERROR_OUT_OF_MEMORY"
                    if oom and retry_replay_oom(rank, fatal):
                        continue
                    record_fault(rank, {"reason": "fatal_gpu_error", "marker": fatal})
                    failures.append((f"rank={rank} gpu={assignments[rank][0]}: "
                                     f"fatal GPU error ({fatal}); see {console}", 1))
                    continue
                missing_geometry = any(marker in chunk for marker in (
                    "MeshCookingContext::postbuild: triangulation data request failed",
                    "Unable to create triangle mesh for:",
                ))
                if missing_geometry:
                    reason = (
                        f"rank={rank} gpu={assignments[rank][0]}: "
                        f"missing simulation collision mesh; see {console}"
                    )
                    (root / "simulation_integrity_error.json").write_text(json.dumps({
                        "rank": rank, "gpu": assignments[rank][0],
                        "error": reason, "entire_batch_invalid": True,
                    }, indent=2) + "\n")
                    failures.append((reason, 2))
                    continue
                if status is not None and len(fresh) == 256 * 1024:
                    # Drain every final log block before accepting a stopped rank.
                    continue
                progress = root / "logs" / f"rank{rank}-control/progress.txt"
                try:
                    text = progress.read_text()
                except FileNotFoundError:
                    # Reset/publication can replace the progress path between polls.
                    text = None
                if text is not None:
                    if previous.get(rank) != text:
                        print(
                            "".join(f"[rank{rank}] {line}\n" for line in text.splitlines()),
                            end="",
                            flush=True,
                        )
                        previous[rank] = text
                if status is None:
                    state = health[rank].observe(time.monotonic())
                    if state["timed_out"]:
                        record_fault(rank, dict(state, reason="rank_stalled"))
                        failures.append((f"rank={rank} gpu={assignments[rank][0]}: "
                                         f"{state['phase']} watchdog timeout "
                                         f"after {state['inactive_s']:.1f}s; see {console}", 124))
                    continue
                context = (
                    f"rank={rank} gpu={assignments[rank][0]} exit={status}; "
                    f"see {root / 'logs' / f'rank{rank}.console.log'}"
                )
                if status:
                    if status in (130, 143, -signal.SIGTERM, -signal.SIGINT, -signal.SIGHUP):
                        raise CollectionCancelled(context)
                    failures.append((context, status))
                    continue
                if (
                    require_summary
                    and not (root / "logs" / f"rank{rank}-control/summary.json").is_file()
                ):
                    failures.append((f"{context}: exited without a batch summary", 1))
                    continue
                for seed in waves[rank][wave_indices[rank]]:
                    report = root / "shards" / f"episode-seed{seed}/meta/acceptance_report.json"
                    if not report.is_file():
                        failures.append(
                            (f"{context}: seed={seed} has no finalized acceptance shard", 1)
                        )
                        break
                if failures:
                    continue
                if wave_indices[rank] + 1 < len(waves[rank]):
                    # A successful leader may still own renderer helper children.
                    for sig in (signal.SIGTERM, signal.SIGKILL):
                        try:
                            os.killpg(processes[rank].pid, sig)
                        except ProcessLookupError:
                            pass
                    wave_indices[rank] += 1
                    previous.pop(rank, None)
                    processes[rank] = launch(rank)
                else:
                    unfinished.remove(rank)
            if failures:
                raise BatchRankError("\n".join(message for message, _ in failures), failures[0][1])
            now = time.monotonic()
            if now - last_health_write >= 5:
                snapshot = {
                    "updated_unix_s": time.time(),
                    "ranks": {str(rank): dict(health[rank].observe(now),
                               pid=processes[rank].pid, gpu=assignments[rank][0],
                               wave=wave_indices[rank] + 1, finished=rank not in unfinished,
                               timed_out=False if rank not in unfinished else health[rank].observe(now)["timed_out"])
                              for rank in range(len(processes))},
                }
                temporary = root / "rank_health.json.tmp"
                temporary.write_text(json.dumps(snapshot, indent=2) + "\n")
                temporary.replace(root / "rank_health.json")
                last_health_write = now
            if unfinished:
                time.sleep(0.5)
        return time.monotonic() - started
    except InterruptedError as error:
        interrupted = True
        (root / 'interruption.json').write_text(json.dumps(dict(
            execution_status='aborted', termination_reason='manual_abort', source=str(error),
            requested_seeds=seeds, elapsed_s=time.monotonic()-started), indent=2)+'\n')
        raise CollectionCancelled(str(error)) from error
    except BaseException as error:
        (root / "runtime_error.json").write_text(
            json.dumps(
                {
                    "error": repr(error),
                    "requested_episodes": len(seeds),
                    "elapsed_s_before_abort": time.monotonic() - started,
                    "execution_model": "persistent_gpu_ranks_batched_environments",
                },
                indent=2,
            )
            + "\n"
        )
        raise
    finally:
        for process in processes:
            # A dead rank leader can still leave live children in its group.
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        deadline = time.monotonic() + (shutdown_grace_s()+20 if interrupted else 10)
        forced_rank_pids = []
        for process in processes:
            try:
                process.wait(timeout=max(0.1, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                forced_rank_pids.append(process.pid)
            finally:
                # wait() only observes the leader; surviving descendants may ignore TERM.
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
        try:
            if interrupted:
                available = aggregate_interrupted_shards(root, seeds, arguments, time.monotonic()-started)
                path = root / 'interruption.json'
                metadata = json.loads(path.read_text())
                metadata.update(finalized_seeds=available, unfinalized_seeds=[seed for seed in seeds if seed not in available],
                                forced_rank_pids=forced_rank_pids)
                path.write_text(json.dumps(metadata, indent=2)+'\n')
        finally:
            for sig, handler in saved.items():
                signal.signal(sig, handler)


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--root", type=Path, default=None,
                        help="Override dataset root; omitted uses shared manipulation output defaults.")
    parser.add_argument("--entry", type=Path, required=True)
    parser.add_argument("--gpu-ids", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--max-envs-per-rank", type=int)
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    arguments = args.arguments[1:] if args.arguments[:1] == ["--"] else args.arguments
    if args.root is None:
        # Read only identity options; do not import Isaac Sim in the supervisor.
        identity = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        identity.add_argument('--task_kind', default='door')
        identity.add_argument('--door_scene', default='doorman')
        identity.add_argument('--door_motion', default='push')
        identity.add_argument('--debug_trace', action='store_true')
        identity.add_argument('--dagger', action='store_true')
        identity.add_argument('--collection_camera_mode', default='none')
        identity.add_argument('--replay_source_dataset_dir', type=Path)
        options, _ = identity.parse_known_args(arguments)
        from gr00t.rl.data_collection.output_layout import resolve_arguments_output
        args.root = resolve_arguments_output(options, seeds=args.seeds, replay=args.replay)
    print(f'[workflow] dataset output: {args.root}', flush=True)
    try:
        run_rank_batches(
            args.root,
            args.seeds,
            [int(x) for x in args.gpu_ids.split(",")],
            entry=args.entry,
            arguments=arguments,
            require_summary=not args.replay,
            max_envs_per_rank=args.max_envs_per_rank,
        )
    except CollectionCancelled as error:
        print(f'[collection] manually aborted; partial shards preserved: {args.root}', flush=True)
        raise SystemExit(error.exit_code) from error
    except BatchRankError as error:
        print(error, file=sys.stderr, flush=True)
        raise SystemExit(error.exit_code) from error


if __name__ == "__main__":
    main()
