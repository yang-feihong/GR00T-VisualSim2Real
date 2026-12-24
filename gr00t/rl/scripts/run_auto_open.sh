#!/usr/bin/env bash
set -euo pipefail
if [[ "${AUTO_OPEN_QUEUE_WORKER:-0}" == 1 && -f "${AUTO_OPEN_QUEUE_ROOT:-/nonexistent}/next_workflow_launcher.json" ]]; then
    next_launcher="$(python3 "$(dirname "${BASH_SOURCE[0]}")/../workflow_handoff.py" "${AUTO_OPEN_QUEUE_ROOT}/next_workflow_launcher.json" "${BASH_SOURCE[0]}")"
    if [[ -n "${next_launcher}" ]]; then
        echo "[workflow] next-canonical code handoff: ${next_launcher}"
        exec bash "${next_launcher}" "$@"
    fi
fi
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
if [[ -z "${PYTORCH_ALLOC_CONF:-}" && -z "${PYTORCH_CUDA_ALLOC_CONF:-}" ]]; then
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
fi
export AUTO_OPEN_ENTRY_STARTED_NS="${AUTO_OPEN_ENTRY_STARTED_NS:-$(date +%s%N)}"
export AUTO_OPEN_STARTUP_TIMING="${AUTO_OPEN_STARTUP_TIMING:-1}"
export AUTO_OPEN_RENDER_DIAGNOSTICS="${AUTO_OPEN_RENDER_DIAGNOSTICS:-1}"
export COLLECTION_SHUTDOWN_GRACE_S="${COLLECTION_SHUTDOWN_GRACE_S:-300}"
if [[ ! "${COLLECTION_SHUTDOWN_GRACE_S}" =~ ^[1-9][0-9]*$ ]]; then
    echo 'COLLECTION_SHUTDOWN_GRACE_S must be a positive integer.' >&2
    exit 2
fi
if [[ "${AUTO_OPEN_STARTUP_TIMING}" != 0 && "${AUTO_OPEN_STARTUP_TIMING}" != 1 ]]; then
    echo 'AUTO_OPEN_STARTUP_TIMING must be 0 or 1.' >&2
    exit 2
fi

if [[ "${AUTO_OPEN_RENDER_DIAGNOSTICS}" != 0 && "${AUTO_OPEN_RENDER_DIAGNOSTICS}" != 1 ]]; then
    echo 'AUTO_OPEN_RENDER_DIAGNOSTICS must be 0 or 1.' >&2
    exit 2
fi

# Shared door/pick entry: canonical, debug, and official collection.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
ENTRY="${REPO_ROOT}/gr00t/rl/scripts/doorman_auto_open.py"

# On the host, supervise docker exec with a filesystem lease. If the caller is
# killed or disconnected, the heartbeat stops and the in-container watchdog
# terminates the complete workflow process tree.
if [[ ! -d /workspace/isaaclab ]]; then
    CONTAINER_NAME="${AUTO_OPEN_CONTAINER:-doorman_train}"
    LEASE_DIR="${REPO_ROOT}/datasets/auto_open/.launcher_leases"
    LEASE_ID="run-$$_$(date +%s%N)"
    HOST_LEASE="${LEASE_DIR}/${LEASE_ID}"
    CONTAINER_LEASE="/workspace/GR00T-VisualSim2Real/datasets/auto_open/.launcher_leases/${LEASE_ID}"
    mkdir -p "${LEASE_DIR}"
    : >"${HOST_LEASE}"
    HOST_OWNER_PID="$$"
    HOST_DOCKER_PID=""
    HEARTBEAT_PID=""
    host_cleanup() {
        trap - HUP INT TERM EXIT
        rm -f "${HOST_LEASE}"
        if [[ -n "${HEARTBEAT_PID}" ]]; then
            kill "${HEARTBEAT_PID}" 2>/dev/null || true
            wait "${HEARTBEAT_PID}" 2>/dev/null || true
        fi
        if [[ -n "${HOST_DOCKER_PID}" ]]; then
            kill "${HOST_DOCKER_PID}" 2>/dev/null || true
            wait "${HOST_DOCKER_PID}" 2>/dev/null || true
        fi
    }
    trap host_cleanup EXIT
    trap 'exit 130' HUP INT TERM
    (
        while kill -0 "${HOST_OWNER_PID}" 2>/dev/null; do
            touch "${HOST_LEASE}"
            sleep 2
        done
        rm -f "${HOST_LEASE}"
    ) &
    HEARTBEAT_PID="$!"
    docker_args=(exec -e "AUTO_OPEN_LAUNCH_LEASE=${CONTAINER_LEASE}")
    for name in DAGGER_ADMISSION_SECONDS DAGGER_MAX_MODEL_ENVS DAGGER_START_MODE DAGGER_EXPERT_MIN_SECONDS DAGGER_EXPERT_MAX_SECONDS DAGGER_MODEL_MIN_SECONDS DAGGER_KEEP_PROGRESS_DEG DAGGER_ADJUST_PROGRESS_DEG DAGGER_ENDPOINT DAGGER_MODE DAGGER_MODEL_SECONDS DAGGER_INSTRUCTION DAGGER_TIMEOUT_SECONDS DAGGER_IMAGE_HZ DAGGER_TARGET_REALTIME_FACTOR SEED_START SEED_END DEBUG_SEEDS EPISODE_SEEDS AUTO_OPEN_MODE DAGGER_ENABLED AUTO_OPEN_TASK AUTO_OPEN_ENTRY_STARTED_NS DOOR_MOTION GPU_IDS EE_RECORDING_MODE \
        STOP_AFTER_STAGE MAX_STEPS REPLAY_RENDER_BATCH_SIZE DAGGER_RENDER_BATCH_SIZE AUTO_OPEN_CONTINUOUS AUTO_OPEN_QUEUE_ROOT AUTO_OPEN_QUEUE_BATCH_SIZE AUTO_OPEN_QUEUE_WORKER \
        AUTO_OPEN_INIT_TIMEOUT_S AUTO_OPEN_PROGRESS_TIMEOUT_S AUTO_OPEN_CLEANUP_TIMEOUT_S AUTO_OPEN_STARTUP_TIMING AUTO_OPEN_RENDER_DIAGNOSTICS AUTO_OPEN_RENDER_DIAGNOSTIC_CAPTURES AUTO_OPEN_DEBUG_TRACE COLLECTION_RESOURCE_TRACE COLLECTION_SHUTDOWN_GRACE_S \
        DOOR_SCENE MANUAL_SCENE_USD DOORWAY_CATALOG DOORWAY_ID DOOR_SCENE_ID VLNVERSE_SCENES_ROOT \
        MAX_ENVS_PER_RANK PICK_EPISODE_MANIFEST PICK_OPERATION PICK_SEMANTIC_SAMPLING_CONFIG REUSE_CANONICAL_ROOT AUTO_OPEN_PERSISTENT_SCENE AUTO_OPEN_PERSISTENT_WORKER_ROOT AUTO_OPEN_PERSISTENT_IDLE_S AUTO_OPEN_FLOW_VALIDATION_ROOT \
        OPENBLAS_NUM_THREADS OMP_NUM_THREADS MKL_NUM_THREADS PYTORCH_ALLOC_CONF PYTORCH_CUDA_ALLOC_CONF COLLECTION_INSTANCE_IDS PICK_GEOMETRY_BACKEND USDC_USE_PREAD AUTO_OPEN_DERIVED_CACHE_ROOT AUTO_OPEN_PERSISTENT_DERIVED_CACHE BASKET_APPEARANCE_RANDOMIZATION ARM_COLOR_RANDOMIZATION; do
        if [[ -v "${name}" ]]; then
            docker_args+=(-e "${name}=${!name}")
        fi
    done
    docker_args+=("${CONTAINER_NAME}" bash "/workspace/GR00T-VisualSim2Real/gr00t/rl/scripts/run_auto_open.sh" "$@")
    docker "${docker_args[@]}" &
    HOST_DOCKER_PID="$!"
    status=0
    wait "${HOST_DOCKER_PID}" || status="$?"
    HOST_DOCKER_PID=""
    kill "${HEARTBEAT_PID}" 2>/dev/null || true
    wait "${HEARTBEAT_PID}" 2>/dev/null || true
    rm -f "${HOST_LEASE}"
    trap - HUP INT TERM EXIT
    exit "${status}"
fi

# The runtime container exports the primary checkout on PYTHONPATH.  Pin this
# launcher's own checkout first so an isolated worktree cannot mix modules
# from two source trees.
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
cd "${REPO_ROOT}"
AUTO_OPEN_TASK="${AUTO_OPEN_TASK:-door}"
if [[ "${1:-}" == --pick-tool ]]; then
    USD_LIB="/workspace/isaaclab/_isaac_sim/extscache/omni.usd.libs-1.0.1+69cbf6ad.lx64.r.cp311"
    export PYTHONPATH="${REPO_ROOT}/gr00t/rl/third_party/visual_wholebody_lowlevel:${USD_LIB}:${PYTHONPATH}"
    export LD_LIBRARY_PATH="${USD_LIB}/bin:${LD_LIBRARY_PATH:-}"
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
    exec /workspace/isaaclab/_isaac_sim/python.sh -m gr00t.rl.pick.entry "$@"
fi
GPU_IDS_CSV="${GPU_IDS:-0,1,2,3}"
REPLAY_RENDER_BATCH_SIZE="${REPLAY_RENDER_BATCH_SIZE:-8}"
DAGGER_RENDER_BATCH_SIZE="${DAGGER_RENDER_BATCH_SIZE:-${REPLAY_RENDER_BATCH_SIZE}}"
AUTO_OPEN_MODE="${AUTO_OPEN_MODE:-official}"
DAGGER_ENABLED="${DAGGER_ENABLED:-0}"
if [[ "${DAGGER_ENABLED}" != 0 && "${DAGGER_ENABLED}" != 1 ]]; then
    echo 'DAGGER_ENABLED must be 0 or 1.' >&2
    exit 2
fi
if [[ "${DAGGER_ENABLED}" == 1 && "${AUTO_OPEN_MODE}" != online && "${AUTO_OPEN_MODE}" != dagger ]]; then
    echo 'DAGGER_ENABLED=1 requires online or dagger mode.' >&2
    exit 2
fi
DOOR_MOTION="${DOOR_MOTION:-push}"
EE_RECORDING_MODE="${EE_RECORDING_MODE:-physical}"
if [[ "${EE_RECORDING_MODE}" != legacy && "${EE_RECORDING_MODE}" != physical ]]; then
    echo "EE_RECORDING_MODE must be legacy or physical." >&2
    exit 2
fi
if [[ "${AUTO_OPEN_TASK}" != door && "${AUTO_OPEN_TASK}" != pick_external && "${AUTO_OPEN_TASK}" != pick_basket && "${AUTO_OPEN_TASK}" != place_external ]]; then
    echo "AUTO_OPEN_TASK must be door, pick_external, pick_basket, or place_external." >&2
    exit 2
fi
if [[ "${AUTO_OPEN_TASK}" == place_external && "${PICK_OPERATION:-pick_only}" != place_only || "${AUTO_OPEN_TASK}" != place_external && "${PICK_OPERATION:-pick_only}" == place_only ]]; then
    echo "Use AUTO_OPEN_TASK=place_external with PICK_OPERATION=place_only." >&2
    exit 2
fi
if [[ "${AUTO_OPEN_TASK}" != door || "${DOOR_SCENE:-doorman}" != doorman ]]; then
    # Heterogeneous room layers can exceed Linux's per-process mmap count.
    export USDC_USE_PREAD="${USDC_USE_PREAD:-1}"
    echo "[workflow] USD asset I/O: USDC_USE_PREAD=${USDC_USE_PREAD}"
fi
# All manipulation tasks share the same allocation widths.
# Online allocates eight environments; canonical ranks default to 48 (96 on two GPUs).
if [[ "${AUTO_OPEN_MODE}" == online ]]; then
    MAX_ENVS_PER_RANK="${MAX_ENVS_PER_RANK:-8}"
else
    MAX_ENVS_PER_RANK="${MAX_ENVS_PER_RANK:-48}"
fi
FULL_TERMINAL_STAGE=PASS_THROUGH_DOORWAY
TASK_LABEL="${DOOR_MOTION}"
if [[ "${AUTO_OPEN_TASK}" != door ]]; then
    FULL_TERMINAL_STAGE=SUCCESS
    TASK_LABEL="${AUTO_OPEN_TASK}"
fi
if [[ "${AUTO_OPEN_TASK}" != door ]]; then
    if [[ "${PICK_OPERATION:-pick_only}" == pick_only ]]; then
        MAX_STEPS="${MAX_STEPS:-5000}"
    else
        MAX_STEPS="${MAX_STEPS:-10000}"
    fi
elif [[ "${DOOR_MOTION}" == pull ]]; then
    MAX_STEPS="${MAX_STEPS:-6000}"
else
    MAX_STEPS="${MAX_STEPS:-4000}"
fi
if [[ -z "${STOP_AFTER_STAGE:-}" ]]; then
    STOP_AFTER_STAGE="${FULL_TERMINAL_STAGE}"
fi
FORMAL_DATA_ROOT="$(python -m gr00t.rl.data_collection.output_layout --repository "${REPO_ROOT}" --task "${AUTO_OPEN_TASK}")"
RELEASE_STAMP="$(python -c 'from gr00t.rl.data_collection.output_layout import output_stamp; print(output_stamp())')"
# One shared definition owns task roots, phase directories and batch identity.
output_path() {
    python -m gr00t.rl.data_collection.output_layout --repository "${REPO_ROOT}" --task "${AUTO_OPEN_TASK}" \
        --phase "$1" --scene "${DOOR_SCENE:-doorman}" --motion "${DOOR_MOTION}" \
        --stamp "${RELEASE_STAMP}" --label "${2:-}" --seeds "${ALL_SEEDS[@]}"
}

source_fingerprint() {
    find \
        "${REPO_ROOT}/gr00t/rl/auto_open" \
        "${REPO_ROOT}/gr00t/rl/vlnverse_doors" \
        "${REPO_ROOT}/gr00t/rl/manual_doors" \
        "${REPO_ROOT}/gr00t/rl/config/vlnverse" \
        "${REPO_ROOT}/gr00t/rl/config/pick/object_position_rules.json" \
        "${REPO_ROOT}/gr00t/rl/envs/door/reset_sampling.py" \
        "${REPO_ROOT}/gr00t/rl/data/tasks/door/scenario_cfg/isaacsim.py" \
        "${REPO_ROOT}/gr00t/rl/task_runtime.py" \
        "${REPO_ROOT}/gr00t/rl/batch_workflow.py" \
        "${REPO_ROOT}/gr00t/rl/startup_timing.py" \
        "${REPO_ROOT}/gr00t/rl/apps" \
        "${REPO_ROOT}/gr00t/rl/simulator/isaacsim" \
        "${REPO_ROOT}/gr00t/rl/robot_control" \
        "${REPO_ROOT}/gr00t/rl/collection_queue.py" \
        "${REPO_ROOT}/gr00t/rl/collection_handoff.py" \
        "${REPO_ROOT}/gr00t/rl/rank_health.py" \
        "${REPO_ROOT}/gr00t/rl/scene" \
        "${REPO_ROOT}/gr00t/rl/pick" \
        "${REPO_ROOT}/gr00t/rl/data_collection" \
        "${REPO_ROOT}/gr00t/rl/isaac_utils/playground/env_rand/door.py" \
        "${REPO_ROOT}/gr00t/rl/scripts/doorman_auto_open.py" \
        "${REPO_ROOT}/gr00t/rl/scripts/run_auto_open.sh" \
        "${REPO_ROOT}/gr00t/rl/third_party/visual_wholebody_lowlevel/legged_gym/envs" \
        "${REPO_ROOT}/gr00t/rl/third_party/visual_wholebody_lowlevel/legged_gym/scripts" \
        "${REPO_ROOT}/gr00t/rl/third_party/visual_wholebody_lowlevel/legged_gym/utils" \
        -type f \( -name '*.py' -o -name '*.json' -o -name '*.sh' \) -print0 \
        | sort -z \
        | xargs -0 sha256sum \
        | sha256sum \
        | cut -d' ' -f1
}

if (( $# != 0 )); then
    echo "The fixed AutoOpen workflow accepts no command-line arguments." >&2
    exit 2
fi
if ! command -v python >/dev/null 2>&1 || [[ ! -d /workspace/isaaclab ]]; then
    echo "Run this launcher inside the doorman_train runtime container." >&2
    exit 2
fi
if [[ "${AUTO_OPEN_MODE}" == official && "${AUTO_OPEN_CONTINUOUS:-0}" == 1 \
      && "${AUTO_OPEN_QUEUE_WORKER:-0}" != 1 && -n "${SEED_START:-}" && -z "${SEED_END:-}" ]]; then
    # The allocator owns the unbounded range; each worker receives a finite one.
    SEED_END="${SEED_START}"
fi
if [[ -z "${SEED_START:-}" || -z "${SEED_END:-}" ]]; then
    echo "Set the inclusive SEED_START and SEED_END range." >&2
    exit 2
fi
if [[ ! "${SEED_START}" =~ ^[0-9]+$ || ! "${SEED_END}" =~ ^[0-9]+$ ]]; then
    echo "SEED_START and SEED_END must be non-negative integers." >&2
    exit 2
fi
if (( SEED_END < SEED_START )); then
    echo "SEED_END must be greater than or equal to SEED_START." >&2
    exit 2
fi
if [[ ! "${MAX_STEPS}" =~ ^[1-9][0-9]*$ ]]; then
    echo "MAX_STEPS must be a positive integer." >&2
    exit 2
fi
if [[ ! "${REPLAY_RENDER_BATCH_SIZE}" =~ ^[1-9][0-9]*$ ]]; then
    echo "REPLAY_RENDER_BATCH_SIZE must be a positive integer." >&2
    exit 2
fi
if [[ ! "${DAGGER_RENDER_BATCH_SIZE}" =~ ^[1-9][0-9]*$ ]]; then
    echo "DAGGER_RENDER_BATCH_SIZE must be a positive integer." >&2
    exit 2
fi
if [[ "${AUTO_OPEN_MODE}" != official && "${AUTO_OPEN_MODE}" != canonical && "${AUTO_OPEN_MODE}" != flow_validation \
      && "${AUTO_OPEN_MODE}" != debug && "${AUTO_OPEN_MODE}" != dagger && "${AUTO_OPEN_MODE}" != online ]]; then
    echo "AUTO_OPEN_MODE must be official, canonical, debug, dagger, online, or flow_validation." >&2
    exit 2
fi
if [[ "${DOOR_MOTION}" != push && "${DOOR_MOTION}" != pull ]]; then
    echo "DOOR_MOTION must be push or pull." >&2
    exit 2
fi
if [[ "${AUTO_OPEN_TASK}" == door && "${STOP_AFTER_STAGE}" != GRASP_HANDLE && "${STOP_AFTER_STAGE}" != APPROACH_HANDLE && "${STOP_AFTER_STAGE}" != PASS_THROUGH_DOORWAY && "${STOP_AFTER_STAGE}" != STOW_ARM_AND_CLOSE_GRIPPER \
      && "${STOP_AFTER_STAGE}" != MOVE_TO_GAP_STATION && "${STOP_AFTER_STAGE}" != INSERT_INTO_DOOR_GAP \
      && "${STOP_AFTER_STAGE}" != PRY_DOOR_OPEN && "${STOP_AFTER_STAGE}" != FOLLOW_WALL_TO_PANEL ]]; then
    echo "STOP_AFTER_STAGE must be APPROACH_HANDLE, GRASP_HANDLE, PASS_THROUGH_DOORWAY, STOW_ARM_AND_CLOSE_GRIPPER, MOVE_TO_GAP_STATION, INSERT_INTO_DOOR_GAP, PRY_DOOR_OPEN, or FOLLOW_WALL_TO_PANEL." >&2
    exit 2
fi
if [[ "${AUTO_OPEN_TASK}" != door && "${STOP_AFTER_STAGE}" != SUCCESS ]]; then
    if [[ "${AUTO_OPEN_MODE}" != debug || "${STOP_AFTER_STAGE}" != MOVE_TO_GRASP && "${STOP_AFTER_STAGE}" != GRASP_OBJECT ]]; then
        echo "Pick requires SUCCESS, or debug-only MOVE_TO_GRASP / GRASP_OBJECT." >&2
        exit 2
    fi
fi
if [[ "${DOOR_MOTION}" == push && ( "${STOP_AFTER_STAGE}" == MOVE_TO_GAP_STATION \
      || "${STOP_AFTER_STAGE}" == INSERT_INTO_DOOR_GAP \
      || "${STOP_AFTER_STAGE}" == PRY_DOOR_OPEN \
      || "${STOP_AFTER_STAGE}" == FOLLOW_WALL_TO_PANEL ) ]]; then
    echo "Gap-station, gap-insertion, prying, and wall-following terminal stages require DOOR_MOTION=pull." >&2
    exit 2
fi
if [[ "${AUTO_OPEN_MODE}" == official && "${STOP_AFTER_STAGE}" != "${FULL_TERMINAL_STAGE}" ]]; then
    echo "Partial workflows cannot be published as official datasets; use canonical or debug." >&2
    exit 2
fi
if [[ "${DOOR_MOTION}" == push ]]; then
    DOOR_OPEN_IO=in
else
    DOOR_OPEN_IO=out
fi

IFS=',' read -r -a GPU_IDS_ARRAY <<< "${GPU_IDS_CSV}"
if (( ${#GPU_IDS_ARRAY[@]} < 1 )); then
    echo "GPU_IDS must contain at least one physical GPU." >&2
    exit 2
fi
for gpu_id in "${GPU_IDS_ARRAY[@]}"; do
    if [[ ! "${gpu_id}" =~ ^[0-9]+$ ]]; then
        echo "GPU_IDS must contain comma-separated non-negative integers." >&2
        exit 2
    fi
done

if [[ "${AUTO_OPEN_MODE}" == official && "${AUTO_OPEN_QUEUE_WORKER:-0}" != 1 ]]; then
    if [[ -n "${REUSE_CANONICAL_ROOT:-}" ]]; then
        echo 'REUSE_CANONICAL_ROOT belongs to one GPU workflow; set AUTO_OPEN_QUEUE_WORKER=1 for recovery.' >&2
        exit 2
    fi
    queue_root="${AUTO_OPEN_QUEUE_ROOT:-${FORMAL_DATA_ROOT}/queues/${TASK_LABEL}_${range_tag:-seeds${SEED_START}-${SEED_END}}_${RELEASE_STAMP}_$$}"
    queue_args=(manager --root "${queue_root}" --task "${AUTO_OPEN_TASK}" \
        --start "${SEED_START}" --gpus "${GPU_IDS_CSV}" \
        --batch-size "${AUTO_OPEN_QUEUE_BATCH_SIZE:-48}" --launcher "${REPO_ROOT}/gr00t/rl/scripts/run_auto_open.sh")
    if [[ "${AUTO_OPEN_CONTINUOUS:-0}" != 1 ]]; then queue_args+=(--end "${SEED_END}"); fi
    exec python -m gr00t.rl.collection_queue "${queue_args[@]}"
fi

declare -a ALL_SEEDS=()
range_tag="seeds${SEED_START}-${SEED_END}"
if [[ -n "${EPISODE_SEEDS:-}" ]]; then
    if [[ -n "${DEBUG_SEEDS:-}" || ! "${EPISODE_SEEDS}" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
        echo "EPISODE_SEEDS must be comma-separated non-negative integers and cannot combine with DEBUG_SEEDS." >&2
        exit 2
    fi
    IFS=',' read -r -a ALL_SEEDS <<< "${EPISODE_SEEDS}"
    declare -A seen_episode_seeds=()
    for seed in "${ALL_SEEDS[@]}"; do
        seed=$((10#${seed}))
        if (( seed < SEED_START || seed > SEED_END )) || [[ -v "seen_episode_seeds[${seed}]" ]]; then
            echo "EPISODE_SEEDS must be unique and within SEED_START..SEED_END." >&2
            exit 2
        fi
        seen_episode_seeds[${seed}]=1
    done
    range_tag+="_selected${#ALL_SEEDS[@]}"
elif [[ -n "${DEBUG_SEEDS:-}" ]]; then
    if [[ "${AUTO_OPEN_MODE}" != debug || ! "${DEBUG_SEEDS}" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
        echo "DEBUG_SEEDS requires debug mode and comma-separated non-negative integers." >&2
        exit 2
    fi
    IFS=',' read -r -a ALL_SEEDS <<< "${DEBUG_SEEDS}"
    declare -A seen_debug_seeds=()
    for seed in "${ALL_SEEDS[@]}"; do
        seed=$((10#${seed}))
        if (( seed < SEED_START || seed > SEED_END )) || [[ -v "seen_debug_seeds[${seed}]" ]]; then
            echo "DEBUG_SEEDS must be unique and within SEED_START..SEED_END." >&2
            exit 2
        fi
        seen_debug_seeds[${seed}]=1
    done
    range_tag+="_selected${#ALL_SEEDS[@]}"
else
    for ((seed=SEED_START; seed<=SEED_END; seed++)); do
        ALL_SEEDS+=("${seed}")
    done
fi
if [[ ( "${AUTO_OPEN_MODE}" == dagger || "${DAGGER_ENABLED:-0}" == 1 ) && ( "${AUTO_OPEN_TASK}" != door || "${DOOR_MOTION}" != push ) ]]; then
    echo "DAgger currently supports push-door collection only." >&2
    exit 2
fi
if [[ "${AUTO_OPEN_STARTUP_TIMING}" == 1 ]]; then export AUTO_OPEN_FINGERPRINT_STARTED_NS="$(date +%s%N)"; fi
SOURCE_FINGERPRINT="$(source_fingerprint)"
export AUTO_OPEN_SOURCE_FINGERPRINT="${SOURCE_FINGERPRINT}"
if [[ "${DOOR_SCENE:-doorman}" == manual && "${AUTO_OPEN_PERSISTENT_SCENE:-1}" == 1 ]]; then
    export AUTO_OPEN_PERSISTENT_WORKER_ROOT="${AUTO_OPEN_PERSISTENT_WORKER_ROOT:-${AUTO_OPEN_DERIVED_CACHE_ROOT:-/tmp/gr00t-derived}/manual_workers}"
    # A resident worker may outlive this finite launcher. Its derived assets
    # must remain available until the worker exits.
    export AUTO_OPEN_PERSISTENT_DERIVED_CACHE=1
fi
if [[ "${AUTO_OPEN_STARTUP_TIMING}" == 1 ]]; then export AUTO_OPEN_FINGERPRINT_FINISHED_NS="$(date +%s%N)"; fi
mkdir -p "${FORMAL_DATA_ROOT}/canonical" "${FORMAL_DATA_ROOT}/debug" \
    "${FORMAL_DATA_ROOT}/releases" "${FORMAL_DATA_ROOT}/work"

export AUTO_OPEN_FIXED_ENTRY=run_auto_open.sh
declare -a ACTIVE_PIDS=()
ACTIVE_MONITOR_PID=""
LEASE_WATCHDOG_PID=""
BATCH_DERIVED_CACHE_DIR=""
source "${REPO_ROOT}/gr00t/rl/scripts/batch_derived_cache.sh"
cleanup() {
    local pid deadline any_alive
    trap '' HUP INT PIPE TERM
    trap - EXIT
    if [[ -n "${LEASE_WATCHDOG_PID}" ]]; then
        kill "${LEASE_WATCHDOG_PID}" 2>/dev/null || true
        wait "${LEASE_WATCHDOG_PID}" 2>/dev/null || true
        LEASE_WATCHDOG_PID=""
    fi
    if [[ -n "${ACTIVE_MONITOR_PID}" ]]; then
        kill "${ACTIVE_MONITOR_PID}" 2>/dev/null || true
        wait "${ACTIVE_MONITOR_PID}" 2>/dev/null || true
        ACTIVE_MONITOR_PID=""
    fi
    for pid in "${ACTIVE_PIDS[@]:-}"; do
        kill -TERM -- "-${pid}" 2>/dev/null || kill -TERM "${pid}" 2>/dev/null || true
    done
    # Let the rank/client drain the existing terminal publication queue first.
    deadline=$((SECONDS + COLLECTION_SHUTDOWN_GRACE_S + 40))
    while (( SECONDS < deadline )); do
        any_alive=false
        for pid in "${ACTIVE_PIDS[@]:-}"; do
            if kill -0 "${pid}" 2>/dev/null || kill -0 -- "-${pid}" 2>/dev/null; then
                any_alive=true
                break
            fi
        done
        [[ "${any_alive}" == false ]] && break
        sleep 0.1
    done
    for pid in "${ACTIVE_PIDS[@]:-}"; do
        kill -KILL -- "-${pid}" 2>/dev/null || kill -KILL "${pid}" 2>/dev/null || true
        wait "${pid}" 2>/dev/null || true
    done
    ACTIVE_PIDS=()
    remove_batch_derived_cache
}
trap cleanup EXIT
trap 'exit 130' HUP INT PIPE TERM

create_batch_derived_cache "${AUTO_OPEN_DERIVED_CACHE_ROOT:-${REPO_ROOT}/datasets/auto_open/.cache/derived_data}"

if [[ -n "${AUTO_OPEN_LAUNCH_LEASE:-}" ]]; then
    LAUNCHER_PID="$$"
    (
        while kill -0 "${LAUNCHER_PID}" 2>/dev/null; do
            if [[ ! -e "${AUTO_OPEN_LAUNCH_LEASE}" ]]; then
                kill -TERM "${LAUNCHER_PID}" 2>/dev/null || true
                exit 0
            fi
            now="$(date +%s)"
            modified="$(stat -c %Y "${AUTO_OPEN_LAUNCH_LEASE}" 2>/dev/null || echo 0)"
            if (( now - modified > 120 )); then
                echo "[workflow] launcher heartbeat expired: age=$((now - modified))s lease=${AUTO_OPEN_LAUNCH_LEASE}" >&2
                kill -TERM "${LAUNCHER_PID}" 2>/dev/null || true
                exit 0
            fi
            sleep 2
        done
    ) &
    LEASE_WATCHDOG_PID="$!"
fi

run_phase() {
    local dataset_root="$1"
    local camera_mode="$2"
    local replay_source="$3"
    local seed_array_name="$4"
    local -n phase_seeds="${seed_array_name}"
    local phase_start rank_count rank gpu_id offset failures elapsed seeds_csv
    local rank_status phase_status report_path
    local dagger_default_model_envs=0
    local -a common_args collection_args rank_seeds

    if [[ -e "${dataset_root}" ]]; then
        echo "Refusing to overwrite phase output: ${dataset_root}" >&2
        return 2
    fi
    mkdir -p "${dataset_root}/shards" "${dataset_root}/logs"
    common_args=(
        --headless
        --device cuda:0
        --max_steps "${MAX_STEPS}"
        --collection_camera_mode "${camera_mode}"
        --collection_instance_ids "${COLLECTION_INSTANCE_IDS:-off}"
        --basket_appearance_randomization "${BASKET_APPEARANCE_RANDOMIZATION:-on}"
        --arm_color_randomization "${ARM_COLOR_RANDOMIZATION:-on}"
        --ee_recording_mode "${EE_RECORDING_MODE}"
        --task_kind "${AUTO_OPEN_TASK}"
        --doorman_door_open_io "${DOOR_OPEN_IO}"
        --door_scene "${DOOR_SCENE:-doorman}"
        --door_motion "${DOOR_MOTION}"
        --pick_geometry_backend "${PICK_GEOMETRY_BACKEND:-native}"
        --pick_operation "${PICK_OPERATION:-pick_only}"
    )
    if [[ -n "${PICK_SEMANTIC_SAMPLING_CONFIG:-}" ]]; then
        common_args+=(--pick_semantic_sampling_config "${PICK_SEMANTIC_SAMPLING_CONFIG}")
    fi
    if [[ ( "${AUTO_OPEN_MODE}" == dagger || "${DAGGER_ENABLED:-0}" == 1 ) && -z "${replay_source}" ]]; then
        common_args+=(
            --dagger
            --dagger_endpoint "${DAGGER_ENDPOINT:-tcp://172.23.63.45:54322}"
            --dagger_mode "${DAGGER_MODE:-SYNC}"
            --dagger_admission_seconds "${DAGGER_ADMISSION_SECONDS:-0.5}"
            --dagger_max_model_envs "${DAGGER_MAX_MODEL_ENVS:-${dagger_default_model_envs}}"
            --dagger_model_seconds "${DAGGER_MODEL_SECONDS:-10}"
            --dagger_start_mode "${DAGGER_START_MODE:-random}"
            --dagger_expert_min_seconds "${DAGGER_EXPERT_MIN_SECONDS:-0}"
            --dagger_expert_max_seconds "${DAGGER_EXPERT_MAX_SECONDS:-3}"
            --dagger_keep_progress_deg "${DAGGER_KEEP_PROGRESS_DEG:-5}"
            --dagger_adjust_progress_deg "${DAGGER_ADJUST_PROGRESS_DEG:-15}"
            --dagger_instruction "${DAGGER_INSTRUCTION:-}"
            --dagger_timeout_seconds "${DAGGER_TIMEOUT_SECONDS:-30}"
            --dagger_image_hz "${DAGGER_IMAGE_HZ:-4}"
            --dagger_target_realtime_factor "${DAGGER_TARGET_REALTIME_FACTOR:-1}"
        )
        if [[ -n "${DAGGER_MODEL_MIN_SECONDS:-}" ]]; then
            common_args+=(--dagger_model_min_seconds "${DAGGER_MODEL_MIN_SECONDS}")
        fi
    fi
    if [[ "${DOOR_SCENE:-doorman}" == vlnverse ]]; then
        [[ -n "${DOORWAY_CATALOG:-}" ]] && common_args+=(--doorway_catalog "${DOORWAY_CATALOG}")
        [[ -n "${DOORWAY_ID:-}" ]] && common_args+=(--doorway_id "${DOORWAY_ID}")
        [[ -n "${DOOR_SCENE_ID:-}" ]] && common_args+=(--door_scene_id "${DOOR_SCENE_ID}")
    fi
    if [[ "${DOOR_SCENE:-doorman}" == manual && -n "${MANUAL_SCENE_USD:-}" ]]; then
        common_args+=(--manual_scene_usd "${MANUAL_SCENE_USD}")
    fi
    common_args+=(--terminal_stage "${STOP_AFTER_STAGE}")
    if [[ "${AUTO_OPEN_MODE}" == flow_validation ]]; then
        common_args+=(--workflow_validation)
    fi
    if [[ "${AUTO_OPEN_TASK}" != door && -n "${PICK_EPISODE_MANIFEST:-}" ]]; then
        common_args+=(--pick_episode_manifest "${PICK_EPISODE_MANIFEST}")
    fi
    if [[ "${AUTO_OPEN_MODE}" == debug || "${AUTO_OPEN_DEBUG_TRACE:-0}" == 1 ]]; then
        common_args+=(--debug_trace)
    fi
    collection_args=(
        --camera_mount_position_noise_m 0.005
        --camera_mount_rotation_noise_deg 3.0
        --camera_focal_scale_noise_fraction 0.02
        --camera_principal_point_noise_px 1.0
        --camera_distortion_noise_fraction 0.0
    )
    if [[ "${camera_mode}" == none ]]; then
        # DAgger canonical keeps inference cameras, but records no videos.
        if [[ "${AUTO_OPEN_MODE}" == dagger || "${DAGGER_ENABLED:-0}" == 1 ]]; then
            collection_args+=(--replay_render_batch_size "${DAGGER_RENDER_BATCH_SIZE}")
        else
            collection_args=(--disable_rgb_cameras)
        fi
    else
        if [[ "${camera_mode}" == dual && -n "${replay_source}" ]]; then
            collection_args+=(
                --replay_source_dataset_dir "${replay_source}"
                --replay_render_batch_size "${REPLAY_RENDER_BATCH_SIZE}"
            )
        fi
    fi

    phase_start="$(date +%s)"
    local -a supervisor_args=()
    if [[ -n "${MAX_ENVS_PER_RANK:-}" ]]; then
        supervisor_args+=(--max-envs-per-rank "${MAX_ENVS_PER_RANK}")
    fi
    if [[ "${camera_mode}" == dual && -n "${replay_source}" ]]; then supervisor_args+=(--replay); fi
    if [[ "${camera_mode}" == dual && -n "${replay_source}" && "${AUTO_OPEN_TASK}" != door ]]; then
        supervisor_args+=(--max-envs-per-rank "${REPLAY_RENDER_BATCH_SIZE}")
    fi
    # Cold RTX room/MDL initialization can exceed the physics-only allowance.
    # These are process startup limits, independent of controller stage budgets.
    local initialization_timeout="${AUTO_OPEN_INIT_TIMEOUT_S:-1800}"
    if [[ "${camera_mode}" != none ]]; then
        initialization_timeout="${AUTO_OPEN_INIT_TIMEOUT_S:-3600}"
    fi
    if [[ "${AUTO_OPEN_STARTUP_TIMING}" == 1 ]]; then export AUTO_OPEN_SUPERVISOR_STARTED_NS="$(date +%s%N)"; fi
    AUTO_OPEN_INIT_TIMEOUT_S="${initialization_timeout}" setsid --wait python -m gr00t.rl.batch_workflow \
        --root "${dataset_root}" --entry "${ENTRY}" \
        --gpu-ids "${GPU_IDS_CSV}" --seeds "${phase_seeds[@]}" \
        "${supervisor_args[@]}" -- "${common_args[@]}" "${collection_args[@]}" &
    ACTIVE_PIDS=("$!")
    phase_status=0
    wait "${ACTIVE_PIDS[0]}" || phase_status="$?"
    ACTIVE_PIDS=()
    if (( phase_status != 0 )); then
        if (( phase_status == 130 || phase_status == 143 )); then
            echo "[workflow] manually aborted; saved data retained: ${dataset_root}; see interruption.json for publication status" >&2
            return "${phase_status}"
        fi
        echo "Collection ${camera_mode} phase failed; aggregation was skipped." >&2
        return "${phase_status}"
    fi

    seeds_csv="$(IFS=,; echo "${phase_seeds[*]}")"
    elapsed=$(( $(date +%s) - phase_start ))
    PHASE_OUTPUT_ROOT="${dataset_root}" PHASE_SEEDS_CSV="${seeds_csv}" \
    PHASE_CAMERAS="${camera_mode}" PHASE_TASK="${AUTO_OPEN_TASK}" \
    COLLECTION_WALL_TIME_S="${elapsed}" python - <<'PY' || return "$?"
import os
from pathlib import Path
from gr00t.rl.data_collection.dataset_review import aggregate_standard_shards

mode = os.environ["PHASE_CAMERAS"]
enabled = mode != "none"
aggregate_standard_shards(
    Path(os.environ["PHASE_OUTPUT_ROOT"]),
    [int(value) for value in os.environ["PHASE_SEEDS_CSV"].split(",")],
    camera_mount_position_noise_m=0.005 if enabled else 0.0,
    camera_mount_rotation_noise_deg=3.0 if enabled else 0.0,
    camera_focal_scale_noise_fraction=0.02 if enabled else 0.0,
    camera_principal_point_noise_px=1.0 if enabled else 0.0,
    camera_distortion_noise_fraction=0.0 if enabled else 0.0,
    collection_wall_time_s=int(os.environ["COLLECTION_WALL_TIME_S"]),
    task_name="auto_open" if os.environ["PHASE_TASK"] == "door" else os.environ["PHASE_TASK"],
)
PY
    echo "AutoOpen ${camera_mode} phase completed: ${dataset_root}/manifest.json"
}

if [[ "${AUTO_OPEN_MODE}" == flow_validation ]]; then
    [[ "${DOOR_SCENE:-}" == manual && "${AUTO_OPEN_TASK}" == door && "${MAX_STEPS}" == 1 ]] || {
        echo 'flow_validation requires manual Door232, task door, MAX_STEPS=1' >&2; exit 2;
    }
    validation_root="${AUTO_OPEN_FLOW_VALIDATION_ROOT:-$(output_path work flow_validation)}"
    [[ ! -e "${validation_root}" ]] || { echo 'Refusing to overwrite validation root' >&2; exit 2; }
    case "${validation_root}/" in "${FORMAL_DATA_ROOT}/canonical/"*|"${FORMAL_DATA_ROOT}/releases/"*)
        echo 'Flow validation cannot write into canonical or releases' >&2; exit 2;; esac
    run_phase "${validation_root}/canonical" none "" ALL_SEEDS
    run_phase "${validation_root}/replay" dual "${validation_root}/canonical" ALL_SEEDS
    echo "[workflow] one-step canonical/replay validation complete, not training data: ${validation_root}"
    exit 0
fi

if [[ "${AUTO_OPEN_MODE}" == online ]]; then
    online_root="$(output_path work online)"
    run_phase "${online_root}" dual "" ALL_SEEDS
    echo "[workflow] online dataset completed: ${online_root}"
    exit 0
fi

if [[ "${AUTO_OPEN_MODE}" == debug ]]; then
    debug_work_root="$(output_path work debug)"
    debug_pending_root="${debug_work_root}/six_camera.pending"
    mkdir -p "${debug_work_root}"
    echo "[workflow] debug: six-camera collection (${#ALL_SEEDS[@]} seeds)"
    run_phase "${debug_pending_root}" six "" ALL_SEEDS
    debug_result_count="$(SOURCE_FINGERPRINT="${SOURCE_FINGERPRINT}" \
        SEED_START="${SEED_START}" SEED_END="${SEED_END}" \
        DEBUG_SEEDS="${DEBUG_SEEDS:-}" REQUESTED_DEBUG_EPISODES="${#ALL_SEEDS[@]}" \
        STOP_AFTER_STAGE="${STOP_AFTER_STAGE}" DOOR_MOTION="${DOOR_MOTION}" \
        AUTO_OPEN_TASK="${AUTO_OPEN_TASK}" FULL_TERMINAL_STAGE="${FULL_TERMINAL_STAGE}" \
        python - "${debug_pending_root}" <<'PY'
import json
import os
import sys
from pathlib import Path

root = Path(sys.argv[1])
report_path = root / "acceptance_report.json"
report = json.loads(report_path.read_text(encoding="utf-8"))
strict_accepted = sorted(
    int(row["seed"])
    for row in report["episodes"]
    if bool(row.get("accepted"))
)
if len(strict_accepted) != int(report.get("accepted_episodes", -1)):
    raise SystemExit("debug accepted seed extraction disagrees with aggregate report")
terminal_stage = os.environ["STOP_AFTER_STAGE"]
if terminal_stage == os.environ["FULL_TERMINAL_STAGE"]:
    completed = strict_accepted
    result_label = "strict_acceptance"
    seed_file = "accepted_seeds.txt"
else:
    from gr00t.rl.data_collection.prefix_completion import requested_terminal_completion
    prefix = requested_terminal_completion(root, terminal_stage,
        [row['seed'] for row in report['episodes']])
    requested = int(os.environ["REQUESTED_DEBUG_EPISODES"])
    if prefix['episodes'] != requested:
        raise SystemExit(
            f"partial debug result count {prefix['episodes']} differs from requested {requested}"
        )
    completed = prefix['completed_terminal_seeds']
    result_label = "requested_terminal_completion"
    seed_file = "completed_terminal_seeds.txt"
(root / seed_file).write_text(
    "".join(f"{seed}\n" for seed in completed), encoding="utf-8"
)
(root / "workflow.json").write_text(
    json.dumps(
        {
            "workflow": "auto_open_debug_six_camera_v1",
            "ee_recording_mode": report.get("ee_recording_mode", "legacy"),
            "seed_range": {
                "start": int(os.environ["SEED_START"]),
                "end": int(os.environ["SEED_END"]),
                "inclusive": True,
            },
            "source_fingerprint_sha256": os.environ["SOURCE_FINGERPRINT"],
            "selected_seeds": (
                [int(value) for value in os.environ["DEBUG_SEEDS"].split(",")]
                if os.environ["DEBUG_SEEDS"] else None
            ),
            "requested_episodes": int(report["total_episodes"]),
            "door_motion": os.environ["DOOR_MOTION"],
            "task_kind": os.environ["AUTO_OPEN_TASK"],
            "requested_terminal_stage": terminal_stage,
            "result_label": result_label,
            "completed_requested_terminal": len(completed),
            "strict_full_workflow_accepted_episodes": len(strict_accepted),
            "camera_mode": "six",
        },
        indent=2,
    )
    + "\n",
    encoding="utf-8",
)
print(len(completed))
PY
)"
    if [[ "${STOP_AFTER_STAGE}" == "${FULL_TERMINAL_STAGE}" ]]; then
        debug_result_tag="episodes${debug_result_count}"
    else
        debug_result_tag="terminal_${STOP_AFTER_STAGE,,}_success${debug_result_count}"
    fi
    debug_root="$(output_path debug "${debug_result_tag}_six_camera")"
    if [[ -e "${debug_root}" ]]; then
        echo "Refusing to overwrite debug dataset: ${debug_root}" >&2
        exit 2
    fi
    mv "${debug_pending_root}" "${debug_root}"
    rmdir "${debug_work_root}"
    python - "${debug_root}" <<'PY'
import sys
from pathlib import Path

from gr00t.rl.data_collection.dataset_review import write_six_camera_mosaics

manifest = write_six_camera_mosaics(Path(sys.argv[1]))
print(f"[workflow] six-camera mosaics completed: {len(manifest)} episodes")
PY
    if [[ "${STOP_AFTER_STAGE}" == "${FULL_TERMINAL_STAGE}" ]]; then
        echo "[workflow] debug strict acceptance: ${debug_result_count}/${#ALL_SEEDS[@]}"
    else
        echo "[workflow] debug ${STOP_AFTER_STAGE} completion: ${debug_result_count}/${#ALL_SEEDS[@]}"
    fi
    echo "[workflow] debug dataset completed: ${debug_root}"
    exit 0
fi

canonical_root="$(output_path canonical)"
# Existing queue clients can consume a handoff at their next normal claim;
# only an exact, explicitly listed allocation may reuse staged physics.
if [[ "${AUTO_OPEN_QUEUE_WORKER:-}" == 1 && -z "${REUSE_CANONICAL_ROOT:-}" \
      && -f "${FORMAL_DATA_ROOT}/queues/seed_handoffs.json" ]]; then
    REUSE_CANONICAL_ROOT="$(python - "${FORMAL_DATA_ROOT}/queues/seed_handoffs.json" \
        "${AUTO_OPEN_TASK}" "${ALL_SEEDS[@]}" <<'PY'
import sys
from gr00t.rl.collection_handoff import handoff_canonical
print(handoff_canonical(sys.argv[1], sys.argv[2], list(map(int, sys.argv[3:]))) or '')
PY
)"
    export REUSE_CANONICAL_ROOT
fi
reuse_canonical=0
if [[ -n "${REUSE_CANONICAL_ROOT:-}" ]]; then
    [[ ( "${AUTO_OPEN_MODE}" == official || "${AUTO_OPEN_MODE}" == dagger ) && "${STOP_AFTER_STAGE}" == "${FULL_TERMINAL_STAGE}" ]] || {
        echo 'REUSE_CANONICAL_ROOT requires the full official workflow' >&2; exit 2;
    }
    canonical_root="$(realpath -e "${REUSE_CANONICAL_ROOT}")"
    REUSE_ROOT="$canonical_root" REQUESTED_SEEDS="$(IFS=,; echo "${ALL_SEEDS[*]}")" \
    EXPECTED_TASK="$AUTO_OPEN_TASK" EXPECTED_MOTION="$DOOR_MOTION" EXPECTED_EE_MODE="$EE_RECORDING_MODE" python - <<'PY'
import json, os
from pathlib import Path
root = Path(os.environ['REUSE_ROOT'])
report = json.loads((root/'acceptance_report.json').read_text())
requested = [int(s) for s in os.environ['REQUESTED_SEEDS'].split(',')]
if sorted(report['requested_seeds']) != sorted(requested) or report['total_episodes'] != len(requested):
    raise SystemExit('canonical reuse seed range does not match the request')
if report.get('ee_recording_mode') != os.environ['EXPECTED_EE_MODE'] or report.get('exceptions'):
    raise SystemExit('canonical reuse recording mode differs or worker exceptions exist')
accepted = [row['seed'] for row in report['episodes'] if row['accepted']]
if len(accepted) != report['accepted_episodes']:
    raise SystemExit('canonical reuse acceptance report is inconsistent')
for seed in accepted:
    manifest = json.loads((root/'shards'/f'episode-seed{seed}'/'episodes/episode_000000/manifest.json').read_text())
    task = manifest['task']
    expected = os.environ['EXPECTED_TASK']
    variant = expected.removeprefix('pick_') if expected != 'door' else os.environ['EXPECTED_MOTION']
    if task['variant'] != variant or manifest['status'] != 'complete' or not manifest['acceptance']['accepted']:
        raise SystemExit(f'canonical reuse task or episode status mismatch: {seed}')
if not (root/'workflow_source.json').is_file():
    raise SystemExit('canonical reuse requires an immutable source workflow descriptor')
print(f'[workflow] verified existing canonical: {len(accepted)}/{len(requested)}; no physics rerun')
PY
    reuse_canonical=1
fi
work_root="$(output_path work workflow)"
accepted_seed_file="${work_root}/accepted_seeds.txt"
if [[ -e "${work_root}" ]]; then
    echo "Refusing to overwrite workflow work directory: ${work_root}" >&2
    exit 2
fi
mkdir -p "${work_root}"

if [[ "${AUTO_OPEN_MODE}" == canonical ]]; then
    echo "[workflow] canonical no-camera collection (${#ALL_SEEDS[@]} seeds)"
else
    echo "[workflow] phase 1/2: canonical no-camera collection (${#ALL_SEEDS[@]} seeds)"
fi
if (( reuse_canonical )); then
    echo "[workflow] canonical reused without physics: ${canonical_root}"
else
    run_phase "${canonical_root}" none "" ALL_SEEDS
fi
if [[ "${STOP_AFTER_STAGE}" != "${FULL_TERMINAL_STAGE}" ]]; then
    python - "${canonical_root}" "${STOP_AFTER_STAGE}" "${ALL_SEEDS[@]}" <<'PY'
import json
import sys
from pathlib import Path

root, terminal = Path(sys.argv[1]), sys.argv[2]
from gr00t.rl.data_collection.prefix_completion import requested_terminal_completion
report = requested_terminal_completion(root, terminal, sys.argv[3:])
completed = report['completed_terminal_seeds']
(root / "partial_workflow_report.json").write_text(json.dumps(report, indent=2) + "\n")
(root / "completed_terminal_seeds.txt").write_text("".join(f"{s}\n" for s in completed))
print(f"[workflow] {terminal} prefix completion: {len(completed)}/{report['episodes']}; not full-task data acceptance")
PY
    rmdir "${work_root}"
    echo "[workflow] partial canonical validation completed: ${canonical_root}"
    exit 0
fi
if (( ! reuse_canonical )); then
SOURCE_FINGERPRINT="${SOURCE_FINGERPRINT}" SEED_START="${SEED_START}" \
SEED_END="${SEED_END}" python - "${canonical_root}/workflow_source.json" <<'PY'
import json
import os
import sys
from pathlib import Path

source_path = Path(sys.argv[1])
recording_mode = json.loads(source_path.with_name("acceptance_report.json").read_text()).get(
    "ee_recording_mode", "legacy"
)
source_path.write_text(
    json.dumps(
        {
            "workflow": "auto_open_official_two_phase_v1",
            "ee_recording_mode": recording_mode,
            "seed_range": {
                "start": int(os.environ["SEED_START"]),
                "end": int(os.environ["SEED_END"]),
                "inclusive": True,
            },
            "source_fingerprint_sha256": os.environ["SOURCE_FINGERPRINT"],
        },
        indent=2,
    )
    + "\n",
    encoding="utf-8",
)
PY
fi

python - "${canonical_root}/acceptance_report.json" "${accepted_seed_file}" <<'PY'
import json
import sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
accepted = sorted(
    int(row["seed"])
    for row in report["episodes"]
    if bool(row.get("accepted"))
)
if len(accepted) != int(report.get("accepted_episodes", -1)):
    raise SystemExit("accepted seed extraction disagrees with aggregate report")
Path(sys.argv[2]).write_text(
    "".join(f"{seed}\n" for seed in accepted), encoding="utf-8"
)
print(f"[workflow] strict canonical acceptance: {len(accepted)}/{report['total_episodes']}")
PY
mapfile -t ACCEPTED_SEEDS < "${accepted_seed_file}"

if [[ "${AUTO_OPEN_MODE}" == canonical ]]; then
    rm -f "${accepted_seed_file}"
    rmdir "${work_root}"
    echo "[workflow] canonical validation completed: ${canonical_root}"
    exit 0
fi

accepted_count="${#ACCEPTED_SEEDS[@]}"
if (( accepted_count == 0 )); then
    rm -f "${accepted_seed_file}"
    rmdir "${work_root}"
    echo "[workflow] no accepted canonical episodes; camera replay skipped: ${canonical_root}"
    echo "[workflow] ${AUTO_OPEN_MODE} workflow completed without camera release (0/${#ALL_SEEDS[@]} accepted)"
    exit 0
fi
release_root="$(output_path releases "episodes${accepted_count}_dual_camera")"
release_name="$(basename "${release_root}")"
pending_root="${work_root}/${release_name}.pending"
echo "[workflow] phase 2/2: dual-camera replay (${accepted_count} accepted seeds)"
run_phase "${pending_root}" dual "${canonical_root}" ACCEPTED_SEEDS

AUTO_OPEN_MODE="${AUTO_OPEN_MODE}" python - "${pending_root}/acceptance_report.json" "${canonical_root}/acceptance_report.json" \
    "${accepted_count}" "${SEED_START}" "${SEED_END}" "${canonical_root}" \
    "${SOURCE_FINGERPRINT}" <<'PY'
import json
import sys
from pathlib import Path

report_path = Path(sys.argv[1])
canonical_report = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
expected = int(sys.argv[3])
report = json.loads(report_path.read_text(encoding="utf-8"))
if report.get("total_episodes") != expected:
    raise SystemExit("camera release episode count differs from selected canonical count")
if report.get("accepted_episodes") != expected or report.get("quarantined_episodes") != 0:
    raise SystemExit("camera release did not pass strict acceptance in full")
workflow = {
    "workflow": ("auto_open_dagger_two_phase_v1" if __import__('os').environ['AUTO_OPEN_MODE'] == 'dagger'
                 else "auto_open_official_two_phase_v1"),
    "ee_recording_mode": report.get("ee_recording_mode", "legacy"),
    "seed_range": {"start": int(sys.argv[4]), "end": int(sys.argv[5]), "inclusive": True},
    "canonical_source": sys.argv[6],
    "source_fingerprint_sha256": sys.argv[7],
    "canonical_source_fingerprint_sha256": json.loads((Path(sys.argv[6])/'workflow_source.json').read_text()).get('source_fingerprint_sha256'),
    "canonical_reused": bool(__import__('os').environ.get('REUSE_CANONICAL_ROOT')),
    "canonical_requested_episodes": int(canonical_report["total_episodes"]),
    "canonical_accepted_episodes": int(canonical_report["accepted_episodes"]),
    "released_episodes": expected,
    "camera_mode": "dual",
    "control_or_physics_rerun_for_images": False,
}
(report_path.parent / "workflow.json").write_text(
    json.dumps(workflow, indent=2) + "\n", encoding="utf-8"
)
PY

mv "${pending_root}" "${release_root}"
rm -f "${accepted_seed_file}"
rmdir "${work_root}"
echo "[workflow] official release completed: ${release_root}"
