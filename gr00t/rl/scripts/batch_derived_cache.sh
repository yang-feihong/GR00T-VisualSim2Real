#!/usr/bin/env bash

# Each launcher owns exactly one cache; workers and replay waves share it.
create_batch_derived_cache() {
    local parent="$1"
    mkdir -p -- "${parent}"
    BATCH_DERIVED_CACHE_DIR="$(mktemp -d "${parent%/}/batch-XXXXXXXXXXXX")"
    export AUTO_OPEN_DERIVED_CACHE_ROOT="${BATCH_DERIVED_CACHE_DIR}"
    echo "[workflow] batch derived cache: ${BATCH_DERIVED_CACHE_DIR}"
}

remove_batch_derived_cache() {
    if [[ -n "${BATCH_DERIVED_CACHE_DIR:-}" ]]; then
        if rm -rf -- "${BATCH_DERIVED_CACHE_DIR}"; then
            echo "[workflow] removed batch derived cache: ${BATCH_DERIVED_CACHE_DIR}"
            BATCH_DERIVED_CACHE_DIR=""
        else
            echo "[workflow] failed to remove batch derived cache: ${BATCH_DERIVED_CACHE_DIR}" >&2
            return 1
        fi
    fi
}
