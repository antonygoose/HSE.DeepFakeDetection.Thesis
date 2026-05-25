#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-/data}"

if [[ ! -d "${DATA_ROOT}" ]]; then
    echo "Missing data root: ${DATA_ROOT}" >&2
    exit 1
fi

echo "Data root: ${DATA_ROOT}"
for path in raw processed au checkpoints manifests runs; do
    full_path="${DATA_ROOT}/${path}"
    if [[ -d "${full_path}" ]]; then
        size="$(du -sh "${full_path}" 2>/dev/null | awk '{print $1}')"
        echo "OK  ${full_path} (${size})"
    else
        echo "MISS ${full_path}"
    fi
done
