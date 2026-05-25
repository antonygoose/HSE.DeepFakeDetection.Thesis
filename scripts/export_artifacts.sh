#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-/data}"
EXPORT_ROOT="${EXPORT_ROOT:-./outputs/export}"
RUNS_ROOT="${RUNS_ROOT:-${DATA_ROOT}/runs}"

mkdir -p "${EXPORT_ROOT}"

echo "Collecting lightweight artifacts from ${RUNS_ROOT} to ${EXPORT_ROOT}..."

if [[ ! -d "${RUNS_ROOT}" ]]; then
    echo "Missing runs directory: ${RUNS_ROOT}" >&2
    exit 1
fi

rsync -av \
    --include="*/" \
    --include="*.yaml" \
    --include="*.yml" \
    --include="*.json" \
    --include="*.csv" \
    --include="*.txt" \
    --include="*.md" \
    --include="*.pt" \
    --include="*.pth" \
    --exclude="*" \
    "${RUNS_ROOT}/" \
    "${EXPORT_ROOT}/"

echo "Export complete: ${EXPORT_ROOT}"
