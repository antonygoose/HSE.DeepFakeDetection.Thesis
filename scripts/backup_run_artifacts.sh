#!/usr/bin/env bash
# backup_run_artifacts.sh — sync one Vast.ai training run directory to B2.
#
# Usage:
#   bash scripts/backup_run_artifacts.sh --exp <exp-name>
#
# Destination:
#   ${BACKUP_REMOTE}:${BACKUP_BUCKET}/${BACKUP_TAG}/runs/<exp-name>/
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/_vastai_lib.sh"

EXP_NAME=""
REMOTE_SUBDIR="runs"
DRY_RUN=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --exp)           EXP_NAME="$2"; shift 2 ;;
        --remote-subdir) REMOTE_SUBDIR="$2"; shift 2 ;;
        --dry-run)       DRY_RUN=1; shift ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

[[ -z "${EXP_NAME}" ]] && { echo "ERROR: --exp is required." >&2; exit 1; }

require_tools
load_env

REMOTE="${BACKUP_REMOTE:?BACKUP_REMOTE is required in .vastai_env}"
BUCKET="${BACKUP_BUCKET:?BACKUP_BUCKET is required in .vastai_env}"
TAG="${BACKUP_TAG:-ffpp_c23}"
RUN_DIR="/data/runs/${EXP_NAME}"
B2_DEST="${REMOTE}:${BUCKET}/${TAG}/${REMOTE_SUBDIR}/${EXP_NAME}"

echo "==> Backing up run artifacts"
echo "    Source:      root@${SSH_HOST}:${RUN_DIR}/"
echo "    Destination: ${B2_DEST}/"

DRY_RUN_FLAG=""
if [[ "${DRY_RUN}" == "1" ]]; then
    DRY_RUN_FLAG="--dry-run"
fi

ssh_exec "set -euo pipefail
test -d '${RUN_DIR}'
command -v rclone >/dev/null
rclone mkdir '${REMOTE}:${BUCKET}'
rclone sync ${DRY_RUN_FLAG} --transfers=8 --checkers=8 \
    --exclude 'wandb/**' \
    --exclude '*.tmp' \
    '${RUN_DIR}/' '${B2_DEST}/'
rclone size '${B2_DEST}/'"

echo "==> Backup complete: ${B2_DEST}/"
