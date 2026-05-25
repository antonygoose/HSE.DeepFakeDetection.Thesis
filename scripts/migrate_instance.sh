#!/usr/bin/env bash
# migrate_instance.sh — End-to-end migration to a new Vast.ai host.
#
# Chains three steps:
#   1. start_instance.sh --migrate  (provisions a new instance + runs bootstrap,
#                                    which installs rclone and configures B2)
#   2. restore_dataset.sh --stage all  (run on the instance via SSH)
#
# After this script completes, the new instance has all preprocessing data
# restored from B2 and is ready to run experiments.
#
# Usage (run on the control VPS):
#   bash scripts/migrate_instance.sh [--tag <tag>] [--restore-jobs <n>]
#                                    [--dry-run] [--stage <s>]
#
# Options:
#   --tag          <tag>  Dataset tag to restore (default: $BACKUP_TAG or ffpp_c23)
#   --restore-jobs <n>    Parallel workers for restore (default: 8)
#   --stage        <s>    Stage to restore (default: all)
#   --dry-run             Pass --dry-run to restore_dataset.sh (no data moved)
#
# Required env:
#   Same as create_instance.sh (VASTAI_API_KEY, B2_* credentials forwarded
#   to the instance via bootstrap_vast.sh)
set -euo pipefail
IFS=$'\n\t'

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
source "${SCRIPT_DIR}/_vastai_lib.sh"

# ── defaults ──────────────────────────────────────────────────────────────────
TAG="${BACKUP_TAG:-ffpp_c23}"
RESTORE_JOBS=8
RESTORE_STAGE="all"
DRY_RUN=0

# ── arg parsing ───────────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case "$1" in
        --tag)           TAG="$2";           shift 2 ;;
        --restore-jobs)  RESTORE_JOBS="$2";  shift 2 ;;
        --stage)         RESTORE_STAGE="$2"; shift 2 ;;
        --dry-run)       DRY_RUN=1;          shift   ;;
        *) echo "ERROR: unknown option '$1'" >&2; exit 1 ;;
    esac
done

# ── step 1: provision new instance ───────────────────────────────────────────
echo "==> Step 1: Provisioning new Vast.ai instance (--migrate)..."
echo "    WARNING: the old /data volume is lost. Data will be restored from B2."
echo ""
bash "${SCRIPT_DIR}/start_instance.sh" --migrate

# Reload .vastai_env written by start_instance.sh / create_instance.sh
load_env
echo ""
echo "==> New instance ready: ${SSH_HOST}:${SSH_PORT}"

# ── step 2: restore dataset from B2 ─────────────────────────────────────────
echo ""
echo "==> Step 2: Restoring dataset from B2 (tag=$TAG, stage=$RESTORE_STAGE)..."

RESTORE_CMD="cd /data/repo && bash scripts/restore_dataset.sh"
RESTORE_CMD+=" --tag $(printf '%q' "$TAG")"
RESTORE_CMD+=" --stage $(printf '%q' "$RESTORE_STAGE")"
RESTORE_CMD+=" --jobs $(printf '%q' "$RESTORE_JOBS")"
[[ "$DRY_RUN" == "1" ]] && RESTORE_CMD+=" --dry-run"

ssh_exec "bash -c $(printf '%q' "$RESTORE_CMD")"

echo ""
echo "==> Migration complete."
echo "    Instance: ssh -p ${SSH_PORT} root@${SSH_HOST}"
echo "    Dataset:  tag=${TAG}, stage=${RESTORE_STAGE}"
echo "    Next:     bash scripts/run_experiment.sh --config configs/... --exp-name ..."
