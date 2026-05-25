#!/usr/bin/env bash
# preprocess_with_backup.sh — Run a preprocessing command with a live
# incremental backup polling loop in the background.
#
# The preprocessing command runs in the foreground of this script (its exit
# code propagates). A backup_dataset.sh polling loop runs in a background
# process group. When the foreground command exits — success, failure, or
# Ctrl-C / SIGTERM — the loop is killed via its PGID and a final synchronous
# backup flush runs to capture any videos completed since the last poll tick.
#
# Usage:
#   bash scripts/preprocess_with_backup.sh [options] -- CMD [CMD_ARGS...]
#
# Options:
#   --stage     <s>    Stage to back up: raw frames faces au manifests
#   --tag       <tag>  Dataset tag (default: $BACKUP_TAG or ffpp_c23)
#   --interval  <sec>  Seconds between backup polls (default: 300)
#   --backup-jobs <n>  Parallel workers for backup_dataset.sh (default: 4)
#   --data-root <dir>  Local data root (default: /data)
#   --manifest-prefix <prefix>  Limit manifests backup/restore to this prefix
#   --dry-run          Pass --dry-run to backup_dataset.sh (preprocessing still runs)
#   --                 End of options; everything after is the preprocessing CMD
#
# Examples:
#   bash scripts/preprocess_with_backup.sh --stage frames --tag ffpp_c23 -- \
#       python preprocessing/extract_frames.py \
#           /data/raw/ffpp /data/processed/ffpp_c23_frames \
#           --every-n 10 --metadata-csv /data/manifests/ffpp_c23_frames.csv
#
#   bash scripts/preprocess_with_backup.sh --stage faces --tag ffpp_c23 -- \
#       python preprocessing/detect_align_faces.py \
#           /data/processed/ffpp_c23_frames \
#           /data/processed/ffpp_c23_faces_xception299 \
#           --report-csv /data/manifests/ffpp_c23_face_report.csv \
#           --summary-json /data/manifests/ffpp_c23_face_summary.json
#
#   bash scripts/preprocess_with_backup.sh --stage au --tag ffpp_c23 -- \
#       python preprocessing/extract_au.py \
#           /data/processed/ffpp_c23_faces_xception299 /data/au/ffpp_c23 \
#           --batch-size 64 --num-workers 0 --output-size 299
set -euo pipefail
IFS=$'\n\t'

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ── defaults ──────────────────────────────────────────────────────────────────
STAGE=""
TAG="${BACKUP_TAG:-ffpp_c23}"
INTERVAL=300
BACKUP_JOBS=4
DATA_ROOT="${DATA_ROOT:-/data}"
BACKUP_DRY_RUN=0
MANIFEST_PREFIX=""

# ── arg parsing ───────────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case "$1" in
        --stage)       STAGE="$2";       shift 2 ;;
        --tag)         TAG="$2";         shift 2 ;;
        --interval)    INTERVAL="$2";    shift 2 ;;
        --backup-jobs) BACKUP_JOBS="$2"; shift 2 ;;
        --data-root)   DATA_ROOT="$2";   shift 2 ;;
        --manifest-prefix) MANIFEST_PREFIX="$2"; shift 2 ;;
        --dry-run)     BACKUP_DRY_RUN=1; shift   ;;
        --)            shift; break ;;
        *) echo "ERROR: unknown option '$1' (use -- to separate CMD)" >&2; exit 1 ;;
    esac
done

if [[ $# -eq 0 ]]; then
    echo "ERROR: no preprocessing command specified after --" >&2
    echo "Usage: $0 [options] -- CMD [ARGS...]" >&2
    exit 1
fi

if [[ -z "$STAGE" ]]; then
    echo "ERROR: --stage is required" >&2
    exit 1
fi

PREPROCESS_CMD=("$@")

# ── build backup args ─────────────────────────────────────────────────────────
BACKUP_ARGS=(
    --tag "$TAG"
    --stage "$STAGE"
    --jobs "$BACKUP_JOBS"
    --data-root "$DATA_ROOT"
)
[[ -n "$MANIFEST_PREFIX" ]] && BACKUP_ARGS+=(--manifest-prefix "$MANIFEST_PREFIX")
[[ "$BACKUP_DRY_RUN" == "1" ]] && BACKUP_ARGS+=(--dry-run)

BACKUP_SCRIPT="${SCRIPT_DIR}/backup_dataset.sh"
[[ -f "$BACKUP_SCRIPT" ]] || {
    echo "ERROR: $BACKUP_SCRIPT not found" >&2
    exit 1
}

# ── PGID-based cleanup ────────────────────────────────────────────────────────
LOOP_PID=""
_CLEANUP_DONE=0
_PREPROCESS_EXIT=0

cleanup() {
    # Reset INT/TERM traps immediately so that killing the loop process below
    # cannot re-trigger this function a second time (bash delivers pending
    # signals while wait() is running, which would otherwise re-enter cleanup).
    trap '' INT TERM

    local preprocess_exit="$_PREPROCESS_EXIT"
    echo ""
    echo "==> preprocess_with_backup.sh: cleaning up (preprocess exit=$preprocess_exit)..."

    if [[ -n "$LOOP_PID" ]] && kill -0 "$LOOP_PID" 2>/dev/null; then
        # Use SIGKILL so the loop dies immediately without forwarding signals
        # to children or propagating SIGTERM back to this process.
        kill -KILL -- "-$LOOP_PID" 2>/dev/null \
            || kill -KILL "$LOOP_PID" 2>/dev/null \
            || true
        wait "$LOOP_PID" 2>/dev/null || true
    fi

    echo "==> Running final backup flush (stage=$STAGE)..."
    bash "$BACKUP_SCRIPT" "${BACKUP_ARGS[@]}" || {
        echo "WARNING: final backup flush failed (exit $?)" >&2
    }
    echo "==> preprocess_with_backup.sh: done."
}

# INT/TERM set _PREPROCESS_EXIT before calling exit so the EXIT trap reads the
# correct code. EXIT trap always runs last (after the other signal traps return).
trap 'cleanup' EXIT
trap '_PREPROCESS_EXIT=130; exit 130' INT
trap '_PREPROCESS_EXIT=143; exit 143' TERM

# ── start backup polling loop in its own process group ───────────────────────
echo "==> Starting backup polling loop (stage=$STAGE, interval=${INTERVAL}s, jobs=$BACKUP_JOBS)..."

# setsid creates a new session (and thus a new PGID == its PID).
# We save the PID and use it as the PGID to kill the whole group on cleanup.
setsid bash -c "
    set -euo pipefail
    while :; do
        bash $(printf '%q' "$BACKUP_SCRIPT") $(printf '%q ' "${BACKUP_ARGS[@]}") || true
        sleep $(printf '%q' "$INTERVAL")
    done
" &
LOOP_PID=$!
echo "==> Backup loop PID: $LOOP_PID"

# ── run preprocessing in foreground ──────────────────────────────────────────
echo "==> Starting preprocessing: ${PREPROCESS_CMD[*]}"
echo ""

# Disable set -e for the command itself so || can capture the exit code even
# when the command fails, then re-enable it immediately after.
set +e
"${PREPROCESS_CMD[@]}"
_PREPROCESS_EXIT=$?
set -e
exit "$_PREPROCESS_EXIT"
