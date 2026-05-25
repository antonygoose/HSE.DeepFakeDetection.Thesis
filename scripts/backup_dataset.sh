#!/usr/bin/env bash
# backup_dataset.sh — Incremental per-video backup of FF++ preprocessing
# artifacts to a Backblaze B2 (or any rclone-compatible remote) bucket.
#
# Each video's frame and face-crop directories are archived as individual
# .tar.zst objects. Raw MP4s and AU CSVs are uploaded verbatim. The manifests
# directory is synced as plain files. An INDEX/<stage>.txt object in the bucket
# records which relative paths are present, making every run incremental.
#
# Usage (run on the Vast.ai instance or the control VPS):
#   bash scripts/backup_dataset.sh [options]
#
# Options:
#   --tag       <tag>   Dataset tag prefix, e.g. ffpp_c23 (default: $BACKUP_TAG)
#   --stage     <s>     One of: raw frames faces au manifests all (default: all)
#   --jobs      <n>     Parallel upload workers (default: nproc)
#   --no-tar            Upload directory stages file-by-file instead of tarballs
#   --dry-run           Print planned operations; do not modify B2 or /data
#   --data-root <dir>   Local data root (default: /data)
#   --manifest-prefix <prefix>  Limit manifests sync to files matching this prefix
#
# Required env vars (set via bootstrap or .vastai_env):
#   BACKUP_REMOTE   rclone remote name, e.g. "b2"
#   BACKUP_BUCKET   B2 bucket name
#   BACKUP_TAG      Default dataset tag (can be overridden by --tag)
set -euo pipefail
IFS=$'\n\t'

# ── defaults ──────────────────────────────────────────────────────────────────
TAG="${BACKUP_TAG:-ffpp_c23}"
STAGE="all"
JOBS="$(nproc 2>/dev/null || echo 4)"
NO_TAR=0
DRY_RUN=0
DATA_ROOT="${DATA_ROOT:-/data}"
MANIFEST_PREFIX=""

# ── arg parsing ───────────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case "$1" in
        --tag)       TAG="$2";       shift 2 ;;
        --stage)     STAGE="$2";     shift 2 ;;
        --jobs)      JOBS="$2";      shift 2 ;;
        --no-tar)    NO_TAR=1;       shift   ;;
        --dry-run)   DRY_RUN=1;      shift   ;;
        --data-root) DATA_ROOT="$2"; shift 2 ;;
        --manifest-prefix) MANIFEST_PREFIX="$2"; shift 2 ;;
        *) echo "ERROR: unknown option '$1'" >&2; exit 1 ;;
    esac
done

REMOTE="${BACKUP_REMOTE:?BACKUP_REMOTE env var is required}"
BUCKET="${BACKUP_BUCKET:?BACKUP_BUCKET env var is required}"
REMOTE_BASE="${REMOTE}:${BUCKET}/${TAG}"

# ── logging helpers ───────────────────────────────────────────────────────────
log()    { echo "==> $*"; }
drylog() { echo "[dry-run] $*"; }

# ── preflight checks ──────────────────────────────────────────────────────────
log "Preflight checks..."

command -v rclone >/dev/null 2>&1 || { echo "ERROR: rclone not found in PATH"  >&2; exit 1; }
command -v zstd   >/dev/null 2>&1 || { echo "ERROR: zstd not found in PATH"    >&2; exit 1; }
command -v tar    >/dev/null 2>&1 || { echo "ERROR: tar not found in PATH"     >&2; exit 1; }

if [[ "$DRY_RUN" == "0" ]]; then
    rclone lsd "${REMOTE}:${BUCKET}" >/dev/null 2>&1 || {
        echo "ERROR: cannot reach ${REMOTE}:${BUCKET}" >&2
        echo "       Check BACKUP_REMOTE, BACKUP_BUCKET, and rclone config (~/.config/rclone/rclone.conf)" >&2
        exit 1
    }
fi

AVAIL_KB="$(df -k "$DATA_ROOT" 2>/dev/null | awk 'NR==2{print $4}')"
if [[ -n "$AVAIL_KB" ]] && (( AVAIL_KB < 1048576 )); then
    echo "WARNING: less than 1 GB free in $DATA_ROOT (${AVAIL_KB} KB available)" >&2
fi

# ── stage definitions ─────────────────────────────────────────────────────────
# Associative arrays: local root, remote subdir, stage type
# Types: dir-tar (tar directory per video), file (upload single files), sync
declare -A STAGE_LOCAL STAGE_REMOTE STAGE_TYPE

if [[ "$TAG" == "ffpp_c23" ]]; then
    STAGE_LOCAL[raw]="${DATA_ROOT}/raw/ffpp"
else
    STAGE_LOCAL[raw]="${DATA_ROOT}/raw/${TAG}"
fi
STAGE_REMOTE[raw]="${REMOTE_BASE}/raw"
STAGE_TYPE[raw]="file"

STAGE_LOCAL[frames]="${DATA_ROOT}/processed/${TAG}_frames"
STAGE_REMOTE[frames]="${REMOTE_BASE}/frames"
STAGE_TYPE[frames]="dir-tar"

STAGE_LOCAL[faces]="${DATA_ROOT}/processed/${TAG}_faces_xception299"
STAGE_REMOTE[faces]="${REMOTE_BASE}/faces_xception299"
STAGE_TYPE[faces]="dir-tar"

STAGE_LOCAL[au]="${DATA_ROOT}/au/${TAG}"
STAGE_REMOTE[au]="${REMOTE_BASE}/au"
STAGE_TYPE[au]="file"

STAGE_LOCAL[manifests]="${DATA_ROOT}/manifests"
STAGE_REMOTE[manifests]="${REMOTE_BASE}/manifests"
STAGE_TYPE[manifests]="sync"

# ── worker function (exported for xargs -P) ───────────────────────────────────
_backup_one() {
    set -euo pipefail
    local rel="$1"
    # These are exported by backup_stage before calling xargs
    if [[ "${_BKUP_STYPE}" == "dir-tar" && "${_BKUP_NO_TAR}" == "0" ]]; then
        tar -I "zstd -T0 -3" \
            --sort=name \
            --mtime="@1700000000" \
            -cf - \
            -C "${_BKUP_LOCAL_ROOT}" \
            "$rel" \
        | rclone rcat "${_BKUP_REMOTE_DIR}/${rel}.tar.zst"
    else
        # --no-tar or file stage: copy the item (file or directory tree)
        if [[ -d "${_BKUP_LOCAL_ROOT}/${rel}" ]]; then
            rclone copy "${_BKUP_LOCAL_ROOT}/${rel}/" "${_BKUP_REMOTE_DIR}/${rel}/"
        else
            rclone copyto "${_BKUP_LOCAL_ROOT}/${rel}" "${_BKUP_REMOTE_DIR}/${rel}"
        fi
    fi
}
export -f _backup_one

manifest_sync_filters() {
    if [[ -z "$MANIFEST_PREFIX" ]]; then
        return 0
    fi
    printf '%s\n' \
        "+ ${MANIFEST_PREFIX}/**" \
        "+ ${MANIFEST_PREFIX}*" \
        "+ au_features/${MANIFEST_PREFIX}/**" \
        "- **"
}

# ── per-stage backup ──────────────────────────────────────────────────────────
backup_stage() {
    local stage="$1"
    local local_root="${STAGE_LOCAL[$stage]}"
    local remote_dir="${STAGE_REMOTE[$stage]}"
    local stype="${STAGE_TYPE[$stage]}"
    local index_remote="${REMOTE_BASE}/INDEX/${stage}.txt"
    local lock_file="/tmp/dataset-backup-${TAG}-${stage}.lock"

    if [[ ! -d "$local_root" ]]; then
        log "SKIP stage '$stage': $local_root does not exist"
        return 0
    fi

    log "Stage: $stage  type=$stype  local=$local_root"

    # ── manifests: plain rclone sync ──────────────────────────────────────
    if [[ "$stype" == "sync" ]]; then
        local -a sync_args=()
        if [[ -n "$MANIFEST_PREFIX" ]]; then
            while IFS= read -r rule; do
                [[ -z "$rule" ]] && continue
                sync_args+=(--filter "$rule")
            done < <(manifest_sync_filters)
        fi
        if [[ "$DRY_RUN" == "1" ]]; then
            drylog "rclone sync --transfers=8 ${sync_args[*]} $local_root $remote_dir"
        else
            (
                flock -n 9 || {
                    echo "ERROR: stage '$stage' is already locked by another backup process" >&2
                    exit 1
                }
                log "  Syncing manifests..."
                rclone sync --transfers=8 --checkers=8 "${sync_args[@]}" "$local_root" "$remote_dir"
                log "  Manifests synced."
            ) 9>"$lock_file"
        fi
        return 0
    fi

    # ── enumerate local items ─────────────────────────────────────────────
    local -a local_items=()
    if [[ "$stype" == "dir-tar" ]]; then
        # Leaf directories that contain image files (one per video)
        while IFS= read -r dir; do
            [[ -z "$dir" ]] && continue
            local_items+=("$(realpath --relative-to="$local_root" "$dir")")
        done < <(find "$local_root" -type f \( -name "*.png" -o -name "*.jpg" \) \
                     -printf '%h\n' 2>/dev/null | sort -u)
    else
        # Individual files (raw mp4s, AU csvs)
        while IFS= read -r f; do
            [[ -z "$f" ]] && continue
            local_items+=("$(realpath --relative-to="$local_root" "$f")")
        done < <(find "$local_root" -type f \( -name "*.mp4" -o -name "*.csv" \) \
                     2>/dev/null | sort)
    fi

    if [[ ${#local_items[@]} -eq 0 ]]; then
        log "  No local items found — skipping stage '$stage'."
        return 0
    fi
    log "  Local items: ${#local_items[@]}"

    # ── read remote INDEX ─────────────────────────────────────────────────
    local -a remote_items=()
    if rclone cat "$index_remote" >/dev/null 2>&1; then
        while IFS= read -r line; do
            [[ -n "$line" ]] && remote_items+=("$line")
        done < <(rclone cat "$index_remote" 2>/dev/null)
        log "  Remote INDEX: ${#remote_items[@]} items"
    else
        log "  Remote INDEX not found — will upload everything"
    fi

    # ── diff: to_upload = local - remote ─────────────────────────────────
    local to_upload
    to_upload="$(comm -23 \
        <(printf '%s\n' "${local_items[@]}" | sort) \
        <(printf '%s\n' "${remote_items[@]+"${remote_items[@]}"}" | sort))"

    if [[ -z "$to_upload" ]]; then
        log "  Stage '$stage' is up-to-date."
        return 0
    fi

    local upload_count
    upload_count="$(printf '%s\n' "$to_upload" | grep -c . || true)"
    log "  Items to upload: $upload_count"

    if [[ "$DRY_RUN" == "1" ]]; then
        printf '%s\n' "$to_upload" | while IFS= read -r item; do
            drylog "  upload: $item"
        done
        return 0
    fi

    # ── parallel upload with stage lock ──────────────────────────────────
    (
        flock -n 9 || {
            echo "ERROR: stage '$stage' is already locked by another backup process" >&2
            exit 1
        }

        export _BKUP_LOCAL_ROOT="$local_root"
        export _BKUP_REMOTE_DIR="$remote_dir"
        export _BKUP_STYPE="$stype"
        export _BKUP_NO_TAR="$NO_TAR"

        log "  Uploading $upload_count items (--jobs $JOBS)..."
        printf '%s\n' "$to_upload" \
        | xargs -P "$JOBS" -I{} bash -c '_backup_one "$@"' -- {} \
        || {
            echo "ERROR: One or more uploads failed for stage '$stage'. INDEX not updated." >&2
            exit 1
        }

        # ── atomic INDEX update ───────────────────────────────────────────
        log "  Updating remote INDEX for stage '$stage'..."
        {
            printf '%s\n' "${remote_items[@]+"${remote_items[@]}"}"
            printf '%s\n' "$to_upload"
        } | sort -u | rclone rcat "$index_remote"

        log "  Stage '$stage' done."
    ) 9>"$lock_file"
}

# ── run selected stages ───────────────────────────────────────────────────────
if [[ "$STAGE" == "all" ]]; then
    STAGES=(raw frames faces au manifests)
else
    STAGES=("$STAGE")
fi

for s in "${STAGES[@]}"; do
    if [[ -z "${STAGE_LOCAL[$s]+_}" ]]; then
        echo "ERROR: unknown stage '$s'. Valid stages: raw frames faces au manifests all" >&2
        exit 1
    fi
    backup_stage "$s"
done

log "backup_dataset.sh complete."
