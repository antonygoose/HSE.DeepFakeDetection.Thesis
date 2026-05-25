#!/usr/bin/env bash
# restore_dataset.sh — Parallel restore of FF++ preprocessing artifacts from
# a Backblaze B2 (or any rclone-compatible remote) bucket to /data.
#
# Reads the INDEX/<stage>.txt from B2 to learn what is available, computes
# what is missing locally, then downloads and unpacks in parallel. Idempotent:
# re-running when everything is already present downloads nothing.
#
# Usage (run on the Vast.ai instance after bootstrap):
#   bash scripts/restore_dataset.sh [options]
#
# Options:
#   --tag         <tag>   Dataset tag, e.g. ffpp_c23 (default: $BACKUP_TAG)
#   --stage       <s>     One of: raw frames faces au manifests all (default: all)
#   --jobs        <n>     Parallel download workers (default: nproc)
#   --no-missing          Download all items even if already on disk
#   --dry-run             Print planned operations; do not modify /data or B2
#   --data-root   <dir>   Local data root (default: /data)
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
ONLY_MISSING=1
DRY_RUN=0
DATA_ROOT="${DATA_ROOT:-/data}"
MANIFEST_PREFIX=""

# ── arg parsing ───────────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case "$1" in
        --tag)          TAG="$2";       shift 2 ;;
        --stage)        STAGE="$2";     shift 2 ;;
        --jobs)         JOBS="$2";      shift 2 ;;
        --no-missing)   ONLY_MISSING=0; shift   ;;
        --dry-run)      DRY_RUN=1;      shift   ;;
        --data-root)    DATA_ROOT="$2"; shift 2 ;;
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

command -v rclone >/dev/null 2>&1 || { echo "ERROR: rclone not found in PATH" >&2; exit 1; }
command -v zstd   >/dev/null 2>&1 || { echo "ERROR: zstd not found in PATH"   >&2; exit 1; }
command -v tar    >/dev/null 2>&1 || { echo "ERROR: tar not found in PATH"    >&2; exit 1; }

rclone lsd "${REMOTE}:${BUCKET}" >/dev/null 2>&1 || {
    echo "ERROR: cannot reach ${REMOTE}:${BUCKET}" >&2
    echo "       Check BACKUP_REMOTE, BACKUP_BUCKET, and rclone config (~/.config/rclone/rclone.conf)" >&2
    exit 1
}

AVAIL_KB="$(df -k "$DATA_ROOT" 2>/dev/null | awk 'NR==2{print $4}')"
if [[ -n "$AVAIL_KB" ]] && (( AVAIL_KB < 10485760 )); then
    echo "WARNING: less than 10 GB free in $DATA_ROOT (${AVAIL_KB} KB available)" >&2
    echo "         A full restore requires ~160 GB+ for all stages." >&2
fi

# ── stage definitions ─────────────────────────────────────────────────────────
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
_restore_one() {
    set -euo pipefail
    local rel="$1"
    local local_root="${_RSTR_LOCAL_ROOT}"
    local remote_dir="${_RSTR_REMOTE_DIR}"
    local stype="${_RSTR_STYPE}"

    mkdir -p "$local_root"

    if [[ "$stype" == "dir-tar" ]]; then
        # Stream tarball from B2 and extract in place
        rclone cat "${remote_dir}/${rel}.tar.zst" \
        | tar -I "zstd -d" -xf - -C "$local_root"
    else
        # Single file: determine destination path
        local dest_dir
        dest_dir="$(dirname "${local_root}/${rel}")"
        mkdir -p "$dest_dir"
        rclone copyto "${remote_dir}/${rel}" "${local_root}/${rel}"
    fi
}
export -f _restore_one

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

# ── per-stage restore ─────────────────────────────────────────────────────────
restore_stage() {
    local stage="$1"
    local local_root="${STAGE_LOCAL[$stage]}"
    local remote_dir="${STAGE_REMOTE[$stage]}"
    local stype="${STAGE_TYPE[$stage]}"
    local index_remote="${REMOTE_BASE}/INDEX/${stage}.txt"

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
            drylog "rclone sync --transfers=8 ${sync_args[*]} $remote_dir $local_root"
        else
            mkdir -p "$local_root"
            rclone sync --transfers=8 --checkers=8 "${sync_args[@]}" "$remote_dir" "$local_root"
            log "  Manifests synced."
        fi
        return 0
    fi

    # ── read remote INDEX ─────────────────────────────────────────────────
    local -a remote_items=()
    if rclone cat "$index_remote" >/dev/null 2>&1; then
        while IFS= read -r line; do
            [[ -n "$line" ]] && remote_items+=("$line")
        done < <(rclone cat "$index_remote" 2>/dev/null)
        log "  Remote INDEX: ${#remote_items[@]} items available"
    else
        log "  Remote INDEX not found for stage '$stage' — nothing to restore."
        return 0
    fi

    if [[ ${#remote_items[@]} -eq 0 ]]; then
        log "  Remote INDEX is empty — skipping stage '$stage'."
        return 0
    fi

    # ── compute what is already local ─────────────────────────────────────
    local -a local_items=()
    if [[ "$ONLY_MISSING" == "1" ]]; then
        if [[ -d "$local_root" ]]; then
            if [[ "$stype" == "dir-tar" ]]; then
                while IFS= read -r dir; do
                    [[ -z "$dir" ]] && continue
                    local_items+=("$(realpath --relative-to="$local_root" "$dir")")
                done < <(find "$local_root" -type f \( -name "*.png" -o -name "*.jpg" \) \
                             -printf '%h\n' 2>/dev/null | sort -u)
            else
                while IFS= read -r f; do
                    [[ -z "$f" ]] && continue
                    local_items+=("$(realpath --relative-to="$local_root" "$f")")
                done < <(find "$local_root" -type f \( -name "*.mp4" -o -name "*.csv" \) \
                             2>/dev/null | sort)
            fi
        fi
        log "  Already local: ${#local_items[@]} items"
    fi

    # ── diff: to_download = remote - local ───────────────────────────────
    local to_download
    to_download="$(comm -23 \
        <(printf '%s\n' "${remote_items[@]}" | sort) \
        <(printf '%s\n' "${local_items[@]+"${local_items[@]}"}" | sort))"

    if [[ -z "$to_download" ]]; then
        log "  Stage '$stage' is already complete locally."
        return 0
    fi

    local download_count
    download_count="$(printf '%s\n' "$to_download" | grep -c . || true)"
    log "  Items to download: $download_count of ${#remote_items[@]}"

    if [[ "$DRY_RUN" == "1" ]]; then
        printf '%s\n' "$to_download" | while IFS= read -r item; do
            drylog "  download: $item"
        done
        return 0
    fi

    mkdir -p "$local_root"

    # ── parallel download ─────────────────────────────────────────────────
    export _RSTR_LOCAL_ROOT="$local_root"
    export _RSTR_REMOTE_DIR="$remote_dir"
    export _RSTR_STYPE="$stype"

    log "  Downloading $download_count items (--jobs $JOBS)..."
    printf '%s\n' "$to_download" \
    | xargs -P "$JOBS" -I{} bash -c '_restore_one "$@"' -- {} \
    || {
        echo "ERROR: One or more downloads failed for stage '$stage'." >&2
        exit 1
    }

    log "  Stage '$stage' done (${download_count} items restored)."
}

# ── summary counters ──────────────────────────────────────────────────────────
STAGES_OK=0
STAGES_FAIL=0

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
    if restore_stage "$s"; then
        STAGES_OK=$(( STAGES_OK + 1 ))
    else
        STAGES_FAIL=$(( STAGES_FAIL + 1 ))
    fi
done

log "restore_dataset.sh complete. Stages OK: $STAGES_OK, Failed: $STAGES_FAIL"
if (( STAGES_FAIL > 0 )); then
    exit 1
fi
