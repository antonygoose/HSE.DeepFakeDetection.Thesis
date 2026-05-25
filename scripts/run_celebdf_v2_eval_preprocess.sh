#!/usr/bin/env bash
# run_celebdf_v2_eval_preprocess.sh — Preprocess Celeb-DF v2 eval subset using
# the shared FF++ pipeline stages with live B2 backup.
#
# Prerequisite:
#   bash scripts/download_celebdf_v2_eval.sh
#
# Usage:
#   bash scripts/run_celebdf_v2_eval_preprocess.sh [options]
#
# Options:
#   --skip-download       Do not run download step
#   --skip-cleanup        Keep raw mp4 and extracted frames after backup
#   --data-root <dir>     Local data root (default: /data)
#   --repo-dir  <dir>     Repository root (default: /data/repo or script parent)
set -euo pipefail
IFS=$'\n\t'

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${REPO_DIR:-${SCRIPT_DIR}/..}"
DATA_ROOT="${DATA_ROOT:-/data}"
TAG="celebdf_v2_eval"
BACKUP_TAG="$TAG"
MANIFEST_PREFIX="$TAG"

SKIP_DOWNLOAD=0
SKIP_CLEANUP=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --skip-download) SKIP_DOWNLOAD=1; shift ;;
        --skip-cleanup)  SKIP_CLEANUP=1;  shift ;;
        --data-root)     DATA_ROOT="$2";  shift 2 ;;
        --repo-dir)      REPO_DIR="$2";   shift 2 ;;
        *) echo "ERROR: unknown option '$1'" >&2; exit 1 ;;
    esac
done

LOG_DIR="${DATA_ROOT}/runs/preprocess_${TAG}_$(date +%Y%m%dT%H%M%S)"
mkdir -p "$LOG_DIR" "${DATA_ROOT}/processed" "${DATA_ROOT}/au" "${DATA_ROOT}/manifests"
cd "$REPO_DIR"
export PYTHONPATH="${REPO_DIR}:${PYTHONPATH:-}"

export BACKUP_TAG DATA_ROOT

log() {
    printf '[%s] %s\n' "$(date -Is)" "$*" | tee -a "${LOG_DIR}/pipeline.log"
}

count_files() {
    local root="$1"
    local pattern="$2"
    if [[ -d "$root" ]]; then
        find "$root" -type f -name "$pattern" 2>/dev/null | wc -l
    else
        echo 0
    fi
}

RAW_ROOT="${DATA_ROOT}/raw/${TAG}"
FRAMES_ROOT="${DATA_ROOT}/processed/${TAG}_frames"
FACES_ROOT="${DATA_ROOT}/processed/${TAG}_faces_xception299"
AU_ROOT="${DATA_ROOT}/au/${TAG}"
SUBSET_FILE="${REPO_DIR}/data/celebdf_v2_eval_subset.txt"
SPLITS_DIR="${DATA_ROOT}/manifests/${TAG}/splits"

log "pipeline start; tag=${TAG}; logs=${LOG_DIR}"
log "preflight free space: $(df -h "${DATA_ROOT}" | awk 'NR==2{print $4}')"

if (( SKIP_DOWNLOAD == 0 )); then
    bash scripts/download_celebdf_v2_eval.sh \
        --subset "$SUBSET_FILE" \
        --output "$RAW_ROOT" \
        --data-root "$DATA_ROOT" \
        2>&1 | tee -a "${LOG_DIR}/download.log"
fi

python3 -m preprocessing.celebdf.build_splits_json \
    --subset "$SUBSET_FILE" \
    --out-dir "$SPLITS_DIR" \
    2>&1 | tee -a "${LOG_DIR}/splits.log"

bash scripts/preprocess_with_backup.sh \
    --stage frames \
    --tag "$TAG" \
    --backup-jobs 4 \
    --data-root "$DATA_ROOT" \
    --manifest-prefix "$MANIFEST_PREFIX" \
    -- \
    python preprocessing/extract_frames.py \
        "$RAW_ROOT" "$FRAMES_ROOT" \
        --every-n 10 \
        --metadata-csv "${DATA_ROOT}/manifests/${TAG}_frames.csv" \
        --metadata-fn celebdf \
    2>&1 | tee -a "${LOG_DIR}/frames.log"

bash scripts/preprocess_with_backup.sh \
    --stage faces \
    --tag "$TAG" \
    --backup-jobs 4 \
    --data-root "$DATA_ROOT" \
    --manifest-prefix "$MANIFEST_PREFIX" \
    -- \
    python preprocessing/detect_align_faces.py \
        "$FRAMES_ROOT" "$FACES_ROOT" \
        --report-csv "${DATA_ROOT}/manifests/${TAG}_face_report.csv" \
        --summary-json "${DATA_ROOT}/manifests/${TAG}_face_summary.json" \
    2>&1 | tee -a "${LOG_DIR}/faces.log"

python preprocessing/repair_face_report.py \
    --frame-metadata "${DATA_ROOT}/manifests/${TAG}_frames.csv" \
    --face-root "$FACES_ROOT" \
    --input-report "${DATA_ROOT}/manifests/${TAG}_face_report.csv" \
    --output-csv "${DATA_ROOT}/manifests/${TAG}_face_report.csv" \
    --summary-json "${DATA_ROOT}/manifests/${TAG}_face_report_repair_summary.json" \
    2>&1 | tee -a "${LOG_DIR}/face_report_repair.log"

bash scripts/preprocess_with_backup.sh \
    --stage au \
    --tag "$TAG" \
    --backup-jobs 4 \
    --data-root "$DATA_ROOT" \
    --manifest-prefix "$MANIFEST_PREFIX" \
    -- \
    python preprocessing/extract_au.py \
        "$FACES_ROOT" "$AU_ROOT" \
        --batch-size 64 --num-workers 4 --output-size 299 \
    2>&1 | tee -a "${LOG_DIR}/au.log"

python preprocessing/build_manifests.py \
    --frame-metadata "${DATA_ROOT}/manifests/${TAG}_frames.csv" \
    --face-report "${DATA_ROOT}/manifests/${TAG}_face_report.csv" \
    --au-root "$AU_ROOT" \
    --face-root "$FACES_ROOT" \
    --manifest-root "${DATA_ROOT}/manifests" \
    --output-prefix "$TAG" \
    --splits-dir "$SPLITS_DIR" \
    --clip-length 16 --stride 16 --use-delta-au \
    2>&1 | tee -a "${LOG_DIR}/manifests.log"

bash scripts/backup_dataset.sh \
    --tag "$TAG" \
    --stage manifests \
    --manifest-prefix "$MANIFEST_PREFIX" \
    --jobs 8 \
    --data-root "$DATA_ROOT" \
    2>&1 | tee -a "${LOG_DIR}/backup_manifests.log"

bash scripts/backup_dataset.sh \
    --tag "$TAG" \
    --stage faces \
    --jobs 8 \
    --data-root "$DATA_ROOT" \
    2>&1 | tee -a "${LOG_DIR}/backup_faces.log"

bash scripts/backup_dataset.sh \
    --tag "$TAG" \
    --stage au \
    --jobs 8 \
    --data-root "$DATA_ROOT" \
    2>&1 | tee -a "${LOG_DIR}/backup_au.log"

if (( SKIP_CLEANUP == 0 )); then
    log "cleanup: removing raw videos and extracted frames after backup"
    rm -rf "$RAW_ROOT" "$FRAMES_ROOT"
fi

log "final counts: raw=$(count_files "$RAW_ROOT" '*.mp4') frames=$(count_files "$FRAMES_ROOT" '*.png') faces=$(count_files "$FACES_ROOT" '*.png') au=$(count_files "$AU_ROOT" '*.csv')"
log "test manifest: ${DATA_ROOT}/manifests/${TAG}_test.csv"
log "pipeline complete"
