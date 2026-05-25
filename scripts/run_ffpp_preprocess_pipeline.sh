#!/usr/bin/env bash
set -euo pipefail
IFS=$'\n\t'

REPO_DIR="${REPO_DIR:-/data/repo}"
DATA_ROOT="${DATA_ROOT:-/data}"
TAG="${BACKUP_TAG:-ffpp_c23}"
BACKUP_REMOTE="${BACKUP_REMOTE:-b2}"
BACKUP_BUCKET="${BACKUP_BUCKET:?BACKUP_BUCKET is required}"
LOG_DIR="${DATA_ROOT}/runs/preprocess_${TAG}_$(date +%Y%m%dT%H%M%S)"
AU_SHARDS="${AU_SHARDS:-4}"
RAW_PARALLEL="${RAW_PARALLEL:-2}"
RAW_WORKERS="${RAW_WORKERS:-8}"

mkdir -p "$LOG_DIR" "${DATA_ROOT}/raw/ffpp" "${DATA_ROOT}/processed" "${DATA_ROOT}/au" "${DATA_ROOT}/manifests"
cd "$REPO_DIR"

export BACKUP_REMOTE BACKUP_BUCKET BACKUP_TAG="$TAG" DATA_ROOT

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

raw_dataset_dir() {
    case "$1" in
        original) echo "${DATA_ROOT}/raw/ffpp/original_sequences/youtube/c23/videos" ;;
        Deepfakes) echo "${DATA_ROOT}/raw/ffpp/manipulated_sequences/Deepfakes/c23/videos" ;;
        Face2Face) echo "${DATA_ROOT}/raw/ffpp/manipulated_sequences/Face2Face/c23/videos" ;;
        FaceSwap) echo "${DATA_ROOT}/raw/ffpp/manipulated_sequences/FaceSwap/c23/videos" ;;
        NeuralTextures) echo "${DATA_ROOT}/raw/ffpp/manipulated_sequences/NeuralTextures/c23/videos" ;;
        *) return 1 ;;
    esac
}

raw_dataset_count() {
    local dir
    dir="$(raw_dataset_dir "$1")"
    find "$dir" -maxdepth 1 -type f -name '*.mp4' 2>/dev/null | wc -l
}

run_raw_downloads() {
    local datasets=(original Deepfakes Face2Face FaceSwap NeuralTextures)

    for attempt in $(seq 1 20); do
        local pending_datasets=()

        for dataset in "${datasets[@]}"; do
            local have
            have="$(raw_dataset_count "$dataset")"
            if (( have >= 1000 )); then
                log "raw complete: ${dataset} (${have}/1000)"
                continue
            fi

            pending_datasets+=("$dataset")
        done

        if (( ${#pending_datasets[@]} == 0 )); then
            log "all raw datasets complete"
            return 0
        fi

        local batch=()
        for dataset in "${pending_datasets[@]}"; do
            batch+=("$dataset")
            if (( ${#batch[@]} < RAW_PARALLEL )); then
                continue
            fi
            run_raw_batch "$attempt" "${batch[@]}"
            batch=()
        done

        if (( ${#batch[@]} > 0 )); then
            run_raw_batch "$attempt" "${batch[@]}"
        fi

        log "raw attempt ${attempt} complete; retrying missing files if any"
    done

    log "raw did not reach 1000 files per dataset after retry budget"
    return 1
}

run_raw_batch() {
    local attempt="$1"
    shift
    local sessions=()

    for dataset in "$@"; do
        local have
        local session="ffpp_raw_${dataset}"
        have="$(raw_dataset_count "$dataset")"
        sessions+=("$session")
        tmux kill-session -t "$session" 2>/dev/null || true
        log "starting raw download attempt ${attempt}: ${dataset} (${have}/1000 present; workers=${RAW_WORKERS})"
        tmux new-session -d -s "$session" \
            "cd '$REPO_DIR' && set -o pipefail; rc=1; for server in EU2 CA EU; do echo \"==> trying server=\$server dataset=${dataset} attempt=${attempt}\" | tee -a '${LOG_DIR}/raw_${dataset}.log'; python FaceForensicUpload.py '${DATA_ROOT}/raw/ffpp' -d '${dataset}' -c c23 -t videos --yes --workers '${RAW_WORKERS}' --server \"\$server\" >> '${LOG_DIR}/raw_${dataset}.log' 2>&1 && rc=0 && break; rc=\$?; echo \"==> failed server=\$server dataset=${dataset} attempt=${attempt} exit=\$rc\" | tee -a '${LOG_DIR}/raw_${dataset}.log'; sleep 60; done; printf '%s' \"\$rc\" > '${LOG_DIR}/raw_${dataset}.exit'; exit \"\$rc\""
    done

    for session in "${sessions[@]}"; do
        while tmux has-session -t "$session" 2>/dev/null; do
            sleep 60
        done
        local dataset="${session#ffpp_raw_}"
        local exit_file="${LOG_DIR}/raw_${dataset}.exit"
        local code="missing"
        local have
        [[ -f "$exit_file" ]] && code="$(cat "$exit_file")"
        have="$(raw_dataset_count "$dataset")"
        log "raw download finished: ${dataset}, exit=${code}, present=${have}/1000"
    done
}

run_au_shards_with_backup() {
    local sessions=()
    local backup_session="ffpp_backup_au"

    tmux kill-session -t "$backup_session" 2>/dev/null || true
    tmux new-session -d -s "$backup_session" \
        "cd '$REPO_DIR' && while :; do bash scripts/backup_dataset.sh --tag '$TAG' --stage au --jobs 4 --data-root '$DATA_ROOT' >> '${LOG_DIR}/backup_au_loop.log' 2>&1 || true; sleep 300; done"

    for shard in $(seq 0 $((AU_SHARDS - 1))); do
        local session="ffpp_au_${shard}"
        sessions+=("$session")
        tmux kill-session -t "$session" 2>/dev/null || true
        log "starting AU shard ${shard}/${AU_SHARDS}"
        tmux new-session -d -s "$session" \
            "cd '$REPO_DIR' && python preprocessing/extract_au.py '${DATA_ROOT}/processed/${TAG}_faces_xception299' '${DATA_ROOT}/au/${TAG}' --batch-size 64 --num-workers 0 --output-size 299 --num-shards '$AU_SHARDS' --shard '$shard' > '${LOG_DIR}/au_shard_${shard}.log' 2>&1; printf '%s' \\$? > '${LOG_DIR}/au_shard_${shard}.exit'"
    done

    local failed=0
    for session in "${sessions[@]}"; do
        while tmux has-session -t "$session" 2>/dev/null; do
            sleep 60
        done
        local shard="${session#ffpp_au_}"
        local exit_file="${LOG_DIR}/au_shard_${shard}.exit"
        local code="missing"
        [[ -f "$exit_file" ]] && code="$(cat "$exit_file")"
        log "AU shard finished: ${shard}, exit=${code}"
        [[ "$code" == "0" ]] || failed=1
    done

    tmux kill-session -t "$backup_session" 2>/dev/null || true
    bash scripts/backup_dataset.sh --tag "$TAG" --stage au --jobs 4 --data-root "$DATA_ROOT" | tee -a "${LOG_DIR}/backup_au_final.log" || true

    if [[ "$failed" != 0 ]]; then
        log "one or more AU shards failed"
        return 1
    fi
}

log "pipeline start; logs=${LOG_DIR}"
log "preflight: raw=$(count_files "${DATA_ROOT}/raw/ffpp" '*.mp4') frames=$(count_files "${DATA_ROOT}/processed/${TAG}_frames" '*.png') faces=$(count_files "${DATA_ROOT}/processed/${TAG}_faces_xception299" '*.png') au=$(count_files "${DATA_ROOT}/au/${TAG}" '*.csv')"

run_raw_downloads
log "raw count after download: $(count_files "${DATA_ROOT}/raw/ffpp" '*.mp4')"
bash scripts/backup_dataset.sh --tag "$TAG" --stage raw --jobs "$(nproc)" --data-root "$DATA_ROOT" | tee -a "${LOG_DIR}/backup_raw.log"

bash scripts/preprocess_with_backup.sh --stage frames --tag "$TAG" --backup-jobs 4 --data-root "$DATA_ROOT" -- \
    python preprocessing/extract_frames.py \
        "${DATA_ROOT}/raw/ffpp" "${DATA_ROOT}/processed/${TAG}_frames" \
        --every-n 10 --metadata-csv "${DATA_ROOT}/manifests/${TAG}_frames.csv" \
    2>&1 | tee -a "${LOG_DIR}/frames.log"

bash scripts/preprocess_with_backup.sh --stage faces --tag "$TAG" --backup-jobs 4 --data-root "$DATA_ROOT" -- \
    python preprocessing/detect_align_faces.py \
        "${DATA_ROOT}/processed/${TAG}_frames" \
        "${DATA_ROOT}/processed/${TAG}_faces_xception299" \
        --report-csv "${DATA_ROOT}/manifests/${TAG}_face_report.csv" \
        --summary-json "${DATA_ROOT}/manifests/${TAG}_face_summary.json" \
    2>&1 | tee -a "${LOG_DIR}/faces.log"

python preprocessing/repair_face_report.py \
    --frame-metadata "${DATA_ROOT}/manifests/${TAG}_frames.csv" \
    --face-root "${DATA_ROOT}/processed/${TAG}_faces_xception299" \
    --input-report "${DATA_ROOT}/manifests/${TAG}_face_report.csv" \
    --output-csv "${DATA_ROOT}/manifests/${TAG}_face_report.csv" \
    --summary-json "${DATA_ROOT}/manifests/${TAG}_face_report_repair_summary.json" \
    2>&1 | tee -a "${LOG_DIR}/face_report_repair.log"

run_au_shards_with_backup

python preprocessing/build_manifests.py \
    --frame-metadata "${DATA_ROOT}/manifests/${TAG}_frames.csv" \
    --face-report    "${DATA_ROOT}/manifests/${TAG}_face_report.csv" \
    --au-root        "${DATA_ROOT}/au/${TAG}" \
    --face-root      "${DATA_ROOT}/processed/${TAG}_faces_xception299" \
    --manifest-root  "${DATA_ROOT}/manifests" \
    --output-prefix  "$TAG" \
    --clip-length 16 --stride 16 --use-delta-au \
    2>&1 | tee -a "${LOG_DIR}/manifests.log"

bash scripts/backup_dataset.sh --tag "$TAG" --stage manifests --jobs 8 --data-root "$DATA_ROOT" | tee -a "${LOG_DIR}/backup_manifests.log"
bash scripts/backup_dataset.sh --tag "$TAG" --stage all --jobs 8 --data-root "$DATA_ROOT" | tee -a "${LOG_DIR}/backup_all_final.log"

log "final counts: raw=$(count_files "${DATA_ROOT}/raw/ffpp" '*.mp4') frames=$(count_files "${DATA_ROOT}/processed/${TAG}_frames" '*.png') faces=$(count_files "${DATA_ROOT}/processed/${TAG}_faces_xception299" '*.png') au=$(count_files "${DATA_ROOT}/au/${TAG}" '*.csv')"
log "pipeline complete"
