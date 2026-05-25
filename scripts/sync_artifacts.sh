#!/usr/bin/env bash
# sync_artifacts.sh — pull lightweight artifacts from a remote run directory
# to the local outputs/runs/<exp>/ directory.
#
# What is pulled (training and inference runs):
#   Checkpoints: best.pt, last.pt
#   Frozen models: au_tcn_frozen.pt
#   Metadata:    run_meta.json, config.yaml, metrics.json, job.log
#   Generic:     *.csv at the run root
#   Inference:   predictions.csv, predictions.jsonl, predictions/ subtree
#   Visual:      features/ subtree with exported embedding .npz files
#   Plots:       plots/ subtree with lightweight diagnostic PNGs
#
# What is NOT pulled:
#   epoch_*.pt or any other per-epoch checkpoint dumps
#   Large binary files that are not in the allow-list above
#
# Usage:
#   bash scripts/sync_artifacts.sh --exp <exp-name> [--all-checkpoints]
#
# Options:
#   --exp <name>         Experiment name (sub-directory under /data/runs/).
#   --all-checkpoints    Also sync epoch_*.pt files (use sparingly).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
source "${SCRIPT_DIR}/_vastai_lib.sh"

EXP_NAME=""
ALL_CHECKPOINTS=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --exp)              EXP_NAME="$2"; shift 2 ;;
        --all-checkpoints)  ALL_CHECKPOINTS=1; shift ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

[[ -z "${EXP_NAME}" ]] && { echo "ERROR: --exp is required." >&2; exit 1; }

require_tools
load_env

REMOTE_RUN="root@${SSH_HOST}:/data/runs/${EXP_NAME}/"
LOCAL_RUN="${REPO_ROOT}/outputs/runs/${EXP_NAME}/"
mkdir -p "${LOCAL_RUN}"

echo "==> Syncing artifacts for experiment '${EXP_NAME}'..."
echo "    From: ${REMOTE_RUN}"
echo "    To:   ${LOCAL_RUN}"

# Build the rsync filter.  rsync --filter rules are evaluated top-down;
# the first matching rule wins.  We protect directories we may want to
# descend into ('+ */') before applying exclusions.
FILTER_ARGS=(
    # Allow directory traversal
    "--filter=+ */"

    # Checkpoints
    "--filter=+ best.pt"
    "--filter=+ last.pt"
    "--filter=+ au_tcn_frozen.pt"
)

if [[ "${ALL_CHECKPOINTS}" == "1" ]]; then
    FILTER_ARGS+=("--filter=+ epoch_*.pt")
fi

FILTER_ARGS+=(
    # Metadata and logs
    "--filter=+ run_meta.json"
    "--filter=+ config.yaml"
    "--filter=+ metrics.json"
    "--filter=+ job.log"

    # Generic small files at run root
    "--filter=+ *.csv"
    "--filter=+ *.json"
    "--filter=+ *.yaml"
    "--filter=+ *.yml"
    "--filter=+ *.txt"
    "--filter=+ *.md"

    # Inference outputs
    "--filter=+ predictions.csv"
    "--filter=+ predictions.jsonl"
    "--filter=+ predictions/**"

    # Feature exports for fusion
    "--filter=+ features/**"
    "--filter=+ *.npz"

    # Diagnostic plots
    "--filter=+ plots/**"
    "--filter=+ *.png"

    # Exclude everything else (large binaries, per-epoch dumps, etc.)
    "--filter=- *"
)

rsync -avz \
    -e "ssh -p ${SSH_PORT} -o StrictHostKeyChecking=accept-new -o BatchMode=yes" \
    "${FILTER_ARGS[@]}" \
    "${REMOTE_RUN}" \
    "${LOCAL_RUN}"

echo ""
echo "==> Sync complete: ${LOCAL_RUN}"
