#!/usr/bin/env bash
# run_experiment.sh — check out a commit and launch an experiment (or inference)
# on the remote Vast.ai instance.
#
# The script is mode-agnostic: it runs whatever entrypoint the config declares
# under experiment.entrypoint (default: python train.py).  Pass --cmd to
# override the entrypoint entirely, or use an inference config with
# experiment.entrypoint: "python predict.py".
#
# Usage:
#   bash scripts/run_experiment.sh \
#       --config  configs/ffpp_c23_visual_baseline.yaml \
#       --commit  <git-sha-or-HEAD> \
#       --exp-name exp_001 \
#       [--resume] \
#       [--cmd "python predict.py"] \
#       [--field key=value] ...
#
# Options:
#   --config   <path>    Relative path to YAML config (from repo root).
#   --commit   <sha>     Git commit SHA or HEAD.
#   --exp-name <name>    Experiment name; also the sub-directory under /data/runs/.
#   --resume             Append --resume /data/runs/<exp>/last.pt to the command.
#   --cmd      <cmd>     Override the entrypoint entirely (ignores experiment.entrypoint).
#   --field    key=value Extra metadata fields forwarded to record_run_meta.py (repeatable).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/_vastai_lib.sh"

# ── Argument parsing ──────────────────────────────────────────────────────────
CONFIG=""
COMMIT=""
EXP_NAME=""
RESUME=0
CMD_OVERRIDE=""
FIELD_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --config)   CONFIG="$2";       shift 2 ;;
        --commit)   COMMIT="$2";       shift 2 ;;
        --exp-name) EXP_NAME="$2";     shift 2 ;;
        --resume)   RESUME=1;          shift   ;;
        --cmd)      CMD_OVERRIDE="$2"; shift 2 ;;
        --field)    FIELD_ARGS+=("--field" "$2"); shift 2 ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

[[ -z "${CONFIG}" ]]   && { echo "ERROR: --config is required." >&2; exit 1; }
[[ -z "${COMMIT}" ]]   && { echo "ERROR: --commit is required." >&2; exit 1; }
[[ -z "${EXP_NAME}" ]] && { echo "ERROR: --exp-name is required." >&2; exit 1; }

require_tools
load_env

REPO_DIR="/data/repo"
RUN_DIR="/data/runs/${EXP_NAME}"
CONFIG_ON_INSTANCE="${REPO_DIR}/${CONFIG}"

# Resolve SHA if "HEAD" was passed (local resolution)
if [[ "${COMMIT}" == "HEAD" ]]; then
    COMMIT=$(git -C "$(cd "${SCRIPT_DIR}/.." && pwd)" rev-parse HEAD 2>/dev/null || echo "HEAD")
fi

echo "==> Instance: ${INSTANCE_ID} (${SSH_HOST}:${SSH_PORT})"
echo "    Config:   ${CONFIG}"
echo "    Commit:   ${COMMIT}"
echo "    Exp name: ${EXP_NAME}"

# ── 1. Checkout commit ────────────────────────────────────────────────────────
echo "==> Checking out ${COMMIT} on the instance..."
ssh_exec "cd ${REPO_DIR} && git fetch --all --prune && git checkout ${COMMIT}"

# ── 2. Create run directory and copy config ───────────────────────────────────
echo "==> Preparing run directory ${RUN_DIR}..."
ssh_exec "mkdir -p ${RUN_DIR} && cp ${CONFIG_ON_INSTANCE} ${RUN_DIR}/config.yaml"

# ── 3. Resolve entrypoint ─────────────────────────────────────────────────────
if [[ -n "${CMD_OVERRIDE}" ]]; then
    ENTRYPOINT="${CMD_OVERRIDE}"
else
    ENTRYPOINT=$(ssh_exec "python3 -c \"
import yaml, sys
try:
    cfg = yaml.safe_load(open('${CONFIG_ON_INSTANCE}')) or {}
    print(cfg.get('experiment', {}).get('entrypoint', 'python train.py'))
except Exception:
    print('python train.py')
\"" 2>/dev/null || echo "python train.py")
fi
echo "    Entrypoint: ${ENTRYPOINT}"

# ── 4. Write run_meta.json ────────────────────────────────────────────────────
echo "==> Writing run_meta.json..."
FIELD_STR=""
for arg in "${FIELD_ARGS[@]}"; do
    FIELD_STR="${FIELD_STR} ${arg}"
done

ssh_exec "IMAGE='${IMAGE}' python3 ${REPO_DIR}/scripts/record_run_meta.py \
    --config ${CONFIG_ON_INSTANCE} \
    --commit ${COMMIT} \
    --run-dir ${RUN_DIR} \
    ${FIELD_STR}"

# ── 5. Build the training/inference command ───────────────────────────────────
JOB_CMD="${ENTRYPOINT} --config ${CONFIG_ON_INSTANCE} --run-dir ${RUN_DIR}"
if [[ "${RESUME}" == "1" ]]; then
    LAST_PT="${RUN_DIR}/last.pt"
    JOB_CMD="${JOB_CMD} --resume ${LAST_PT}"
    echo "    Resume:   ${LAST_PT}"
fi

# ── 6. Launch in remote tmux session ─────────────────────────────────────────
TMUX_SESSION="exp_${EXP_NAME}"
echo "==> Launching job in remote tmux session '${TMUX_SESSION}'..."

# Kill any stale session with the same name before creating a new one
ssh_exec "tmux kill-session -t '${TMUX_SESSION}' 2>/dev/null || true"
ssh_exec "tmux new-session -d -s '${TMUX_SESSION}' \
    \"cd ${REPO_DIR} && ${JOB_CMD} 2>&1 | tee -a ${RUN_DIR}/job.log\""

echo ""
echo "==> Job running in tmux session '${TMUX_SESSION}' on the instance."
echo "    Tailing ${RUN_DIR}/job.log — Ctrl-C stops the tail, NOT the job."
echo "    To abort the job:  ssh -p ${SSH_PORT} root@${SSH_HOST} tmux kill-session -t ${TMUX_SESSION}"
echo ""

# ── 7. Stream logs back ───────────────────────────────────────────────────────
ssh_stream "tail -F ${RUN_DIR}/job.log" || true
