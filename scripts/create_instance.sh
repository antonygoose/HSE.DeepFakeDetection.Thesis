#!/usr/bin/env bash
# create_instance.sh — provision a new Vast.ai GPU instance.
#
# Usage:
#   bash scripts/create_instance.sh [options]
#
# Options:
#   --gpu <name>    GPU filter string (default: "RTX 4090")
#   --disk <gb>     Minimum disk in GB (default: 250)
#   --image <ref>   Docker image to use (default: pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime)
#   --auto          Non-interactive: pick cheapest matching offer automatically
#   --repo <url>    Git repo to clone on the instance (default: origin remote of this repo)
#
# Required env:
#   VASTAI_API_KEY or already set via `vastai set api-key`
#   WANDB_API_KEY       (optional but recommended; forwarded to the instance)
#   B2_ACCOUNT_ID       Backblaze B2 account ID  (forwarded for rclone config)
#   B2_APPLICATION_KEY  Backblaze B2 application key
#   B2_BUCKET           Backblaze B2 bucket name
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
source "${SCRIPT_DIR}/_vastai_lib.sh"

# ── Defaults ──────────────────────────────────────────────────────────────────
GPU_FILTER="RTX 4090"
DISK_GB=250
IMAGE="pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime"
AUTO=0
REPO_URL="${REPO_URL:-}"
REPO_URL_EXPLICIT=0

# ── Argument parsing ──────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpu)   GPU_FILTER="$2";  shift 2 ;;
        --disk)  DISK_GB="$2";     shift 2 ;;
        --image) IMAGE="$2";       shift 2 ;;
        --repo)  REPO_URL="$2"; REPO_URL_EXPLICIT=1; shift 2 ;;
        --auto)  AUTO=1;           shift   ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

# Resolve repo URL from git remote if not explicitly provided
if [[ -z "${REPO_URL}" ]]; then
    REPO_URL="$(git -C "${REPO_ROOT}" remote get-url origin 2>/dev/null || true)"
fi

# A fresh Vast container has no GitHub private key. For the default repo URL,
# prefer anonymous HTTPS when the local origin is an SSH GitHub remote.
if [[ "${REPO_URL_EXPLICIT}" == "0" && "${REPO_URL}" =~ ^git@github\.com:(.+)$ ]]; then
    REPO_URL="https://github.com/${BASH_REMATCH[1]}"
    echo "==> Using HTTPS clone URL for Vast bootstrap: ${REPO_URL}"
elif [[ "${REPO_URL_EXPLICIT}" == "0" && "${REPO_URL}" =~ ^ssh://git@github\.com/(.+)$ ]]; then
    REPO_URL="https://github.com/${BASH_REMATCH[1]}"
    echo "==> Using HTTPS clone URL for Vast bootstrap: ${REPO_URL}"
fi

require_tools

# ── 1. SSH key setup ──────────────────────────────────────────────────────────
SSH_KEY="${HOME}/.ssh/id_ed25519"
if [[ ! -f "${SSH_KEY}" ]]; then
    echo "==> No SSH key found at ${SSH_KEY}, generating one..."
    ssh-keygen -t ed25519 -N "" -f "${SSH_KEY}"
fi
SSH_PUB="$(cat "${SSH_KEY}.pub")"

echo "==> Registering SSH public key with Vast.ai (idempotent)..."
# vastai create ssh-key is idempotent — duplicate keys are silently ignored
vastai create ssh-key "${SSH_PUB}" 2>/dev/null || true

# ── 2. Find offers with progressive relaxation ────────────────────────────────
echo "==> Searching for GPU offers (GPU='${GPU_FILTER}', disk>=${DISK_GB}GB)..."

search_offers() {
    local gpu_expr="$1"
    local verified="$2"
    local gpu_safe="${gpu_expr// /_}"   # vastai treats spaces as token separators
    local query="gpu_name=${gpu_safe} disk_space>=${DISK_GB} reliability>0.90 cuda_vers>=12.0 rentable=True"
    [[ "${verified}" == "true" ]] && query="${query} verified=True"
    vastai search offers "${query}" --raw --limit 20 2>/dev/null || echo "[]"
}

parse_offers() {
    # python3 - <<'HEREDOC' would redirect python's stdin to the heredoc,
    # making sys.stdin empty when this function is called from a pipe.
    # Write the script to a temp file so python reads JSON from the pipe.
    local _tmp_py
    _tmp_py=$(mktemp /tmp/vastai_parse_XXXXXX.py)
    cat > "${_tmp_py}" <<'PY'
import sys, json
data = json.load(sys.stdin)
if not isinstance(data, list):
    data = []
# Sort by dph_base (price per hour) ascending, filter valid entries
offers = [o for o in data if o.get("dph_base") and o.get("id")]
offers.sort(key=lambda o: o["dph_base"])
for o in offers[:5]:
    print(f"{o['id']}\t${o['dph_base']:.3f}/hr\t{o.get('gpu_name','?')}\t"
          f"{o.get('gpu_ram','?')}GB VRAM\t{o.get('disk_space','?'):.0f}GB disk\t"
          f"reliability={o.get('reliability2',o.get('reliability','?')):.2f}")
PY
    python3 "${_tmp_py}"; rm -f "${_tmp_py}"
}

OFFER_LIST=""
# Tier 1: exact GPU, verified
RAW=$(search_offers "${GPU_FILTER}" "true")
OFFER_LIST=$(echo "${RAW}" | parse_offers)

# Tier 2: exact GPU, drop verified
if [[ -z "${OFFER_LIST}" ]]; then
    echo "  Tier 1 (verified) found nothing — relaxing to unverified..."
    RAW=$(search_offers "${GPU_FILTER}" "false")
    OFFER_LIST=$(echo "${RAW}" | parse_offers)
fi

# Tier 3: fallback GPU list
if [[ -z "${OFFER_LIST}" ]]; then
    FALLBACK="RTX_4090 RTX_3090 RTX_A6000 RTX_4080"
    echo "  Tier 2 found nothing — trying fallback GPUs: ${FALLBACK}..."
    for gpu in ${FALLBACK}; do
        RAW=$(search_offers "${gpu}" "false")
        OFFER_LIST=$(echo "${RAW}" | parse_offers)
        [[ -n "${OFFER_LIST}" ]] && break
    done
fi

if [[ -z "${OFFER_LIST}" ]]; then
    echo "ERROR: No matching offers found." >&2
    echo "       Try relaxing --gpu or --disk, or check Vast.ai marketplace." >&2
    exit 2
fi

echo ""
echo "Available offers (top 5 cheapest):"
echo "-----------------------------------------------------------------------"
echo "  IDX  ID          PRICE      GPU              VRAM    DISK  RELIABILITY"
echo "-----------------------------------------------------------------------"
i=1
while IFS= read -r line; do
    printf "  [%d]  %s\n" "${i}" "${line}"
    i=$(( i + 1 ))
done <<< "${OFFER_LIST}"
echo "-----------------------------------------------------------------------"

# ── 3. Select offer ───────────────────────────────────────────────────────────
if [[ "${AUTO}" == "1" ]]; then
    CHOSEN_ID=$(echo "${OFFER_LIST}" | head -1 | awk '{print $1}')
    echo "==> Auto-selecting cheapest offer: ${CHOSEN_ID}"
else
    read -r -p "Enter offer index [1]: " IDX
    IDX="${IDX:-1}"
    CHOSEN_ID=$(echo "${OFFER_LIST}" | sed -n "${IDX}p" | awk '{print $1}')
    if [[ -z "${CHOSEN_ID}" ]]; then
        echo "ERROR: Invalid selection." >&2
        exit 1
    fi
fi

# ── 4. Create instance ────────────────────────────────────────────────────────
echo "==> Creating instance from offer ${CHOSEN_ID}..."
WANDB_KEY="${WANDB_API_KEY:-}"
ENV_ARGS=""
[[ -n "${WANDB_KEY}" ]]             && ENV_ARGS="-e WANDB_API_KEY=${WANDB_KEY}"
[[ -n "${REPO_URL}" ]]              && ENV_ARGS="${ENV_ARGS} -e REPO_URL=${REPO_URL}"
[[ -n "${B2_ACCOUNT_ID:-}" ]]       && ENV_ARGS="${ENV_ARGS} -e B2_ACCOUNT_ID=${B2_ACCOUNT_ID}"
[[ -n "${B2_APPLICATION_KEY:-}" ]]  && ENV_ARGS="${ENV_ARGS} -e B2_APPLICATION_KEY=${B2_APPLICATION_KEY}"
[[ -n "${B2_BUCKET:-}" ]]           && ENV_ARGS="${ENV_ARGS} -e B2_BUCKET=${B2_BUCKET}"
[[ -n "${BACKUP_TAG:-}" ]]          && ENV_ARGS="${ENV_ARGS} -e BACKUP_TAG=${BACKUP_TAG}"

CREATE_OUT=$(vastai create instance "${CHOSEN_ID}" \
    --image "${IMAGE}" \
    --disk "${DISK_GB}" \
    --env "${ENV_ARGS}" \
    --raw)

INSTANCE_ID=$(echo "${CREATE_OUT}" | python3 -c "
import sys, json
try:
    d = json.load(sys.stdin)
    print(d.get('new_contract', d.get('id', '')))
except Exception:
    print('')
")

if [[ -z "${INSTANCE_ID}" ]]; then
    echo "ERROR: Failed to parse instance ID from Vast.ai response:" >&2
    echo "${CREATE_OUT}" >&2
    exit 1
fi
echo "==> Instance created: ${INSTANCE_ID}"

# ── 5. Wait for instance to become running ────────────────────────────────────
echo "==> Waiting for instance to reach 'running' state..."
for attempt in $(seq 1 30); do
    STATUS=$(vastai show instance "${INSTANCE_ID}" --raw 2>/dev/null \
        | python3 -c "
import sys, json
try:
    d = json.load(sys.stdin)
    if isinstance(d, list): d = d[0] if d else {}
    print(d.get('actual_status', d.get('status','')).lower())
except: print('')
" 2>/dev/null || echo "")
    echo "  attempt ${attempt}/30: status=${STATUS}"
    if [[ "${STATUS}" == "running" ]]; then break; fi
    sleep 10
done
if [[ "${STATUS}" != "running" ]]; then
    echo "ERROR: Instance did not reach 'running' within 5 minutes." >&2
    exit 1
fi

# ── 6. Retrieve SSH connection details ────────────────────────────────────────
CONN=$(vastai show instance "${INSTANCE_ID}" --raw \
    | python3 -c "
import sys, json
try:
    d = json.load(sys.stdin)
    if isinstance(d, list): d = d[0] if d else {}
    host = d.get('ssh_host','')
    port = d.get('ssh_port', d.get('direct_port_start',''))
    print(f'{host} {port}')
except: print(' ')
")
SSH_HOST=$(echo "${CONN}" | awk '{print $1}')
SSH_PORT=$(echo "${CONN}" | awk '{print $2}')

if [[ -z "${SSH_HOST}" || -z "${SSH_PORT}" ]]; then
    echo "ERROR: Could not determine SSH connection details." >&2
    vastai show instance "${INSTANCE_ID}" --raw >&2
    exit 1
fi

# ── 7. Write .vastai_env ──────────────────────────────────────────────────────
ENV_FILE="${REPO_ROOT}/.vastai_env"
write_env_var() {
    printf "%s=%q\n" "$1" "$2"
}

{
    echo "# Generated by create_instance.sh — do not commit"
    write_env_var INSTANCE_ID "${INSTANCE_ID}"
    write_env_var SSH_HOST "${SSH_HOST}"
    write_env_var SSH_PORT "${SSH_PORT}"
    write_env_var IMAGE "${IMAGE}"
    write_env_var GPU_FILTER "${GPU_FILTER}"
    write_env_var DISK "${DISK_GB}"
    write_env_var REPO_URL "${REPO_URL}"
    # B2 backup vars (written only when present so the file stays usable without them)
    [[ -n "${B2_ACCOUNT_ID:-}" ]]      && write_env_var BACKUP_REMOTE "b2"
    [[ -n "${B2_BUCKET:-}" ]]          && write_env_var BACKUP_BUCKET "${B2_BUCKET}"
    [[ -n "${BACKUP_TAG:-}" ]]         && write_env_var BACKUP_TAG "${BACKUP_TAG}"
} > "${ENV_FILE}"
echo "==> Wrote ${ENV_FILE}"

# ── 8. Wait for SSH and run bootstrap ────────────────────────────────────────
wait_for_ssh
run_bootstrap_on_instance

echo ""
echo "==> Instance ${INSTANCE_ID} is ready."
echo "    SSH:  ssh -p ${SSH_PORT} root@${SSH_HOST}"
echo "    Stop: bash scripts/stop_instance.sh"
