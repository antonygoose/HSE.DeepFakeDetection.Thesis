#!/usr/bin/env bash
# _vastai_lib.sh — shared helpers for Vast.ai lifecycle scripts.
# SOURCE this file; do NOT execute it directly.
#
# Usage in every lifecycle script:
#   source "$(dirname "$0")/_vastai_lib.sh"
#   require_tools
#   load_env

# Path to the state file, relative to repo root (one level up from scripts/).
VASTAI_ENV_FILE="${VASTAI_ENV_FILE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/.vastai_env}"

# ── load_env ─────────────────────────────────────────────────────────────────
# Source .vastai_env and assert the required variables are present.
load_env() {
    if [[ ! -f "${VASTAI_ENV_FILE}" ]]; then
        echo "ERROR: ${VASTAI_ENV_FILE} not found." >&2
        echo "       Run scripts/create_instance.sh first." >&2
        exit 1
    fi
    # shellcheck disable=SC1090
    source "${VASTAI_ENV_FILE}"
    local missing=()
    for var in INSTANCE_ID SSH_HOST SSH_PORT IMAGE; do
        [[ -n "${!var:-}" ]] || missing+=("$var")
    done
    if [[ ${#missing[@]} -gt 0 ]]; then
        echo "ERROR: .vastai_env is missing: ${missing[*]}" >&2
        exit 1
    fi
}

# ── require_tools ─────────────────────────────────────────────────────────────
# Assert that all external binaries used by the lifecycle scripts are on PATH.
# Pass additional tool names as arguments to extend the default set.
require_tools() {
    local missing=()
    for tool in vastai ssh rsync python3 "$@"; do
        command -v "${tool}" >/dev/null 2>&1 || missing+=("${tool}")
    done
    if [[ ${#missing[@]} -gt 0 ]]; then
        echo "ERROR: required tools not found in PATH: ${missing[*]}" >&2
        echo "       Install them and try again." >&2
        exit 1
    fi
}

# ── SSH helpers ───────────────────────────────────────────────────────────────
# Common SSH options reused across helpers.
_SSH_OPTS=(-o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=10)

# ssh_exec <cmd> — run a non-interactive command on the instance.
ssh_exec() {
    ssh "${_SSH_OPTS[@]}" -p "${SSH_PORT}" "root@${SSH_HOST}" "$@"
}

# ssh_stream <cmd> — allocate a pseudo-TTY; use for log tailing and tmux attach.
ssh_stream() {
    ssh -tt "${_SSH_OPTS[@]}" -p "${SSH_PORT}" "root@${SSH_HOST}" "$@"
}

# ── wait_for_ssh ──────────────────────────────────────────────────────────────
# Poll until SSH becomes reachable or give up after MAX_TRIES attempts.
wait_for_ssh() {
    local max_tries="${1:-60}"
    local interval=5
    echo "Waiting for SSH on ${SSH_HOST}:${SSH_PORT}..."
    local i=0
    until ssh "${_SSH_OPTS[@]}" -p "${SSH_PORT}" "root@${SSH_HOST}" true 2>/dev/null; do
        i=$(( i + 1 ))
        if (( i >= max_tries )); then
            echo "ERROR: SSH never became reachable after $(( max_tries * interval ))s." >&2
            exit 1
        fi
        printf "  attempt %d/%d — retrying in %ds...\n" "${i}" "${max_tries}" "${interval}"
        sleep "${interval}"
    done
    echo "SSH is up."
}

# ── vast_show_status ──────────────────────────────────────────────────────────
# Print the simplified status of the instance stored in INSTANCE_ID.
# Outputs one of: running | stopped | offline | missing
vast_show_status() {
    local raw
    raw=$(vastai show instance "${INSTANCE_ID}" --raw 2>/dev/null) || true

    if [[ -z "${raw}" ]] || echo "${raw}" | grep -qi "not found\|error"; then
        echo "missing"
        return
    fi

    local actual_status
    actual_status=$(echo "${raw}" | python3 -c "
import sys, json
try:
    data = json.load(sys.stdin)
    # Vast returns a list when querying a single instance via 'show instance'
    if isinstance(data, list):
        data = data[0] if data else {}
    status = data.get('actual_status', data.get('status', 'unknown'))
    print(status.lower())
except Exception:
    print('unknown')
" 2>/dev/null) || actual_status="unknown"

    case "${actual_status}" in
        running)  echo "running"  ;;
        stopped)  echo "stopped"  ;;
        offline|exited|destroyed|unknown) echo "offline" ;;
        *)        echo "offline"  ;;
    esac
}

# ── run_bootstrap_on_instance ────────────────────────────────────────────────
# Copy the bootstrap script to the instance and execute it, forwarding
# REPO_URL and B2 credentials so the instance gets the full environment.
run_bootstrap_on_instance() {
    local repo_url="${REPO_URL:-}"
    echo "==> Uploading and running bootstrap_vast.sh on instance..."
    local script_dir
    script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    scp "${_SSH_OPTS[@]}" -P "${SSH_PORT}" \
        "${script_dir}/bootstrap_vast.sh" "root@${SSH_HOST}:/tmp/bootstrap_vast.sh"

    # Build env prefix: only include vars that are actually set in this shell
    local env_prefix="REPO_URL='${repo_url}'"
    [[ -n "${B2_ACCOUNT_ID:-}" ]]      && env_prefix="${env_prefix} B2_ACCOUNT_ID='${B2_ACCOUNT_ID}'"
    [[ -n "${B2_APPLICATION_KEY:-}" ]] && env_prefix="${env_prefix} B2_APPLICATION_KEY='${B2_APPLICATION_KEY}'"
    [[ -n "${B2_BUCKET:-}" ]]          && env_prefix="${env_prefix} B2_BUCKET='${B2_BUCKET}'"
    [[ -n "${BACKUP_TAG:-}" ]]         && env_prefix="${env_prefix} BACKUP_TAG='${BACKUP_TAG}'"
    [[ -n "${WANDB_API_KEY:-}" ]]      && env_prefix="${env_prefix} WANDB_API_KEY='${WANDB_API_KEY}'"

    ssh_exec "env ${env_prefix} bash /tmp/bootstrap_vast.sh"
}

# ── ssh_run_remote_script ─────────────────────────────────────────────────────
# scp a local script to the instance and execute it with optional args.
# Usage: ssh_run_remote_script <local_script_path> [arg1 arg2 ...]
ssh_run_remote_script() {
    local local_script="$1"; shift
    local remote_path="/tmp/$(basename "${local_script}")"
    scp "${_SSH_OPTS[@]}" -P "${SSH_PORT}" \
        "${local_script}" "root@${SSH_HOST}:${remote_path}"
    ssh_exec "bash ${remote_path} $*"
}
