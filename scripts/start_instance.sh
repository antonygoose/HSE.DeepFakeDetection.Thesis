#!/usr/bin/env bash
# start_instance.sh — start a stopped Vast.ai instance and re-run bootstrap.
#
# Usage:
#   bash scripts/start_instance.sh [--migrate]
#
# Options:
#   --migrate   If the instance is offline/destroyed, provision a new one
#               automatically (WARNING: /data will be empty on the new instance).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/_vastai_lib.sh"

MIGRATE=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --migrate) MIGRATE=1; shift ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

require_tools
load_env

echo "==> Checking instance ${INSTANCE_ID}..."
STATUS=$(vast_show_status)
echo "    Status: ${STATUS}"

case "${STATUS}" in
    running)
        echo "==> Instance is already running. Verifying SSH and re-running bootstrap..."
        wait_for_ssh
        run_bootstrap_on_instance
        ;;

    stopped)
        echo "==> Starting instance ${INSTANCE_ID}..."
        vastai start instance "${INSTANCE_ID}"
        echo "==> Waiting for instance to reach 'running' state..."
        for attempt in $(seq 1 30); do
            sleep 10
            STATUS=$(vast_show_status)
            echo "  attempt ${attempt}/30: status=${STATUS}"
            [[ "${STATUS}" == "running" ]] && break
        done
        if [[ "${STATUS}" != "running" ]]; then
            echo "ERROR: Instance did not reach 'running' within 5 minutes." >&2
            exit 1
        fi
        wait_for_ssh
        run_bootstrap_on_instance
        ;;

    offline|missing)
        echo ""
        echo "WARNING: Instance ${INSTANCE_ID} is ${STATUS}." >&2
        if [[ "${MIGRATE}" == "1" ]]; then
            echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!" >&2
            echo "!! --migrate: provisioning a NEW instance.                  !!" >&2
            echo "!! The /data volume from the old instance is GONE.          !!" >&2
            echo "!! You will need to re-download the dataset.                !!" >&2
            echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!" >&2
            echo ""
            # Archive the dead env file
            TS=$(date +%Y%m%dT%H%M%S)
            VASTAI_ENV_DEAD="${VASTAI_ENV_FILE}.dead-${TS}"
            mv "${VASTAI_ENV_FILE}" "${VASTAI_ENV_DEAD}"
            echo "==> Archived dead env to ${VASTAI_ENV_DEAD}"
            echo "==> Running create_instance.sh --auto..."
            bash "${SCRIPT_DIR}/create_instance.sh" --auto
        else
            echo "" >&2
            echo "The Vast.ai host is no longer available." >&2
            echo "Options:" >&2
            echo "  1. Re-run with --migrate to provision a new instance" >&2
            echo "     (WARNING: the old /data volume will be lost)." >&2
            echo "  2. Check the Vast.ai dashboard and wait for the host to" >&2
            echo "     recover, then try again." >&2
            echo "" >&2
            echo "  vastai show instance ${INSTANCE_ID}" >&2
            exit 3
        fi
        ;;

    *)
        echo "ERROR: Unrecognised instance status '${STATUS}'." >&2
        exit 1
        ;;
esac

echo ""
echo "==> Instance ${INSTANCE_ID} is ready."
echo "    SSH:  ssh -p ${SSH_PORT} root@${SSH_HOST}"
