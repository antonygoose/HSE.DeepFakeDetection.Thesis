#!/usr/bin/env bash
# stop_instance.sh — gracefully stop the Vast.ai instance.
#
# GPU billing stops immediately. The following are preserved on the
# persistent volume and will be available on the next start:
#   /data/raw          raw dataset videos
#   /data/processed    extracted frames and face crops
#   /data/au           OpenFace AU features
#   /data/manifests    train/val/test CSV manifests
#   /data/checkpoints  model checkpoints
#   /data/runs         experiment outputs and logs
#   /data/repo         cloned repository
#   /data/reference    reference repositories (e.g. Deepfake-Detection)
#
# Usage:
#   bash scripts/stop_instance.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/_vastai_lib.sh"

require_tools
load_env

echo "==> Stopping instance ${INSTANCE_ID}..."
vastai stop instance "${INSTANCE_ID}"

echo ""
echo "==> Instance ${INSTANCE_ID} stop requested."
echo ""
echo "    GPU billing will pause within a few seconds."
echo "    The following data is preserved on the persistent volume:"
echo "      /data/raw           raw dataset"
echo "      /data/processed     extracted frames and face crops"
echo "      /data/au            OpenFace AU features"
echo "      /data/manifests     CSV manifests"
echo "      /data/checkpoints   model checkpoints"
echo "      /data/runs          experiment outputs and logs"
echo "      /data/repo          cloned repository"
echo ""
echo "    To resume: bash scripts/start_instance.sh"
echo "    To sync artifacts before stopping next time:"
echo "      bash scripts/sync_artifacts.sh --exp <exp-name>"
