#!/usr/bin/env bash
# bootstrap_vast.sh — idempotent first-run setup on a Vast.ai instance.
# Run once after provisioning, and again on every start_instance.sh call
# (the guards make repeated runs safe).
#
# Expected env:
#   DATA_ROOT   — persistent volume root (default /data)
#   REPO_URL    — git remote to clone (required if /data/repo is missing)
#   REPO_BRANCH — branch or ref to check out after cloning (default main)
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-/data}"
REPO_URL="${REPO_URL:-}"
REPO_BRANCH="${REPO_BRANCH:-main}"
REPO_DIR="${DATA_ROOT}/repo"

echo "==> bootstrap: DATA_ROOT=${DATA_ROOT}"

# ── 1. System packages ──────────────────────────────────────────────────────
echo "==> Installing system packages (idempotent)..."
apt-get update -qq
apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    ffmpeg \
    git \
    libgl1 \
    libglib2.0-0 \
    openssh-client \
    rsync \
    tmux \
    curl \
    ca-certificates \
    zstd \
    unzip
rm -rf /var/lib/apt/lists/*

ensure_git_ssh_known_hosts() {
    local host=""
    case "${REPO_URL}" in
        git@github.com:*|ssh://git@github.com/*) host="github.com" ;;
    esac

    if [[ -n "${host}" && -x "$(command -v ssh-keyscan)" ]]; then
        mkdir -p "${HOME}/.ssh"
        chmod 700 "${HOME}/.ssh"
        touch "${HOME}/.ssh/known_hosts"
        chmod 600 "${HOME}/.ssh/known_hosts"
        if ! ssh-keygen -F "${host}" >/dev/null 2>&1; then
            echo "==> Trusting SSH host key for ${host}..."
            ssh-keyscan -H "${host}" >> "${HOME}/.ssh/known_hosts" 2>/dev/null
        fi
    fi
}

ensure_git_ssh_known_hosts

# ── 1b. rclone ────────────────────────────────────────────────────────────────
# Install the official static rclone binary if not already present.
# Env vars required for B2 config: B2_ACCOUNT_ID, B2_APPLICATION_KEY, B2_BUCKET
if ! command -v rclone >/dev/null 2>&1; then
    echo "==> Installing rclone..."
    curl -fsSL https://rclone.org/install.sh | bash
else
    echo "==> rclone already installed: $(rclone --version | head -1)"
fi

# Write rclone B2 remote config if credentials are provided.
# The remote is named "b2" — matching BACKUP_REMOTE expected by backup/restore scripts.
if [[ -n "${B2_ACCOUNT_ID:-}" && -n "${B2_APPLICATION_KEY:-}" ]]; then
    echo "==> Configuring rclone B2 remote..."
    mkdir -p "${HOME}/.config/rclone"
    # Write atomically via a temp file to avoid partial config on crash
    RCLONE_CONF_TMP="$(mktemp "${HOME}/.config/rclone/rclone.conf.XXXXXX")"
    cat > "${RCLONE_CONF_TMP}" <<RCLONECONF
[b2]
type = b2
account = ${B2_ACCOUNT_ID}
key = ${B2_APPLICATION_KEY}
hard_delete = false
RCLONECONF
    mv "${RCLONE_CONF_TMP}" "${HOME}/.config/rclone/rclone.conf"
    chmod 600 "${HOME}/.config/rclone/rclone.conf"
    echo "==> rclone B2 remote configured (account=${B2_ACCOUNT_ID})."
else
    echo "WARNING: B2_ACCOUNT_ID or B2_APPLICATION_KEY not set — rclone B2 not configured." >&2
    echo "         Set them and re-run bootstrap, or configure rclone manually." >&2
fi

# ── 2. Data directory layout ─────────────────────────────────────────────────
echo "==> Creating data layout under ${DATA_ROOT}..."
mkdir -p \
    "${DATA_ROOT}/raw" \
    "${DATA_ROOT}/processed" \
    "${DATA_ROOT}/au" \
    "${DATA_ROOT}/checkpoints" \
    "${DATA_ROOT}/manifests" \
    "${DATA_ROOT}/runs" \
    "${DATA_ROOT}/reference"

# ── 3. Clone or update repo ──────────────────────────────────────────────────
if [[ -d "${REPO_DIR}/.git" ]]; then
    echo "==> Repo already present at ${REPO_DIR}, fetching latest..."
    git -C "${REPO_DIR}" fetch --all --prune
else
    if [[ -z "${REPO_URL}" ]]; then
        echo "WARNING: REPO_URL not set and ${REPO_DIR} does not exist." >&2
        echo "         Set REPO_URL and re-run bootstrap, or clone manually." >&2
    else
        echo "==> Cloning ${REPO_URL} into ${REPO_DIR}..."
        GIT_TERMINAL_PROMPT=0 git clone "${REPO_URL}" "${REPO_DIR}"
        git -C "${REPO_DIR}" checkout "${REPO_BRANCH}"
    fi
fi

# ── 4. Python dependencies ───────────────────────────────────────────────────
REQUIREMENTS="${REPO_DIR}/requirements.txt"
if [[ -f "${REQUIREMENTS}" ]]; then
    echo "==> Installing Python deps from ${REQUIREMENTS}..."
    pip install --no-cache-dir -q --prefer-binary pybind11
    pip install --no-cache-dir -q --prefer-binary --no-build-isolation -r "${REQUIREMENTS}"
else
    echo "WARNING: ${REQUIREMENTS} not found — skipping pip install." >&2
fi

if [[ -n "${WANDB_API_KEY:-}" ]] && command -v wandb >/dev/null 2>&1; then
    echo "==> Logging in to Weights & Biases..."
    wandb login --relogin "${WANDB_API_KEY}" >/dev/null
else
    echo "WARNING: WANDB_API_KEY not set or wandb unavailable — W&B online sync not configured." >&2
fi

# ── 5. Reference pretrained Xception baseline ────────────────────────────────
REFERENCE_REPO="${DATA_ROOT}/reference/Deepfake-Detection"
if [[ -d "${REFERENCE_REPO}/.git" ]]; then
    echo "==> Reference repo already present at ${REFERENCE_REPO}."
else
    echo "==> Cloning HongguLiu/Deepfake-Detection into ${REFERENCE_REPO}..."
    rm -rf "${REFERENCE_REPO}"
    git clone https://github.com/HongguLiu/Deepfake-Detection "${REFERENCE_REPO}" || {
        echo "WARNING: failed to clone HongguLiu/Deepfake-Detection." >&2
        echo "         Clone it manually into ${REFERENCE_REPO} before running the pretrained baseline." >&2
    }
fi

if [[ -f "${DATA_ROOT}/checkpoints/FF++_c23.pth" ]]; then
    echo "==> FF++_c23 checkpoint already present."
else
    echo "==> Downloading HongguLiu FF++ checkpoints with gdown..."
    mkdir -p "${DATA_ROOT}/checkpoints"
    if command -v gdown >/dev/null 2>&1; then
        gdown --folder https://drive.google.com/drive/folders/1GNtk3hLq6sUGZCGx8fFttvyNYH8nrQS8 -O "${DATA_ROOT}/checkpoints/" || {
            echo "WARNING: gdown checkpoint download failed, possibly due to Google Drive quota." >&2
            echo "         Manually upload FF++_c23.pth to ${DATA_ROOT}/checkpoints/FF++_c23.pth." >&2
        }
    else
        echo "WARNING: gdown is not installed; cannot fetch FF++_c23.pth automatically." >&2
        echo "         Manually upload FF++_c23.pth to ${DATA_ROOT}/checkpoints/FF++_c23.pth." >&2
    fi
fi

# ── 6. Sanity checks ─────────────────────────────────────────────────────────
echo "==> Checking Python and CUDA environment..."
python - <<'PY'
import torch
print(f"torch={torch.__version__}")
print(f"cuda_available={torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"cuda_device={torch.cuda.get_device_name(0)}")
PY

echo "==> bootstrap complete. Set DATA_ROOT=${DATA_ROOT} in experiment configs."
