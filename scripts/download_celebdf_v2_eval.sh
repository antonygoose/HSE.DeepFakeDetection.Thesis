#!/usr/bin/env bash
# download_celebdf_v2_eval.sh — Download Celeb-DF v2 zip from Google Drive and
# extract only the mini eval subset listed in data/celebdf_v2_eval_subset.txt.
#
# Usage:
#   bash scripts/download_celebdf_v2_eval.sh [options]
#
# Options:
#   --file-id   <id>     Google Drive file id (default: Celeb-DF-v2 zip)
#   --subset    <path>   Subset list file (default: data/celebdf_v2_eval_subset.txt)
#   --output    <dir>    Raw output root (default: /data/raw/celebdf_v2_eval)
#   --zip-path  <path>   Reuse an existing local zip instead of gdown
#   --min-free-gb <n>    Abort if /data has less than N GB free (default: 30)
#   --data-root <dir>    Disk check root (default: /data)
#   --regenerate-subset  Rebuild subset from zip listing before extract
#   --dry-run            Print actions only
set -euo pipefail
IFS=$'\n\t'

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "$REPO_DIR"

FILE_ID="${CELEBDF_V2_FILE_ID:-1iLx76wsbi9itnkxSqz9BVBl4ZvnbIazj}"
SUBSET_FILE="${REPO_DIR}/data/celebdf_v2_eval_subset.txt"
OUTPUT_ROOT="${DATA_ROOT:-/data}/raw/celebdf_v2_eval"
ZIP_PATH=""
MIN_FREE_GB=30
DATA_ROOT="${DATA_ROOT:-/data}"
REGENERATE_SUBSET=0
DRY_RUN=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --file-id)            FILE_ID="$2";            shift 2 ;;
        --subset)             SUBSET_FILE="$2";        shift 2 ;;
        --output)               OUTPUT_ROOT="$2";        shift 2 ;;
        --zip-path)             ZIP_PATH="$2";           shift 2 ;;
        --min-free-gb)          MIN_FREE_GB="$2";        shift 2 ;;
        --data-root)            DATA_ROOT="$2";          shift 2 ;;
        --regenerate-subset)    REGENERATE_SUBSET=1;     shift   ;;
        --dry-run)              DRY_RUN=1;               shift   ;;
        *) echo "ERROR: unknown option '$1'" >&2; exit 1 ;;
    esac
done

log() { echo "==> $*"; }
drylog() { echo "[dry-run] $*"; }

run_cmd() {
    if [[ "$DRY_RUN" == "1" ]]; then
        drylog "$*"
    else
        "$@"
    fi
}

require_cmd() {
    command -v "$1" >/dev/null 2>&1 || {
        echo "ERROR: required command not found: $1" >&2
        exit 1
    }
}

require_cmd unzip
require_cmd python3

AVAIL_KB="$(df -k "$DATA_ROOT" 2>/dev/null | awk 'NR==2{print $4}')"
MIN_FREE_KB=$(( MIN_FREE_GB * 1024 * 1024 ))
if [[ -n "$AVAIL_KB" ]] && (( AVAIL_KB < MIN_FREE_KB )); then
    echo "ERROR: less than ${MIN_FREE_GB} GB free in ${DATA_ROOT} (${AVAIL_KB} KB available)" >&2
    exit 1
fi

TMP_DIR="${DATA_ROOT}/tmp/celebdf_v2_eval"
ZIP_DEST="${ZIP_PATH:-${TMP_DIR}/Celeb-DF-v2.zip}"
ZIP_LIST="${TMP_DIR}/zip_listing.txt"

if [[ ! -f "$SUBSET_FILE" ]]; then
    echo "ERROR: subset file not found: $SUBSET_FILE" >&2
    exit 1
fi

run_cmd mkdir -p "$TMP_DIR" "$OUTPUT_ROOT"

if [[ -z "$ZIP_PATH" ]]; then
    require_cmd gdown
    if [[ ! -f "$ZIP_DEST" ]]; then
        log "Downloading Celeb-DF v2 zip from Google Drive (file id: ${FILE_ID})"
        run_cmd gdown "https://drive.google.com/uc?id=${FILE_ID}" -O "$ZIP_DEST"
    else
        log "Reusing existing zip: $ZIP_DEST"
    fi
else
    log "Using provided zip: $ZIP_DEST"
fi

if [[ "$DRY_RUN" == "0" ]]; then
    unzip -l "$ZIP_DEST" > "$ZIP_LIST"
else
    drylog "unzip -l $ZIP_DEST > $ZIP_LIST"
fi

if [[ "$REGENERATE_SUBSET" == "1" ]]; then
    log "Regenerating subset from zip listing"
    run_cmd python3 -m preprocessing.celebdf.subset \
        --zip-list "$ZIP_LIST" \
        --write "$SUBSET_FILE"
fi

mapfile -t SUBSET_ENTRIES < <(
    python3 - <<'PY' "$SUBSET_FILE"
import sys
from pathlib import Path
from preprocessing.celebdf.subset import load_subset_file
for rel in load_subset_file(Path(sys.argv[1])):
    print(rel)
PY
)

if (( ${#SUBSET_ENTRIES[@]} == 0 )); then
    echo "ERROR: subset file is empty: $SUBSET_FILE" >&2
    exit 1
fi

log "Subset videos: ${#SUBSET_ENTRIES[@]}"

mapfile -t ZIP_MEMBER_PATHS < <(
    python3 - <<'PY' "$ZIP_LIST" "${SUBSET_ENTRIES[@]}"
import sys
from pathlib import Path
from preprocessing.celebdf.subset import load_zip_listing, normalize_zip_entry

zip_list_path = Path(sys.argv[1])
requested = sys.argv[2:]
zip_entries = load_zip_listing(zip_list_path)

lookup: dict[str, str] = {}
for entry in zip_entries:
    rel = normalize_zip_entry(entry)
    if rel:
        lookup[rel] = entry
        lookup[Path(rel).name] = entry

missing = []
for rel in requested:
    if rel in lookup:
        print(lookup[rel])
        continue
    basename = Path(rel).name
    if basename in lookup:
        print(lookup[basename])
        continue
    missing.append(rel)

if missing:
    print("ERROR: could not map subset paths to zip entries:", file=sys.stderr)
    for rel in missing[:10]:
        print(f"  - {rel}", file=sys.stderr)
    if len(missing) > 10:
        print(f"  ... and {len(missing) - 10} more", file=sys.stderr)
    sys.exit(1)
PY
)

EXTRACT_LIST="${TMP_DIR}/extract_list.txt"
if [[ "$DRY_RUN" == "0" ]]; then
    printf '%s\n' "${ZIP_MEMBER_PATHS[@]}" > "$EXTRACT_LIST"
else
    drylog "write extract list with ${#ZIP_MEMBER_PATHS[@]} entries"
fi

log "Extracting ${#ZIP_MEMBER_PATHS[@]} videos into ${OUTPUT_ROOT}"
if [[ "$DRY_RUN" == "0" ]]; then
    # Some unzip builds reject @listfile; extract members explicitly instead.
    while IFS= read -r member; do
        [[ -z "$member" ]] && continue
        unzip -o -q "$ZIP_DEST" "$member" -d "$OUTPUT_ROOT"
    done < "$EXTRACT_LIST"

    python3 - <<'PY' "$OUTPUT_ROOT" "${SUBSET_ENTRIES[@]}"
import shutil
import sys
from pathlib import Path

output_root = Path(sys.argv[1])
requested = sys.argv[2:]

for rel in requested:
    rel_path = Path(rel)
    candidates = list(output_root.rglob(rel_path.name))
    if not candidates:
        raise SystemExit(f"extracted video missing after unzip: {rel}")
    src = candidates[0]
    dest = output_root / rel_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    if src.resolve() != dest.resolve():
        if dest.exists():
            dest.unlink()
        shutil.move(str(src), str(dest))

for child in output_root.iterdir():
    if child.is_dir() and child.name.lower().startswith("celeb-df"):
        for nested in child.rglob("*.mp4"):
            rel = nested.relative_to(child)
            dest = output_root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            if nested.resolve() != dest.resolve():
                if dest.exists():
                    dest.unlink()
                shutil.move(str(nested), str(dest))
        shutil.rmtree(child, ignore_errors=True)
PY
else
    drylog "unzip -o $ZIP_DEST -d $OUTPUT_ROOT @extract_list"
fi

EXTRACTED_COUNT="$(find "$OUTPUT_ROOT" -type f -name '*.mp4' 2>/dev/null | wc -l | tr -d ' ')"
log "Extracted mp4 count: ${EXTRACTED_COUNT}"

if [[ "$DRY_RUN" == "0" && -f "$ZIP_DEST" && -z "$ZIP_PATH" ]]; then
    log "Removing downloaded zip to free disk space"
    rm -f "$ZIP_DEST"
fi

log "download_celebdf_v2_eval.sh complete"
