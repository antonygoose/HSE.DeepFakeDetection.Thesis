#!/usr/bin/env bash
# Run OpenFace AU extraction on all FF++ videos via Docker.
# Outputs CSV files with AU intensity values per frame.
#
# Prerequisites:
#   docker pull algebr/openface:latest
#
# Usage:
#   bash run_openface.sh /path/to/videos /path/to/au_output

set -euo pipefail

INPUT_DIR="${1:?Usage: run_openface.sh INPUT_DIR OUTPUT_DIR}"
OUTPUT_DIR="${2:?Usage: run_openface.sh INPUT_DIR OUTPUT_DIR}"

mkdir -p "$OUTPUT_DIR"

echo "Processing videos in $INPUT_DIR -> $OUTPUT_DIR"

find "$INPUT_DIR" -name "*.mp4" | sort | while read -r video; do
    rel_path="${video#$INPUT_DIR/}"
    out_subdir="$OUTPUT_DIR/${rel_path%.mp4}"
    mkdir -p "$out_subdir"

    echo "Processing: $rel_path"
    docker run --rm \
        -v "$INPUT_DIR:/input:ro" \
        -v "$OUTPUT_DIR:/output" \
        algebr/openface:latest \
        build/bin/FeatureExtraction \
        -f "/input/$rel_path" \
        -out_dir "/output/${rel_path%.mp4}" \
        -aus

done

echo "AU extraction complete."
