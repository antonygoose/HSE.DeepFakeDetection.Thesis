"""Rebuild an FF++ face report from frame metadata, an optional report, and crops.

This is intended for recovery after a partial restore/resume where crop PNGs
exist but their rows are missing from ``ffpp_c23_face_report.csv``. Existing
report rows with bbox metadata are preserved; missing rows are synthesized from
crop-file presence so downstream manifest building does not discard valid data.
"""

import argparse
import csv
import json
from pathlib import Path


PROFILE = "dlib_xception299"
FACE_REPORT_FIELDS = [
    "relative_frame_path",
    "relative_face_path",
    "face_profile",
    "detected",
    "num_faces",
    "bbox_x",
    "bbox_y",
    "bbox_size",
    "source_width",
    "source_height",
]


def read_existing_report(path: Path | None) -> dict[str, dict[str, object]]:
    if path is None or not path.exists():
        return {}

    rows: dict[str, dict[str, object]] = {}
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rel = row.get("relative_frame_path", "")
            if rel:
                rows[rel] = {field: row.get(field, "") for field in FACE_REPORT_FIELDS}
    return rows


def build_row(
    frame_row: dict[str, str],
    existing_row: dict[str, object] | None,
    face_root: Path,
) -> tuple[dict[str, object], str]:
    rel_frame = str(frame_row["relative_frame_path"])
    crop_path = face_root / rel_frame

    if existing_row is not None:
        row = {field: existing_row.get(field, "") for field in FACE_REPORT_FIELDS}
        source = "preserved_report"
        if int(float(row.get("detected") or 0)) != 1 and crop_path.exists():
            row["detected"] = 1
            row["relative_face_path"] = rel_frame
            source = "corrected_from_crop"
        return row, source

    detected = int(crop_path.exists())
    row = {
        "relative_frame_path": rel_frame,
        "relative_face_path": rel_frame if detected else "",
        "face_profile": PROFILE,
        "detected": detected,
        "num_faces": "",
        "bbox_x": "",
        "bbox_y": "",
        "bbox_size": "",
        "source_width": frame_row.get("width", ""),
        "source_height": frame_row.get("height", ""),
    }
    return row, "synthesized_from_crop" if detected else "synthesized_missing"


def repair_face_report(
    frame_metadata: str,
    face_root: str,
    output_csv: str,
    input_report: str | None = None,
    summary_json: str | None = None,
) -> None:
    frame_path = Path(frame_metadata)
    face_root_path = Path(face_root)
    output_path = Path(output_csv)
    input_path = Path(input_report) if input_report else output_path
    summary_path = Path(summary_json) if summary_json else output_path.with_suffix(".summary.json")

    with frame_path.open(newline="") as f:
        frames = list(csv.DictReader(f))
    existing = read_existing_report(input_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    counts = {
        "frames_total": int(len(frames)),
        "input_report_rows": int(len(existing)),
        "preserved_report": 0,
        "corrected_from_crop": 0,
        "synthesized_from_crop": 0,
        "synthesized_missing": 0,
        "detected_rows": 0,
        "missing_rows": 0,
    }

    with output_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FACE_REPORT_FIELDS)
        writer.writeheader()
        for frame_row in sorted(frames, key=lambda row: row["relative_frame_path"]):
            rel_frame = str(frame_row["relative_frame_path"])
            row, source = build_row(frame_row, existing.get(rel_frame), face_root_path)
            counts[source] += 1
            if int(float(row.get("detected") or 0)) == 1:
                counts["detected_rows"] += 1
            else:
                counts["missing_rows"] += 1
            writer.writerow(row)

    summary_path.write_text(json.dumps(counts, indent=2))
    print(f"Wrote repaired face report to {output_path}")
    print(f"Wrote repair summary to {summary_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Repair/rebuild an FF++ face report.")
    parser.add_argument("--frame-metadata", required=True)
    parser.add_argument("--face-root", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--input-report", default=None)
    parser.add_argument("--summary-json", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repair_face_report(
        frame_metadata=args.frame_metadata,
        face_root=args.face_root,
        output_csv=args.output_csv,
        input_report=args.input_report,
        summary_json=args.summary_json,
    )


if __name__ == "__main__":
    main()
