"""CLI for building FF++ clip manifests and aligned AU feature arrays."""

import argparse

from preprocessing.clip_manifest import DEFAULT_PROFILE
from preprocessing.manifest_builder import ManifestBuildConfig, build_manifests


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build FF++ clip manifests.")
    parser.add_argument("--frame-metadata", required=True)
    parser.add_argument("--face-report", required=True)
    parser.add_argument("--au-root", required=True)
    parser.add_argument("--face-root", required=True)
    parser.add_argument("--manifest-root", required=True)
    parser.add_argument("--output-prefix", default="ffpp_c23")
    parser.add_argument("--splits-dir", default=None)
    parser.add_argument("--clip-length", type=int, default=16)
    parser.add_argument("--stride", type=int, default=16)
    parser.add_argument("--min-valid-ratio", type=float, default=1.0)
    parser.add_argument("--use-delta-au", action="store_true")
    parser.add_argument("--face-profile", default=DEFAULT_PROFILE)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_manifests(
        ManifestBuildConfig(
            frame_metadata=args.frame_metadata,
            face_report=args.face_report,
            au_root=args.au_root,
            face_root=args.face_root,
            manifest_root=args.manifest_root,
            output_prefix=args.output_prefix,
            splits_dir=args.splits_dir,
            clip_length=args.clip_length,
            stride=args.stride,
            min_valid_ratio=args.min_valid_ratio,
            use_delta_au=args.use_delta_au,
            face_profile=args.face_profile,
        )
    )


if __name__ == "__main__":
    main()
