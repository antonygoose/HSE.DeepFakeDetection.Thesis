# Preprocessing Pipeline

This directory contains the data preprocessing layer for the thesis experiments. Its role is to turn FaceForensics++ videos into synchronized clip-level inputs for:

- an RGB visual detector based on the reference Xception baseline;
- an AU-only temporal model;
- RGB + AU late fusion;
- RGB + AU cross-attention fusion.

The design follows the methodology in `thesis/chapters/chapter3_methodology.tex`: each video clip should produce two aligned representations, an RGB face sequence and an Action Unit sequence. The shared clip length is currently `T=16`.

## Methodology Mapping

Chapter 3 defines the preprocessing pipeline as:

```text
video -> sampled frames -> face crops -> RGB clip
video -> OpenFace AU extraction -> AU sequence
RGB clip + AU sequence -> shared clip manifest
```

The implemented pipeline keeps that structure, with one practical constraint: the first visual baseline must be compatible with the pretrained Xception checkpoint from `HongguLiu/Deepfake-Detection`. For that reason, the canonical face profile is:

```text
dlib_xception299
```

This means:

- face detection uses `dlib`;
- face boxes use reference-style square enlargement;
- cropped faces are resized to `299x299`;
- visual normalization is `[0.5, 0.5, 0.5]` mean and std;
- the same crops are used for visual baseline and fusion experiments.

Chapter 3 currently mentions RetinaFace as a suitable detector. For the first reproducible baseline, `dlib_xception299` is the implementation contract because checkpoint compatibility is more important than detector comparison. RetinaFace can be treated later as a separate ablation or methodology update.

## Data Roots

The Vast.ai server is expected to use `/data` as the hot storage volume:

```text
/data/raw/ffpp                         raw FaceForensics++ videos
/data/processed/ffpp_c23_frames        sampled RGB frames
/data/processed/ffpp_c23_faces_xception299
/data/au/ffpp_c23                      OpenFace CSV outputs
/data/manifests                        clip manifests, reports, AU stats
/data/checkpoints                      external pretrained checkpoints
/data/runs                             predictions, metrics, logs
```

FaceForensics++ should be downloaded with `FaceForensicUpload.py` from the repository root.

## Module Responsibilities

### `extract_frames.py`

Extracts frames from FF++ videos and writes a frame-level metadata CSV.

Key outputs:

- extracted `.png` frames under `/data/processed/ffpp_c23_frames`;
- metadata rows with `video_id`, `relative_video_path`, `relative_frame_path`, `original_frame_idx`, `saved_frame_idx`, `fps`, `timestamp_sec`, `label`, `manipulation`, and `compression`.

The important field is `original_frame_idx`: it lets the later AU alignment step match sampled RGB frames back to OpenFace CSV rows.

### `detect_align_faces.py`

Creates Xception-compatible face crops from extracted frames.

Current canonical profile:

```text
dlib_xception299
```

Key outputs:

- face crops under `/data/processed/ffpp_c23_faces_xception299`;
- per-frame face report CSV;
- face detection summary JSON.

The report records whether a face was detected, how many faces were found, the selected bounding box, and the crop profile. This supports the methodology requirement that failed face detection is not hidden.

### `run_openface.sh`

Runs OpenFace 2.0 through Docker on raw FF++ videos.

Key outputs:

- one OpenFace output directory per video under `/data/au/ffpp_c23`;
- OpenFace CSV files with frame-level metadata and AU columns.

The thesis uses AU intensity time series, so the important OpenFace columns are `AU*_r`, for example `AU01_r`, `AU02_r`, `AU04_r`.

### `build_manifests.py`

Thin CLI entrypoint for creating clip-level manifests. It delegates implementation to the smaller modules below.

### `manifest_builder.py`

Orchestrates manifest generation:

- reads frame metadata;
- joins face detection results;
- assigns train/val/test split;
- loads OpenFace AU tables;
- builds fixed-length clips;
- writes split manifests;
- writes AU statistics and preprocessing reports.

This module is the main bridge between raw preprocessing artifacts and model training.

### `ffpp_splits.py`

Handles FaceForensics++ split assignment.

It supports official split files when available and falls back to a deterministic hash split when they are not. Official split files should be preferred for thesis experiments.

### `openface_au.py`

Handles OpenFace-specific AU logic:

- finds the CSV corresponding to each video;
- loads AU intensity columns;
- aligns OpenFace rows to sampled frame indices;
- adds first-order AU differences when `use_delta_au` is enabled.

This module relies on OpenFace CSVs as the source of frame/AU metadata rather than recreating OpenFace metadata manually.

### `clip_manifest.py`

Contains clip-level helpers:

- fixed-length window creation;
- compact JSON encoding for frame lists and face path lists;
- `.npz` writing for AU arrays and validity masks;
- accepted clip manifest row construction.

## Cross-Dependencies

The modules are intentionally ordered:

```text
extract_frames.py
  -> detect_align_faces.py
  -> run_openface.sh
  -> build_manifests.py
       -> manifest_builder.py
            -> ffpp_splits.py
            -> openface_au.py
            -> clip_manifest.py
```

The key data contracts are:

- `extract_frames.py` writes `relative_frame_path` and `original_frame_idx`;
- `detect_align_faces.py` writes `relative_frame_path`, `relative_face_path`, and `detected`;
- OpenFace writes CSV rows indexed by frame;
- `openface_au.py` maps `original_frame_idx` to OpenFace `frame`;
- `manifest_builder.py` combines all sources into accepted clip rows.

## Manifest Contract

Each accepted row in `ffpp_c23_{train,val,test}.csv` represents one clip, not one video.

Core fields:

- `clip_id`
- `video_id`
- `split`
- `label`
- `label_name`
- `manipulation`
- `compression`
- `relative_video_path`
- `frame_indices`
- `face_paths`
- `face_profile`
- `au_csv_path`
- `au_feature_path`
- `valid_frame_count`
- `valid_au_count`
- `valid_joint_count`
- `quality_status`

The `au_feature_path` points to a compressed `.npz` file containing:

- `au`: raw AU intensities with shape `(T, C)`;
- `au_model_input`: raw AU or `[AU, delta_AU]`;
- `valid_mask`: frames where both face and AU information are valid;
- `frame_indices`;
- `au_columns`.

## Typical FF++ c23 Flow

Run from the repository root on the Vast.ai server:

```bash
python FaceForensicUpload.py /data/raw/ffpp -d original -c c23 -t videos
python FaceForensicUpload.py /data/raw/ffpp -d Deepfakes -c c23 -t videos
python FaceForensicUpload.py /data/raw/ffpp -d Face2Face -c c23 -t videos
python FaceForensicUpload.py /data/raw/ffpp -d FaceSwap -c c23 -t videos
python FaceForensicUpload.py /data/raw/ffpp -d NeuralTextures -c c23 -t videos
```

```bash
python preprocessing/extract_frames.py \
  /data/raw/ffpp \
  /data/processed/ffpp_c23_frames \
  --every-n 10 \
  --metadata-csv /data/manifests/ffpp_c23_frames.csv
```

```bash
python preprocessing/detect_align_faces.py \
  /data/processed/ffpp_c23_frames \
  /data/processed/ffpp_c23_faces_xception299 \
  --report-csv /data/manifests/ffpp_c23_face_report.csv \
  --summary-json /data/manifests/ffpp_c23_face_summary.json
```

```bash
bash preprocessing/run_openface.sh /data/raw/ffpp /data/au/ffpp_c23
```

```bash
python preprocessing/build_manifests.py \
  --frame-metadata /data/manifests/ffpp_c23_frames.csv \
  --face-report /data/manifests/ffpp_c23_face_report.csv \
  --au-root /data/au/ffpp_c23 \
  --face-root /data/processed/ffpp_c23_faces_xception299 \
  --manifest-root /data/manifests \
  --output-prefix ffpp_c23 \
  --clip-length 16 \
  --stride 16 \
  --use-delta-au
```

## Quality Policy

The methodology allows missing or low-confidence frames to be handled through rejection, interpolation, or masking. The current first implementation uses a conservative policy:

- keep validity masks in AU `.npz` files;
- reject clips below `--min-valid-ratio`;
- default `--min-valid-ratio` is `1.0`, meaning all frames must have both face crops and aligned AU rows.

This default can be relaxed later if too many clips are rejected.

## Baseline Compatibility

The visual baseline should be smoke-tested with the external reference implementation and checkpoint:

```bash
python scripts/smoke_test_reference_xception.py \
  --manifest /data/manifests/ffpp_c23_val.csv \
  --reference-repo /data/reference/Deepfake-Detection \
  --checkpoint /data/checkpoints/FF++_c23.pth
```

This keeps the pretrained checkpoint tied to its expected architecture and preprocessing assumptions instead of silently loading it into a different local model.
