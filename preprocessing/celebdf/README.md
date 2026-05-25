# Celeb-DF v2 eval preprocessing

Test-only cross-dataset eval set (~160 videos). Reuses the FF++ pipeline (`extract_frames`, `detect_align_faces`, `extract_au`, `build_manifests`) with Celeb-DF metadata and splits in this package.

Full runbook: [docs/celebdf_v2_eval_dataset.md](../../docs/celebdf_v2_eval_dataset.md)

## Prerequisites (Vast)

- `/data` with **≥ 30 GB** free (FF++ already on disk)
- `BACKUP_REMOTE`, `BACKUP_BUCKET` configured (B2 via rclone)
- Repo at `/data/repo`, run from repo root

## Quick start

```bash
cd /data/repo
export BACKUP_TAG=celebdf_v2_eval

# Download subset + preprocess + B2 backup + cleanup raw/frames
bash scripts/run_celebdf_v2_eval_preprocess.sh
```

Output manifest for evaluation:

```text
/data/manifests/celebdf_v2_eval_test.csv
```

## Inference (visual model)

```bash
bash scripts/run_experiment.sh \
  --config configs/celebdf_v2_eval_infer_visual.yaml \
  --commit $(git rev-parse HEAD) \
  --exp-name celebdf_v2_eval_xception \
  --field mode=infer \
  --field input_manifest=/data/manifests/celebdf_v2_eval_test.csv
```

Point `--field checkpoint=...` to your FF++-trained weights if not using the reference `FF++_c23.pth`.

## Restore from B2 (new instance)

```bash
export BACKUP_TAG=celebdf_v2_eval

bash scripts/restore_dataset.sh --tag celebdf_v2_eval --stage faces --jobs 8
bash scripts/restore_dataset.sh --tag celebdf_v2_eval --stage au --jobs 8
bash scripts/restore_dataset.sh \
  --tag celebdf_v2_eval \
  --stage manifests \
  --manifest-prefix celebdf_v2_eval \
  --jobs 8
```

## Subset list

Fixed mini subset (40 real Celeb + 40 YouTube-real + 80 synthesis): [`data/celebdf_v2_eval_subset.txt`](../../data/celebdf_v2_eval_subset.txt)

If Google Drive zip paths differ, regenerate after download:

```bash
bash scripts/download_celebdf_v2_eval.sh --regenerate-subset
```

## Module map

| File | Role |
|------|------|
| `metadata.py` | Label/manipulation from folder names |
| `subset.py` | Balanced subset selection |
| `build_splits_json.py` | Writes `test.json` (all clips → test split) |
| `../extract_frames.py --metadata-fn celebdf` | Frame extraction hook |
