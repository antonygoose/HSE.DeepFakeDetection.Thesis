# HSE DeepFake Detection Thesis

Clean thesis repository for the final master's thesis:

**Deep Fake Recognition Using Micro-Expression Analysis and Neural Network Fusion**

This repository contains the thesis LaTeX sources and the minimal code needed to reproduce the reported pipeline. It intentionally does not include raw datasets, generated face crops, AU dumps, checkpoints, or large run outputs.

## What Is Included

- `thesis/` - final LaTeX thesis sources, bibliography, and selected result figures.
- `configs/` - reproduction configs for FF++ c23 training and Celeb-DF v2 evaluation.
- `models/` - Xception, AU-TCN, late-fusion, and cross-attention model code.
- `preprocessing/` - frame extraction, face alignment, AU extraction, and manifest building.
- `scripts/` - Vast.ai execution, backup, restore, and artifact sync helpers.
- `data/celebdf_v2_eval_subset.txt` - small Celeb-DF evaluation subset definition.

## Persistent Artifacts

Vast.ai paths in the thesis are historical execution paths only. Persistent artifacts are stored in Backblaze B2:

```text
b2:thesis-goose/ffpp_c23/runs/ffpp_c23_xception_visual_group_safe_c6e6c06_20260524_220402/
b2:thesis-goose/ffpp_c23/runs/ffpp_c23_au_tcn_late_fusion_group_safe_20260525_003404/
b2:thesis-goose/ffpp_c23/runs/ffpp_c23_cnn_au_cross_attention_group_safe_20260525_011300/
b2:thesis-goose/ffpp_c23/evaluations/celebdf_v2_eval_ffpp_visual_baseline/
b2:thesis-goose/ffpp_c23/evaluations/celebdf_v2_eval_ffpp_cross_attention/
```

Restore artifacts with `rclone` or the provided backup/restore scripts after configuring B2 credentials.

## Key Reported Metrics

| Experiment | Main metric |
| --- | ---: |
| FF++ Xception visual baseline | test video AUC 0.9864 |
| FF++ AU-TCN | test video AUC 0.7116 |
| FF++ late fusion | test video AUC 0.9864 |
| FF++ CNN+AU cross-attention | test video AUC 0.9868 |
| Celeb-DF visual baseline | video AUC 0.7614, F1 0.5954 |
| Celeb-DF CNN+AU cross-attention | video AUC 0.7691, F1 0.6839 |

## Reproduction Outline

Install dependencies:

```bash
pip install -r requirements.txt
```

Prepare FF++ c23 data and group-safe manifests:

```bash
bash scripts/run_ffpp_preprocess_pipeline.sh
python scripts/rebuild_manifests_group_split.py \
  --input-root /data/manifests \
  --input-prefix ffpp_c23 \
  --output-root /data/manifests/group_safe \
  --output-prefix ffpp_c23_group_safe \
  --group-mode source_component \
  --seed 42
```

Run the final FF++ experiments:

```bash
bash scripts/run_experiment.sh \
  --config configs/ffpp_c23_train_xception_visual_group_safe.yaml \
  --commit $(git rev-parse HEAD) \
  --exp-name ffpp_c23_xception_visual_group_safe

bash scripts/run_experiment.sh \
  --config configs/ffpp_c23_au_tcn_late_fusion_group_safe.yaml \
  --commit $(git rev-parse HEAD) \
  --exp-name ffpp_c23_au_tcn_late_fusion_group_safe

bash scripts/run_experiment.sh \
  --config configs/ffpp_c23_cross_attention_group_safe.yaml \
  --commit $(git rev-parse HEAD) \
  --exp-name ffpp_c23_cnn_au_cross_attention_group_safe
```

Run Celeb-DF v2 test-only evaluation:

```bash
bash scripts/run_celebdf_v2_eval_preprocess.sh

bash scripts/run_experiment.sh \
  --config configs/celebdf_v2_eval_ffpp_visual_baseline.yaml \
  --commit $(git rev-parse HEAD) \
  --exp-name celebdf_v2_eval_ffpp_visual_baseline

bash scripts/run_experiment.sh \
  --config configs/celebdf_v2_eval_ffpp_cross_attention.yaml \
  --commit $(git rev-parse HEAD) \
  --exp-name celebdf_v2_eval_ffpp_cross_attention
```

## Build Thesis PDF

The thesis is designed for XeLaTeX or LuaLaTeX so Times New Roman can be used when available:

```bash
cd thesis
xelatex main.tex
bibtex main
xelatex main.tex
xelatex main.tex
```

If XeLaTeX is unavailable, use a LaTeX installation with Cyrillic support and a Times-compatible fallback.

## Final Submission Notes

Before submission, update the title page with the final programme and supervisor details and record the final clean-repository commit hash in the thesis or README.
