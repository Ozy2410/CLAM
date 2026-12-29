# CLAM: Clean-Clone Reproducible Research Workflow

[![Reproduce](../../actions/workflows/reproduce.yml/badge.svg)](../../actions/workflows/reproduce.yml)

## What This Project Does

This repository wraps **CLAM** (*Clustering-constrained Attention Multiple Instance Learning*, Lu et al., *Nature Biomedical Engineering* 2021) into a clean-clone reproducible research pipeline managed with **Pixi**, **Quarto**, **SHA-256 data verification**, and **GitHub Actions CI**.

- **Core model:** Weakly-supervised whole-slide image (WSI) classification using slide-level labels, gated attention pooling (`CLAM_SB` / `CLAM_MB`), and instance-level clustering over pre-extracted patch feature bags.
- **Dual-dataset design:** A deterministic, leak-free synthetic MIL dataset runs end-to-end by default and in CI, while private clinical WSI feature cohorts remain strictly local and gitignored yet execute through the exact same code path via a single command switch.
- **Upstream WSI tooling:** Original CLAM segmentation, patching, feature extraction, and heatmap documentation is preserved intact in [docs/README.md](docs/README.md). Architectural decisions are documented in [docs/decisions.md](docs/decisions.md).

## How to Reproduce

### Prerequisites

Install [Pixi](https://pixi.sh) (`v0.87.0` or compatible). All Python, PyTorch, scientific libraries, and Quarto dependencies are locked in `pixi.toml` and `pixi.lock` (`linux-64`, `win-64`, `osx-arm64`).

### 1. Reproduce Synthetic Demo (Clean Clone / CI Default)

```bash
pixi install --locked
pixi run reproduce
```

This single command executes the full automated pipeline defined in `config.toml` and `pixi.toml`:

1. `generate-demo` — generates deterministic synthetic MIL feature bags (`data/raw/synthetic/`, read-only).
2. `verify-data` — verifies SHA-256 checksums (`metadata/checksums.sha256`) and dataset schema.
3. `splits` — builds patient-stratified k-fold cross-validation splits.
4. `train-eval` — trains `CLAM_SB`, evaluates held-out test folds, and extracts slide attention diagnostics.
5. `report` — renders a self-contained Quarto HTML report with all numbers, tables, figures, and software versions computed at render time.

Tracked repository files remain completely clean (`git status --porcelain` is empty) after `pixi run reproduce`.

### 2. Reproduce on Private Real Data (Local Only)

Place your private `labels.csv` and `pt_files/*.pt` feature bags in `data/raw/real/` following [data/raw/README.md](data/raw/README.md), mark them read-only (`chmod a-w`), generate local checksums, and run the identical pipeline:

```bash
pixi run hash-real
pixi run reproduce-real
```

All hyperparameters, paths, seeds, and class labels are centralized in [`config.toml`](config.toml).

## Hardware & Runtime

- **Synthetic CI demo (`pixi run reproduce`):** Runs on CPU only (no GPU required). Tested on standard 2–4 core x86_64 CPUs (Ubuntu WSL2 / GitHub Actions `ubuntu-latest`) with <4 GB RAM; full end-to-end execution (data generation, verification, 3-fold training, evaluation, and Quarto HTML rendering) completes in under 1 minute.
- **Private real cohorts (`pixi run reproduce-real`):** Automatically uses CUDA GPU when available and falls back cleanly to CPU. Runtime scales with slide count, patches per slide, `splits.k`, and `training.max_epochs` in `config.toml`.

## Expected Outputs

All reproduction outputs are routed to gitignored directories so tracked files and upstream artifacts are never modified:

| Output Directory | Contents |
|---|---|
| `outputs/reproduce_demo/` | Synthetic demo outputs: standalone `report.html`, `train_summary.csv`, `eval_summary.csv`, `attention_summary.csv`, `run_metadata.json`, `splits/`, `train/` checkpoints, `eval/fold_*.csv` |
| `outputs/reproduce_real/` | Identical artifact structure computed on private local data (`report.html` carries a prominent *Private Data — Do Not Share* callout banner) |

## Data & Data Availability Statement

- **Synthetic demo dataset (`data/raw/synthetic/`):** Generated deterministically by `scripts/generate_synthetic.py` from parametric distributions using fixed seed `42` in `config.toml`, verified against [`metadata/checksums.sha256`](metadata/checksums.sha256). Contains **no real patient or clinical data**.
- **Private real dataset (`data/raw/real/`):** Real histopathology whole-slide images and slide-level feature bags are **not distributed** in this repository due to patient privacy, institutional ethics, and data-use agreement restrictions. Investigators with authorized access to a local cohort can reproduce all analyses locally using the schema and instructions in [`data/raw/README.md`](data/raw/README.md) and [`metadata/sources.tsv`](metadata/sources.tsv).
- **Upstream large demo slides:** The two >10 MB upstream CPTAC `.svs` slides were untracked in a normal commit to keep clean clones lightweight; see [`heatmaps/demo/slides/README.md`](heatmaps/demo/slides/README.md) if needed for legacy heatmap visualization.

## How to Cite

Machine-readable citation metadata is provided in [`CITATION.cff`](CITATION.cff) (validated via `pixi exec cffconvert --validate -i CITATION.cff`). If you use CLAM or this workflow, please cite:

> Lu, M. Y., Williamson, D. F. K., Chen, T. Y., Chen, R. J., Barbieri, M., & Mahmood, F. (2021). Data-efficient and weakly supervised computational pathology on whole-slide images. *Nature Biomedical Engineering*, 5(6), 555–570. https://doi.org/10.1038/s41551-020-00682-w

```bibtex
@article{lu2021data,
  title={Data-efficient and weakly supervised computational pathology on whole-slide images},
  author={Lu, Ming Y and Williamson, Drew FK and Chen, Tiffany Y and Chen, Richard J and Barbieri, Matteo and Mahmood, Faisal},
  journal={Nature Biomedical Engineering},
  volume={5},
  number={6},
  pages={555--570},
  year={2021},
  publisher={Nature Publishing Group},
  doi={10.1038/s41551-020-00682-w}
}
```

## License

Components of this repository are licensed separately as follows:

- **Source code** (upstream CLAM codebase and reproducibility pipeline scripts): [GNU General Public License v3.0 (GPL-3.0)](LICENSE.md), © Mahmood Lab and contributors.
- **Report text, documentation, and generated figures** (`reports/report.qmd`, `README.md`, `docs/decisions.md`): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Deterministic synthetic demo dataset** (`scripts/generate_synthetic.py` output): [CC0 1.0 Public Domain Dedication](https://creativecommons.org/publicdomain/zero/1.0/).
- **Private real clinical / WSI datasets** (`data/raw/real/`, excluded from repository): **Not covered by any open license**; governed solely by the originating institution's ethics approval and data-use agreement.
