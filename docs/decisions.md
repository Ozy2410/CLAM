# Reproducibility & Engineering Decisions

This document records the concrete decisions made while retrofitting upstream `mahmoodlab/CLAM` into a clean-clone reproducible research repository.

## 1. Preserving Upstream Git History While Untracking >10 MB `.svs` Blobs

Upstream `mahmoodlab/CLAM` tracked two CPTAC whole-slide images (`heatmaps/demo/slides/C3L-01663-21.svs`, 26 MB; `C3L-03262-22.svs`, 14 MB). We untracked both in a normal commit (`git rm --cached`) and ignored `*.svs` so clean clones contain zero >10 MB files in the working tree while preserving upstream commit SHAs and attribution without rewriting Git history. Note that strict historical scans (`git rev-list --all`) will still detect those two legacy upstream blobs in historical commits unless a standalone orphan-history fork is explicitly desired.

## 2. Dual-Dataset Pattern (Private Real Cohort + Deterministic Synthetic Demo)

- **One schema, one pipeline:** Both `dataset = "synthetic"` (default/CI) and `dataset = "real"` (private local data) use the identical `labels.csv` (`case_id,slide_id,label`) + `pt_files/<slide_id>.pt` contract, `config.toml`, `scripts/prepare_splits.py`, `scripts/run_clam.py`, and `reports/report.qmd`.
- **Leak-free synthetic generation:** `scripts/generate_synthetic.py` draws synthetic MIL bags from a parametric background + localized tumor-patch distribution using a fixed `PCG64` seed (`config.toml`). No real patient or WSI records are referenced.
- **Separated checksums:** `metadata/checksums.sha256` verifies the synthetic dataset in CI; `metadata/checksums-real.sha256` is generated locally via `pixi run hash-real` for private data so CI never depends on private files.
- **Isolated outputs:** Reproduction artifacts are written exclusively to gitignored `outputs/reproduce_demo/` and `outputs/reproduce_real/`, leaving upstream `splits/` and `heatmaps/demo/ckpts/` untouched.

## 3. Cross-Platform CPU PyTorch Environment & Loss Function Choice

- `pixi.toml` locks `python 3.12`, `quarto`, Jupyter/Papermill execution packages, scientific Python libraries from `conda-forge`, and CPU wheels for `torch` / `torchvision` from PyTorch's official CPU index across `linux-64`, `win-64`, and `osx-arm64`.
- Default `bag_loss = "ce"` and `inst_loss = "ce"` use pure PyTorch `CrossEntropyLoss` rather than `git+https://github.com/oval-group/smooth-topk.git`, avoiding C++/CUDA build fragility on CPU-only CI runners while remaining native to CLAM's `main.py` / `utils/core_utils.py`.

## 4. Upstream Python 3.12 / NumPy 2 / Pandas 2 / CPU-Eval Fixes

Three minimal compatibility bugs in upstream CLAM were patched while preserving original APIs:
1. `utils/core_utils.py`: replaced removed `np.Inf` with `np.inf`, added `map_location=device, weights_only=True` to `torch.load`, and cast scalar tensors cleanly in `Accuracy_Logger.log`.
2. `utils/eval_utils.py`: changed `initiate_model(..., device='cuda')` default to auto-detect `cuda`/`cpu` and pass `map_location=device, weights_only=True` to `torch.load`.
3. `dataset_modules/dataset_generic.py`: vectorized label mapping in `df_prep` for Pandas 2 compatibility, guarded `scipy.stats.mode` scalar extraction, and passed `map_location='cpu', weights_only=True` to `torch.load`.

## 5. Cross-OS Numerical Tolerances

- **Exact invariants (0 drift):** Dataset schema, SHA-256 checksums of synthetic files on identical Python/NumPy/PyTorch builds, patient-stratified split membership, and fold counts.
- **Iterative neural training across OS/CPU BLAS builds:** On the same host and locked Pixi environment, reruns are deterministic (`0.0` drift). Across different CPU architectures or OS BLAS/OpenMP backends (`linux-64` vs `win-64` vs `osx-arm64`), floating-point reduction order in Adam/linear layers can introduce small metric drift (expected `atol <= 2e-2` on ROC AUC / accuracy for `N = 40` synthetic slides).
