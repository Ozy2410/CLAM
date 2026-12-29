# Raw Data Directory (Dual-Dataset Layout)

All raw datasets live under `data/raw/` and are **gitignored** (only this `README.md` is tracked). Never commit patient records, real whole-slide images, or private feature bags to Git.

## 1. Synthetic Demo Dataset (`data/raw/synthetic/`) — Default / CI

Generated deterministically from `config.toml` (`[project].seed` and `[datasets.synthetic]`) via:

```bash
pixi run generate-demo
pixi run verify-data
```

- Verified against `metadata/checksums.sha256`.
- Files are marked read-only (`0444`) upon generation.
- Contains zero real patient or clinical records.

## 2. Private Real Dataset (`data/raw/real/`) — Local Only

To run the identical CLAM pipeline on your private cohort without modifying any code:

1. Extract slide-level patch features using upstream `create_patches_fp.py` and `extract_features_fp.py` (see [docs/README.md](../../docs/README.md)), or export pre-extracted `float32` tensors of shape `(N_patches, embed_dim)`.
2. Arrange your private files under `data/raw/real/` matching the exact schema below:

```text
data/raw/real/
├── labels.csv
└── pt_files/
    ├── <slide_id_1>.pt
    ├── <slide_id_2>.pt
    └── ...
```

- `labels.csv` must have exact header columns `case_id,slide_id,label` (matching `config.toml` `[schema]`).
- Label values must match `[schema.label_dict]` in `config.toml` (default: `normal_tissue`, `tumor_tissue`; edit `config.toml` if your cohort uses different class names or `embed_dim`).
- Each `<slide_id>.pt` file must be a saved PyTorch `FloatTensor` of shape `(N_patches, embed_dim)` with `N_patches >= 2 * model.B` (default `>= 16`).

3. Set raw data files read-only to protect them from accidental overwrite:

```bash
chmod a-w data/raw/real/labels.csv data/raw/real/pt_files/*.pt
```

4. Generate local private SHA-256 checksums (hashes reveal no patient content; keep `metadata/checksums-real.sha256` separate from `metadata/checksums.sha256`):

```bash
pixi run hash-real
```

5. Run the identical pipeline and render the private report (into gitignored `outputs/reproduce_real/`):

```bash
pixi run reproduce-real
```
