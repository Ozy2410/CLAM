"""Generate a deterministic, leak-free synthetic MIL dataset matching CLAM's schema.

Each slide bag is saved as a float32 tensor of shape (n_patches, embed_dim) under
data/raw/synthetic/pt_files/<slide_id>.pt, alongside data/raw/synthetic/labels.csv
with columns (case_id, slide_id, label). No real patient or WSI data is used.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import stat
from pathlib import Path

import numpy as np
import torch

from repro_config import get_dataset_paths, load_config, repo_root


def _make_writable(path: Path) -> None:
    if path.exists():
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR | stat.S_IRGRP | stat.S_IROTH)


def _make_readonly(path: Path) -> None:
    if path.exists():
        os.chmod(path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_synthetic(write_checksums: bool = False) -> None:
    cfg = load_config()
    seed = int(cfg["project"]["seed"])
    embed_dim = int(cfg["schema"]["embed_dim"])
    label_dict: dict[str, int] = cfg["schema"]["label_dict"]
    ds_cfg = cfg["datasets"]["synthetic"]
    paths = get_dataset_paths(cfg, "synthetic")

    data_dir = paths["data_dir"]
    pt_dir = data_dir / "pt_files"
    csv_path = paths["csv_path"]
    pt_dir.mkdir(parents=True, exist_ok=True)

    # Sort class names by integer label id for deterministic ordering.
    ordered_labels = [k for k, _ in sorted(label_dict.items(), key=lambda kv: kv[1])]
    if len(ordered_labels) < 2:
        raise ValueError("Synthetic generator requires at least 2 classes in [schema.label_dict].")
    neg_label, pos_label = ordered_labels[0], ordered_labels[1]

    n_patients_per_class = int(ds_cfg["n_patients_per_class"])
    min_slides = int(ds_cfg["min_slides_per_patient"])
    max_slides = int(ds_cfg["max_slides_per_patient"])
    min_patches = int(ds_cfg["min_patches_per_slide"])
    max_patches = int(ds_cfg["max_patches_per_slide"])
    tumor_frac = float(ds_cfg["tumor_patch_fraction"])
    signal_strength = float(ds_cfg["signal_strength"])
    bg_std = float(ds_cfg["background_noise_std"])
    patient_std = float(ds_cfg["patient_effect_std"])
    k_sample = int(cfg["model"]["B"])

    if min_patches < 2 * k_sample:
        raise ValueError(
            f"min_patches_per_slide ({min_patches}) must be >= 2 * model.B ({2 * k_sample})."
        )

    rng = np.random.default_rng(seed)

    # Shared tissue background prototype and localized tumor diagnostic signature.
    bg_proto = rng.normal(0.0, 0.25, size=(embed_dim,)).astype(np.float32)
    tumor_dir = rng.normal(0.0, 1.0, size=(embed_dim,)).astype(np.float32)
    tumor_dir /= np.linalg.norm(tumor_dir) + 1e-8
    tumor_shift = (signal_strength * np.sqrt(embed_dim) / 8.0) * tumor_dir

    rows: list[dict[str, str]] = []
    generated_files: list[Path] = []
    slide_counter = 0
    patient_counter = 0

    for class_idx, class_name in enumerate([neg_label, pos_label]):
        for _ in range(n_patients_per_class):
            case_id = f"syn_patient_{patient_counter:03d}"
            patient_counter += 1
            patient_offset = rng.normal(0.0, patient_std, size=(embed_dim,)).astype(np.float32)
            n_slides = int(rng.integers(min_slides, max_slides + 1))

            for _ in range(n_slides):
                slide_id = f"syn_slide_{slide_counter:04d}"
                slide_counter += 1
                n_patches = int(rng.integers(min_patches, max_patches + 1))

                feats = (
                    bg_proto[None, :]
                    + patient_offset[None, :]
                    + rng.normal(0.0, bg_std, size=(n_patches, embed_dim)).astype(np.float32)
                )

                if class_idx == 1:
                    n_pos = max(k_sample, int(round(n_patches * tumor_frac)))
                    n_pos = min(n_pos, n_patches - k_sample)
                    pos_indices = rng.choice(n_patches, size=n_pos, replace=False)
                    feats[pos_indices] += tumor_shift[None, :]

                pt_path = pt_dir / f"{slide_id}.pt"
                _make_writable(pt_path)
                torch.save(torch.from_numpy(np.ascontiguousarray(feats, dtype=np.float32)), pt_path)
                _make_readonly(pt_path)
                generated_files.append(pt_path)

                rows.append(
                    {
                        cfg["schema"]["case_id_col"]: case_id,
                        cfg["schema"]["slide_id_col"]: slide_id,
                        cfg["schema"]["label_col"]: class_name,
                    }
                )

    # Remove stale synthetic .pt files if config shrunk dataset size.
    expected_pts = set(generated_files)
    for existing in sorted(pt_dir.glob("*.pt")):
        if existing not in expected_pts:
            _make_writable(existing)
            existing.unlink()

    _make_writable(csv_path)
    with csv_path.open("w", encoding="utf-8", newline="\n") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                cfg["schema"]["case_id_col"],
                cfg["schema"]["slide_id_col"],
                cfg["schema"]["label_col"],
            ],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
    _make_readonly(csv_path)

    print(
        f"Generated deterministic synthetic dataset: {len(rows)} slides across "
        f"{patient_counter} patients in {data_dir} (read-only)."
    )

    if write_checksums:
        root = repo_root()
        checksum_path = paths["checksum_file"]
        checksum_path.parent.mkdir(parents=True, exist_ok=True)
        targets = [csv_path] + sorted(generated_files)
        lines = [
            f"{_sha256(p)}  {p.relative_to(root).as_posix()}"
            for p in targets
        ]
        checksum_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        print(f"Wrote {len(lines)} SHA-256 checksums to {checksum_path}.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write-checksums",
        action="store_true",
        help="Write/refresh metadata/checksums.sha256 for the generated synthetic dataset.",
    )
    args = parser.parse_args()
    generate_synthetic(write_checksums=args.write_checksums)


if __name__ == "__main__":
    main()
