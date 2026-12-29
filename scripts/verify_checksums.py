"""Verify or generate SHA-256 checksums and validate CLAM dataset schema.

Uses space-safe parsing (`maxsplit=1`) and keeps synthetic CI checksums
(metadata/checksums.sha256) strictly separate from local private checksums
(metadata/checksums-real.sha256).
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import pandas as pd

from repro_config import get_dataset_paths, load_config, repo_root


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_schema(cfg: dict, dataset: str) -> pd.DataFrame:
    paths = get_dataset_paths(cfg, dataset)
    csv_path = paths["csv_path"]
    pt_dir = paths["data_dir"] / "pt_files"

    if not csv_path.is_file():
        sys.exit(
            f"ERROR: Missing labels CSV for '{dataset}': {csv_path}\n"
            f"See data/raw/README.md for the expected layout."
        )
    if not pt_dir.is_dir():
        sys.exit(
            f"ERROR: Missing feature directory for '{dataset}': {pt_dir}\n"
            f"See data/raw/README.md for the expected layout."
        )

    df = pd.read_csv(csv_path)
    req_cols = [
        cfg["schema"]["case_id_col"],
        cfg["schema"]["slide_id_col"],
        cfg["schema"]["label_col"],
    ]
    missing_cols = [c for c in req_cols if c not in df.columns]
    if missing_cols:
        sys.exit(f"ERROR: {csv_path} missing required columns: {missing_cols}")

    if df.empty:
        sys.exit(f"ERROR: {csv_path} contains zero rows.")

    label_dict = cfg["schema"]["label_dict"]
    unknown = sorted(set(df[cfg["schema"]["label_col"]].astype(str)) - set(label_dict.keys()))
    if unknown:
        sys.exit(
            f"ERROR: {csv_path} has labels not in config.toml [schema.label_dict]: {unknown}"
        )

    missing_pts = [
        sid
        for sid in df[cfg["schema"]["slide_id_col"]].astype(str)
        if not (pt_dir / f"{sid}.pt").is_file()
    ]
    if missing_pts:
        sys.exit(
            f"ERROR: {len(missing_pts)} slide feature files missing under {pt_dir} "
            f"(first 5: {missing_pts[:5]})."
        )

    return df


def generate_checksums(cfg: dict, dataset: str) -> None:
    df = validate_schema(cfg, dataset)
    root = repo_root()
    paths = get_dataset_paths(cfg, dataset)
    pt_dir = paths["data_dir"] / "pt_files"
    slide_ids = sorted(df[cfg["schema"]["slide_id_col"]].astype(str).unique())

    targets = [paths["csv_path"]] + [pt_dir / f"{sid}.pt" for sid in slide_ids]
    checksum_path = paths["checksum_file"]
    checksum_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{sha256_file(p)}  {p.relative_to(root).as_posix()}" for p in targets]
    checksum_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {len(lines)} SHA-256 checksums for '{dataset}' to {checksum_path}.")


def verify_checksums(cfg: dict, dataset: str) -> None:
    root = repo_root()
    paths = get_dataset_paths(cfg, dataset)
    checksum_path = paths["checksum_file"]

    if not checksum_path.is_file():
        if dataset == "real":
            sys.exit(
                f"ERROR: Private checksum manifest not found: {checksum_path}\n"
                f"1. Place your private labels.csv and pt_files/*.pt in {paths['data_dir']}\n"
                f"2. Mark raw files read-only (chmod a-w data/raw/real/labels.csv data/raw/real/pt_files/*.pt)\n"
                f"3. Run: pixi run hash-real\n"
                f"4. Then run: pixi run reproduce-real"
            )
        sys.exit(f"ERROR: Checksum file not found: {checksum_path}")

    raw_lines = [
        ln.strip()
        for ln in checksum_path.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    if not raw_lines:
        sys.exit(f"ERROR: Checksum file is empty: {checksum_path}")

    failures: list[str] = []
    verified = 0
    for idx, line in enumerate(raw_lines, start=1):
        parts = line.split(maxsplit=1)
        if len(parts) != 2:
            failures.append(f"Line {idx}: malformed checksum entry")
            continue
        expected, rel_path = parts[0].lower(), parts[1].strip().lstrip("*")
        target = root / rel_path
        if not target.is_file():
            failures.append(f"MISSING: {rel_path}")
            continue
        actual = sha256_file(target).lower()
        if actual != expected:
            failures.append(f"MISMATCH: {rel_path} (expected {expected[:12]}..., got {actual[:12]}...)")
        else:
            verified += 1

    if failures:
        sys.exit(
            f"ERROR: Checksum verification failed for '{dataset}' ({len(failures)} error(s)):\n"
            + "\n".join(f"  - {m}" for m in failures[:10])
        )

    df = validate_schema(cfg, dataset)
    print(
        f"Verified {verified} SHA-256 checksums and dataset schema for '{dataset}' "
        f"({len(df)} slides, {df[cfg['schema']['case_id_col']].nunique()} patients)."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["synthetic", "real"], default="synthetic")
    parser.add_argument(
        "--generate",
        action="store_true",
        help="Compute and write the dataset's SHA-256 manifest instead of verifying.",
    )
    args = parser.parse_args()
    cfg = load_config()
    if args.generate:
        generate_checksums(cfg, args.dataset)
    else:
        verify_checksums(cfg, args.dataset)


if __name__ == "__main__":
    main()
