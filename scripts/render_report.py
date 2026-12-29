"""Render the parameterized Quarto HTML report into the dataset's ignored output directory.

Sanitizes inherited QUARTO_* variables for space-path safety and guarantees no stray
HTML or *_files artifacts remain inside reports/ after rendering.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

from repro_config import get_dataset_paths, load_config, repo_root


def _sanitized_env() -> dict[str, str]:
    env = dict(os.environ)
    prefix = Path(sys.prefix).resolve()
    bin_dir = prefix / ("Scripts" if os.name == "nt" else "bin")
    exe_ext = ".exe" if os.name == "nt" else ""

    # Preserve valid conda-forge QUARTO_* paths and repair any space-mangled or missing ones.
    expected = {
        "QUARTO_DENO": bin_dir / f"deno{exe_ext}",
        "QUARTO_PANDOC": bin_dir / f"pandoc{exe_ext}",
        "QUARTO_ESBUILD": bin_dir / f"esbuild{exe_ext}",
        "QUARTO_TYPST": bin_dir / f"typst{exe_ext}",
        "QUARTO_TYPST_GATHER": bin_dir / f"typst-gather{exe_ext}",
        "QUARTO_SHARE_PATH": prefix / ("Library/share/quarto" if os.name == "nt" else "share/quarto"),
    }
    for key, candidate in expected.items():
        val = env.get(key)
        if (not val or not Path(val).exists()) and candidate.exists():
            env[key] = str(candidate)

    # Drop stale build-host paths (e.g., /opt/conda-bld/... in QUARTO_DENO_DOM) that do not exist.
    for key in list(env):
        if key.startswith("QUARTO_") and key not in expected and key != "QUARTO_CONDA_PREFIX":
            val = env[key]
            if ("/" in val or "\\" in val) and not Path(val).exists():
                env.pop(key, None)

    env["QUARTO_PYTHON"] = sys.executable
    return env


def render_report(dataset: str) -> None:
    cfg = load_config()
    root = repo_root()
    paths = get_dataset_paths(cfg, dataset)
    out_dir = paths["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    qmd_rel = Path(cfg["report"]["source"])
    qmd_abs = root / qmd_rel
    out_name = str(cfg["report"]["output_filename"])
    dest_html = out_dir / out_name

    if not qmd_abs.is_file():
        sys.exit(f"ERROR: Quarto source not found: {qmd_abs}")

    rendered_in_reports = qmd_abs.with_suffix(".html")
    files_dir_in_reports = qmd_abs.parent / f"{qmd_abs.stem}_files"

    cmd = [
        "quarto",
        "render",
        str(qmd_rel.as_posix()),
        "-P",
        f"dataset:{dataset}",
        "--to",
        "html",
    ]
    print("Running:", " ".join(cmd))
    try:
        proc = subprocess.run(cmd, cwd=str(root), env=_sanitized_env(), check=False)
        if proc.returncode != 0:
            sys.exit(proc.returncode)

        if not rendered_in_reports.is_file():
            sys.exit(f"ERROR: Expected rendered report missing: {rendered_in_reports}")

        shutil.copy2(rendered_in_reports, dest_html)
        print(f"Rendered standalone Quarto report to {dest_html}")
    finally:
        if rendered_in_reports.exists():
            rendered_in_reports.unlink()
        if files_dir_in_reports.exists():
            shutil.rmtree(files_dir_in_reports, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["synthetic", "real"], default="synthetic")
    args = parser.parse_args()
    render_report(args.dataset)


if __name__ == "__main__":
    main()
