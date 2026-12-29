"""Train and evaluate CLAM k-fold models on either synthetic or real private datasets.

Both modes execute the identical CLAM model, training loop, evaluation loop, and
attention summary extraction driven solely by config.toml.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.metadata
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from repro_config import get_dataset_paths, load_config, repo_root, seed_everything

ROOT = repo_root()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataset_modules.dataset_generic import Generic_MIL_Dataset  # noqa: E402
from utils.core_utils import train as clam_train  # noqa: E402
from utils.eval_utils import eval as clam_eval  # noqa: E402
from utils.file_utils import save_pkl  # noqa: E402


def _git_info() -> dict[str, object]:
    def _run(args: list[str]) -> str:
        try:
            proc = subprocess.run(
                args, cwd=str(ROOT), capture_output=True, text=True, check=False
            )
            return proc.stdout.strip() if proc.returncode == 0 else ""
        except OSError:
            return ""

    return {
        "commit": _run(["git", "rev-parse", "--short", "HEAD"]) or "unknown",
        "dirty": bool(_run(["git", "status", "--porcelain"])),
    }


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def _extract_attention_summary(
    model: torch.nn.Module,
    split_dataset,
    fold: int,
    k_top: int,
    device: torch.device,
) -> list[dict[str, object]]:
    """Compute per-slide attention concentration metrics without synthetic-only shortcuts."""
    records: list[dict[str, object]] = []
    model.eval()
    slide_ids = split_dataset.slide_data["slide_id"].tolist()

    with torch.inference_mode():
        for idx in range(len(split_dataset)):
            features, label = split_dataset[idx]
            features = features.to(device)
            logits, y_prob, y_hat, a_raw, _ = model(features)

            # Support both single-branch (1 x N) and multi-branch (K x N) attention.
            probs = y_prob.squeeze(0).cpu().numpy()
            pred = int(y_hat.item())
            branch_idx = 0 if a_raw.shape[0] == 1 else pred
            attn = F.softmax(a_raw[branch_idx], dim=0).cpu().numpy()

            n_patches = int(attn.shape[0])
            top_k = min(k_top, n_patches)
            top_k_mass = float(np.sort(attn)[-top_k:].sum())
            max_attn = float(attn.max())
            entropy = float(-np.sum(attn * np.log(np.clip(attn, 1e-12, 1.0))))
            norm_entropy = float(entropy / np.log(max(n_patches, 2)))

            records.append(
                {
                    "fold": fold,
                    "slide_id": str(slide_ids[idx]),
                    "true_label": int(label),
                    "pred_label": pred,
                    "prob_pos": float(probs[1] if len(probs) > 1 else probs[0]),
                    "n_patches": n_patches,
                    "max_attn": max_attn,
                    "topk_attn_mass": top_k_mass,
                    "normalized_entropy": norm_entropy,
                }
            )
    return records


def run_clam(dataset_name: str) -> None:
    t0 = time.perf_counter()
    cfg = load_config()
    paths = get_dataset_paths(cfg, dataset_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    seed = int(cfg["project"]["seed"])
    k_folds = int(cfg["splits"]["k"])
    label_dict = dict(cfg["schema"]["label_dict"])
    n_classes = len(set(label_dict.values()))
    embed_dim = int(cfg["schema"]["embed_dim"])

    out_dir = paths["output_dir"]
    split_dir = out_dir / "splits"
    train_dir = out_dir / "train"
    eval_dir = out_dir / "eval"
    train_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    if not split_dir.is_dir():
        raise FileNotFoundError(
            f"Split directory missing: {split_dir}. Run scripts/prepare_splits.py first."
        )

    seed_everything(seed)

    mil_dataset = Generic_MIL_Dataset(
        csv_path=str(paths["csv_path"]),
        data_dir=str(paths["data_dir"]),
        shuffle=False,
        seed=seed,
        print_info=True,
        label_dict=label_dict,
        patient_strat=bool(cfg["splits"]["patient_strat"]),
        label_col=str(cfg["schema"]["label_col"]),
        patient_voting=str(cfg["splits"]["patient_voting"]),
        ignore=[],
    )

    model_cfg = cfg["model"]
    train_cfg = cfg["training"]

    train_args = argparse.Namespace(
        n_classes=n_classes,
        embed_dim=embed_dim,
        max_epochs=int(train_cfg["max_epochs"]),
        lr=float(train_cfg["lr"]),
        reg=float(train_cfg["reg"]),
        seed=seed,
        k=k_folds,
        results_dir=str(train_dir),
        split_dir=str(split_dir),
        log_data=bool(train_cfg["log_data"]),
        testing=bool(train_cfg["testing"]),
        early_stopping=bool(train_cfg["early_stopping"]),
        opt=str(train_cfg["opt"]),
        drop_out=float(model_cfg["drop_out"]),
        bag_loss=str(model_cfg["bag_loss"]),
        model_type=str(model_cfg["model_type"]),
        weighted_sample=bool(train_cfg["weighted_sample"]),
        model_size=str(model_cfg["model_size"]),
        no_inst_cluster=bool(model_cfg["no_inst_cluster"]),
        inst_loss=str(model_cfg["inst_loss"]),
        subtyping=bool(model_cfg["subtyping"]),
        bag_weight=float(model_cfg["bag_weight"]),
        B=int(model_cfg["B"]),
        micro_average=False,
    )

    train_rows: list[dict[str, object]] = []
    eval_rows: list[dict[str, object]] = []
    attention_rows: list[dict[str, object]] = []

    for fold in range(k_folds):
        seed_everything(seed + fold)
        split_csv = split_dir / f"splits_{fold}.csv"
        train_split, val_split, test_split = mil_dataset.return_splits(
            from_id=False, csv_path=str(split_csv)
        )

        results_dict, test_auc, val_auc, test_acc, val_acc = clam_train(
            (train_split, val_split, test_split), fold, train_args
        )
        save_pkl(str(train_dir / f"split_{fold}_results.pkl"), results_dict)

        train_rows.append(
            {
                "fold": fold,
                "n_train": len(train_split),
                "n_val": len(val_split),
                "n_test": len(test_split),
                "val_auc": float(val_auc),
                "val_acc": float(val_acc),
                "test_auc": float(test_auc),
                "test_acc": float(test_acc),
            }
        )

        ckpt_path = train_dir / f"s_{fold}_checkpoint.pt"
        model, _, eval_test_error, eval_auc, pred_df = clam_eval(
            test_split, train_args, str(ckpt_path)
        )
        pred_df = pred_df.copy()
        pred_df.insert(0, "fold", fold)
        pred_df.to_csv(eval_dir / f"fold_{fold}.csv", index=False)

        eval_rows.append(
            {
                "fold": fold,
                "n_test": len(test_split),
                "test_auc": float(eval_auc),
                "test_acc": float(1.0 - eval_test_error),
                "test_error": float(eval_test_error),
            }
        )

        attention_rows.extend(
            _extract_attention_summary(
                model=model,
                split_dataset=test_split,
                fold=fold,
                k_top=int(model_cfg["B"]),
                device=device,
            )
        )

    train_summary_df = pd.DataFrame(train_rows)
    eval_summary_df = pd.DataFrame(eval_rows)
    attention_df = pd.DataFrame(attention_rows)

    train_summary_df.to_csv(out_dir / "train_summary.csv", index=False)
    eval_summary_df.to_csv(out_dir / "eval_summary.csv", index=False)
    attention_df.to_csv(out_dir / "attention_summary.csv", index=False)

    runtime_sec = round(time.perf_counter() - t0, 3)
    raw_df = pd.read_csv(paths["csv_path"])
    class_counts = (
        raw_df[cfg["schema"]["label_col"]].value_counts().sort_index().to_dict()
    )

    metadata = {
        "dataset": dataset_name,
        "task": cfg["project"]["task"],
        "seed": seed,
        "k_folds": k_folds,
        "n_slides": int(len(raw_df)),
        "n_patients": int(raw_df[cfg["schema"]["case_id_col"]].nunique()),
        "class_counts": {str(k): int(v) for k, v in class_counts.items()},
        "embed_dim": embed_dim,
        "model": dict(model_cfg),
        "training": dict(train_cfg),
        "device": str(device),
        "runtime_seconds": runtime_sec,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "git": _git_info(),
        "metrics_summary": {
            "mean_val_auc": float(train_summary_df["val_auc"].mean()),
            "std_val_auc": float(train_summary_df["val_auc"].std(ddof=1)) if k_folds > 1 else 0.0,
            "mean_test_auc": float(eval_summary_df["test_auc"].mean()),
            "std_test_auc": float(eval_summary_df["test_auc"].std(ddof=1)) if k_folds > 1 else 0.0,
            "mean_test_acc": float(eval_summary_df["test_acc"].mean()),
            "std_test_acc": float(eval_summary_df["test_acc"].std(ddof=1)) if k_folds > 1 else 0.0,
        },
        "software": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "torch": _pkg_version("torch"),
            "torchvision": _pkg_version("torchvision"),
            "numpy": _pkg_version("numpy"),
            "pandas": _pkg_version("pandas"),
            "scipy": _pkg_version("scipy"),
            "scikit-learn": _pkg_version("scikit-learn"),
            "matplotlib": _pkg_version("matplotlib"),
            "h5py": _pkg_version("h5py"),
        },
    }

    (out_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    print(
        f"\nCompleted CLAM '{dataset_name}' ({k_folds}-fold) in {runtime_sec:.2f}s | "
        f"Mean Test AUC: {metadata['metrics_summary']['mean_test_auc']:.4f} | "
        f"Mean Test Acc: {metadata['metrics_summary']['mean_test_acc']:.4f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["synthetic", "real"], default="synthetic")
    args = parser.parse_args()
    run_clam(args.dataset)


if __name__ == "__main__":
    main()
