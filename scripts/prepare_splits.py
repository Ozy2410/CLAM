"""Create patient-stratified k-fold splits using CLAM's Generic_WSI_Classification_Dataset.

Outputs are routed exclusively to outputs/reproduce_<dataset>/splits/ so upstream
splits/ files are never modified.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from repro_config import get_dataset_paths, load_config, repo_root

ROOT = repo_root()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataset_modules.dataset_generic import Generic_WSI_Classification_Dataset, save_splits  # noqa: E402


def prepare_splits(dataset: str) -> None:
    cfg = load_config()
    paths = get_dataset_paths(cfg, dataset)
    seed = int(cfg["project"]["seed"])
    split_cfg = cfg["splits"]
    k = int(split_cfg["k"])
    val_frac = float(split_cfg["val_frac"])
    test_frac = float(split_cfg["test_frac"])
    label_frac = float(split_cfg["label_frac"])
    patient_strat = bool(split_cfg["patient_strat"])
    patient_voting = str(split_cfg["patient_voting"])

    wsi_dataset = Generic_WSI_Classification_Dataset(
        csv_path=str(paths["csv_path"]),
        shuffle=False,
        seed=seed,
        print_info=True,
        label_dict=dict(cfg["schema"]["label_dict"]),
        patient_strat=patient_strat,
        label_col=str(cfg["schema"]["label_col"]),
        patient_voting=patient_voting,
    )

    cls_ids = wsi_dataset.patient_cls_ids if patient_strat else wsi_dataset.slide_cls_ids
    num_per_cls = np.array([len(ids) for ids in cls_ids], dtype=int)
    val_num = np.maximum(1, np.round(num_per_cls * val_frac).astype(int))
    test_num = np.maximum(1, np.round(num_per_cls * test_frac).astype(int))

    if np.any(num_per_cls - val_num - test_num < 1):
        raise ValueError(
            f"Dataset '{dataset}' has class counts {num_per_cls.tolist()}, which is too small "
            f"for val_num={val_num.tolist()} and test_num={test_num.tolist()}."
        )

    split_dir = paths["output_dir"] / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)

    wsi_dataset.create_splits(k=k, val_num=val_num, test_num=test_num, label_frac=label_frac)
    for fold in range(k):
        wsi_dataset.set_splits()
        descriptor_df = wsi_dataset.test_split_gen(return_descriptor=True)
        splits = wsi_dataset.return_splits(from_id=True)
        save_splits(splits, ["train", "val", "test"], str(split_dir / f"splits_{fold}.csv"))
        save_splits(
            splits,
            ["train", "val", "test"],
            str(split_dir / f"splits_{fold}_bool.csv"),
            boolean_style=True,
        )
        descriptor_df.to_csv(split_dir / f"splits_{fold}_descriptor.csv")

    print(f"Saved {k} patient-stratified splits for '{dataset}' into {split_dir}.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["synthetic", "real"], default="synthetic")
    args = parser.parse_args()
    prepare_splits(args.dataset)


if __name__ == "__main__":
    main()
