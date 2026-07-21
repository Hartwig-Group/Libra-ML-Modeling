"""Trains a DimeNet model on a dataset."""

import json
import os
from pathlib import Path

import lightning as L
import numpy as np
import torch
from lightning.pytorch.callbacks import Callback, EarlyStopping, LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger, TensorBoardLogger
from model import GeoGNN, GeoGNNDatamodule  # type: ignore

os.environ["SLURM_JOB_NAME"] = "bash"
torch.set_float32_matmul_precision("high")


def main(
    lit_json_path: Path,
    seed: int | None = None,
    folder_name: Path = Path("models/training-20"),
    mlp_dropout: float = 0.1,
) -> None:
    """This script trains a DimeNet model on a dataset."""
    L.seed_everything(seed, workers=True)
    print(f"mlp_dropout={mlp_dropout}")

    # Create a folder for the split
    model_folder = folder_name / f"seed_{seed}"

    datamodule = GeoGNNDatamodule(
        literature_json=lit_json_path,
        sample_dir=Path("data/vaskas-space/data/coordinates_molSimplify"),
        topo_dir=None,
        batch_size=16,
        num_workers=16,
    )

    with open(lit_json_path) as f:
        train_ddG = np.asarray(json.load(f)["train"]["ddG"], dtype=np.float64)
    target_mean = float(train_ddG.mean())
    target_std = float(train_ddG.std())
    print(f"Target standardization: mean={target_mean:.4f} std={target_std:.4f}")

    model = GeoGNN(
        learning_rate=1e-4,
        scheduler_patience=10,
        weight_decay=1e-4,
        mlp_dropout=mlp_dropout,
        target_mean=target_mean,
        target_std=target_std,
    )

    # Callbacks
    checkpoint_callback = ModelCheckpoint(
        filename="{epoch}-{val_loss:.3f}",
        monitor="val_loss",
        save_top_k=3,
        save_last=True,
    )
    lr_monitor = LearningRateMonitor(logging_interval="step")
    early_stopping = EarlyStopping(monitor="val_loss", mode="min", patience=25)

    # Logger
    tb_logger = TensorBoardLogger(model_folder)
    csv_logger = CSVLogger(model_folder, version=tb_logger.version)

    trainer = L.Trainer(
        deterministic=False,
        max_epochs=500,
        logger=[tb_logger, csv_logger],
        callbacks=[checkpoint_callback, lr_monitor, early_stopping],
        gradient_clip_val=0.25,
        enable_progress_bar=True,
        enable_model_summary=True,
        log_every_n_steps=5,
        fast_dev_run=False,
    )

    trainer.fit(model, datamodule=datamodule)

    results = trainer.test(model, datamodule=datamodule, ckpt_path="last")

    # Save inputs for reproducibility and predictions
    args_dict = {
        "seed": seed,
        "mlp_dropout": mlp_dropout,
        "json_path": str(lit_json_path),
        "best_ckpt": str(checkpoint_callback.best_model_path),
        "train_loss": results[0]["test_loss/dataloader_idx_0"],
        "val_loss": results[1]["test_loss/dataloader_idx_1"],
        "test_loss": results[2]["test_loss/dataloader_idx_2"],
    }

    args_json = model_folder / f"lightning_logs/version_{tb_logger.version}/args.json"

    with open(args_json, "w") as f:
        json.dump(args_dict, f, indent=4)


if __name__ == "__main__":
    print("Starting training...")
    from sys import argv

    seed = argv[1] if len(argv) > 1 else 0
    seed = int(seed)

    json_path = Path("data/split-20.json")
    main(lit_json_path=json_path, seed=seed)
