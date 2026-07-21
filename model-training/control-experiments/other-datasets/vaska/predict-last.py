"""Runs inference with trained DimeNet models.

For every ``args.json`` found under ``training_logs``, this predicts the test split using both
the ``last.ckpt`` and the best checkpoint recorded in ``args.json``. For each checkpoint it prints
the R², MAE and RMSE on the test split and writes the predictions to ``results-last.json`` /
``results-best.json`` next to the ``args.json``.
"""

from pathlib import Path

import typer


def main(training_logs: Path) -> None:
    """Predicts the test split with trained DimeNet models and reports metrics."""
    import json

    import lightning as L
    import numpy as np
    import torch
    from lightning.pytorch.accelerators import find_usable_cuda_devices
    from model import GeoGNN, GeoGNNDatamodule

    torch.set_float32_matmul_precision("high")

    def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
        """Returns R², MAE and RMSE between true and predicted values."""
        err = y_pred - y_true
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err**2)))
        ss_res = float(np.sum(err**2))
        ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
        return {"r2": r2, "mae": mae, "rmse": rmse}

    def predict(ckpt_path: Path, datamodule: GeoGNNDatamodule) -> np.ndarray:
        """Loads a checkpoint and returns the concatenated test predictions."""
        model = GeoGNN.load_from_checkpoint(ckpt_path)

        trainer = L.Trainer(
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            devices=find_usable_cuda_devices(1),
        )

        preds = trainer.predict(model=model, datamodule=datamodule)
        # ``preds`` is a list of per-batch tensors; the last batch may be a 0-dim tensor.
        preds = [p.unsqueeze(0) if p.dim() == 0 else p for p in preds]
        return torch.cat(preds).numpy().astype(np.float64)

    arg_jsons = sorted([x for x in training_logs.rglob("args.json")])
    print(f"Found {len(arg_jsons)} args.json files.")

    for arg_json in arg_jsons:
        with open(arg_json) as f:
            args = json.load(f)

        best_ckpt_path = Path(args["best_ckpt"])
        last_ckpt_path = best_ckpt_path.parent / "last.ckpt"
        lit_json_path = Path(args["json_path"])

        with open(lit_json_path) as f:
            split = json.load(f)
        y_true = np.asarray(split["test"]["ddG"], dtype=np.float64)

        print(f"\n=== {arg_json} ({len(y_true)} test samples) ===")

        for label, ckpt_path in (("last", last_ckpt_path), ("best", best_ckpt_path)):
            if not ckpt_path.exists():
                print(f"[{label}] checkpoint not found: {ckpt_path} -- skipping.")
                continue

            datamodule = GeoGNNDatamodule(
                literature_json=lit_json_path,
                sample_dir=Path("data/vaskas-space/data/coordinates_molSimplify"),
                topo_dir=None,
                batch_size=32,
                num_workers=16,
            )

            y_pred = predict(ckpt_path, datamodule)
            metrics = compute_metrics(y_true, y_pred)
            print(
                f"[{label}] {ckpt_path.name}  "
                f"R2={metrics['r2']:.4f}  MAE={metrics['mae']:.4f}  RMSE={metrics['rmse']:.4f}"
            )

            out = json.loads(json.dumps(split))  # deep copy
            out["test"]["y_pred"] = y_pred.tolist()
            out["test"]["metrics"] = metrics

            with open(arg_json.parent / f"results-{label}.json", "w") as f:
                json.dump(out, f, indent=4)


if __name__ == "__main__":
    typer.run(main)
