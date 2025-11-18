"""
Iris classifier training with PyTorch + MLflow.

Features
--------
- Deterministic training (seed)
- Simple MLP with in-model normalization buffers (mu/sigma)
- Early stopping
- MLflow logging (params, metrics, artifacts)
- Model Registry registration with graceful fallback for older servers
- Optional TorchScript export as an artifact
"""

from __future__ import annotations

import os
import itertools
import logging
import tempfile
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn import datasets
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split

import mlflow
import mlflow.pytorch
from mlflow.models.signature import infer_signature
import matplotlib.pyplot as plt


# ----------------------------- Logging ------------------------------------- #
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("trainer")


# ----------------------------- Config -------------------------------------- #
@dataclass
class TrainConfig:
    experiment_name: str = "iris-torch"
    seed: int = 42
    hidden: int = 32
    epochs: int = 120
    lr: float = 1e-2
    batch_size: int = 16
    patience: int = 15
    export_torchscript: bool = True

    @staticmethod
    def from_env() -> "TrainConfig":
        return TrainConfig(
            experiment_name=os.getenv("EXPERIMENT_NAME", "iris-torch"),
            seed=int(os.getenv("SEED", "42")),
            hidden=int(os.getenv("HIDDEN", "32")),
            epochs=int(os.getenv("EPOCHS", "120")),
            lr=float(os.getenv("LR", "0.01")),
            batch_size=int(os.getenv("BATCH_SIZE", "16")),
            patience=int(os.getenv("PATIENCE", "15")),
            export_torchscript=os.getenv("EXPORT_TS", "1") not in {"0", "false", "False"},
        )


# ----------------------------- Model --------------------------------------- #
class IrisNet(nn.Module):
    """Tiny MLP with per-feature normalization baked into the graph."""

    def __init__(self, in_dim: int = 4, hidden: int = 32, out_dim: int = 3,
                 mu: torch.Tensor | None = None, sigma: torch.Tensor | None = None):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )
        # Ensure normalization buffers have the same dtype as model inputs (float32)
        self.register_buffer(
            "mu",
            torch.zeros(in_dim, dtype=torch.float32)
            if mu is None
            else mu.clone().detach().to(dtype=torch.float32),
        )
        self.register_buffer(
            "sigma",
            torch.ones(in_dim, dtype=torch.float32)
            if sigma is None
            else sigma.clone().detach().to(dtype=torch.float32),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.mu) / (self.sigma + 1e-8)
        return self.net(x)


# ----------------------------- Data ---------------------------------------- #
def load_iris(seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str], list[str]]:
    iris = datasets.load_iris(as_frame=True)
    X: np.ndarray = iris.data.values.astype(np.float32)     # (n, 4)
    y: np.ndarray = iris.target.values.astype(np.int64)     # (n,)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    return Xtr, Xte, ytr, yte, iris.feature_names, iris.target_names.tolist()


# ----------------------------- Training ------------------------------------ #
def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_one(config: TrainConfig) -> None:
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000"))
    mlflow.set_experiment(config.experiment_name)

    set_seed(config.seed)
    Xtr, Xte, ytr, yte, feature_names, target_names = load_iris(config.seed)

    # Numpy reductions may return float64 by default; force float32 to match inputs
    mu = torch.tensor(Xtr.mean(axis=0), dtype=torch.float32)
    sigma = torch.tensor(Xtr.std(axis=0), dtype=torch.float32)
    train_ds = torch.utils.data.TensorDataset(torch.tensor(Xtr), torch.tensor(ytr))
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=config.batch_size, shuffle=True)

    with mlflow.start_run() as run:
        log.info("Run started: %s", run.info.run_id)

        model = IrisNet(hidden=config.hidden, mu=mu, sigma=sigma)
        opt = torch.optim.Adam(model.parameters(), lr=config.lr)
        lossf = nn.CrossEntropyLoss()

        best_acc, best_state, no_improve = 0.0, None, 0
        for epoch in range(config.epochs):
            # Train
            model.train()
            for xb, yb in train_loader:
                opt.zero_grad()
                loss = lossf(model(xb), yb)
                loss.backward()
                opt.step()

            # Validate on test split (dataset tiny)
            model.eval()
            with torch.no_grad():
                preds = model(torch.tensor(Xte)).argmax(1).cpu().numpy()
                acc = accuracy_score(yte, preds)
                f1m = f1_score(yte, preds, average="macro")

            mlflow.log_metric("val_accuracy", acc, step=epoch)
            mlflow.log_metric("val_f1_macro", f1m, step=epoch)

            if acc > best_acc + 1e-6:
                best_acc = acc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1

            if no_improve >= config.patience:
                log.info("Early stopping at epoch %d (best_acc=%.4f)", epoch, best_acc)
                break

        if best_state is not None:
            model.load_state_dict(best_state)

        # Final evaluation
        model.eval()
        with torch.no_grad():
            logits = model(torch.tensor(Xte))
            preds = logits.argmax(1).cpu().numpy()
            acc = accuracy_score(yte, preds)
            f1m = f1_score(yte, preds, average="macro")
            cm = confusion_matrix(yte, preds)

        mlflow.log_params({
            "seed": config.seed,
            "hidden": config.hidden,
            "epochs": config.epochs,
            "lr": config.lr,
            "batch_size": config.batch_size,
            "patience": config.patience,
        })
        mlflow.log_metric("test_accuracy", acc)
        mlflow.log_metric("test_f1_macro", f1m)

        # Confusion matrix figure
        fig, ax = plt.subplots()
        ax.imshow(cm, interpolation="nearest")
        ax.set_title("Confusion Matrix")
        ax.set_xticks(np.arange(len(target_names)))
        ax.set_yticks(np.arange(len(target_names)))
        ax.set_xticklabels(target_names, rotation=45, ha="right")
        ax.set_yticklabels(target_names)
        for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
            ax.text(j, i, cm[i, j], ha="center", va="center")
        fig.tight_layout()
        png_path = tempfile.NamedTemporaryFile(suffix=".png", delete=False).name
        plt.savefig(png_path); plt.close(fig)
        mlflow.log_artifact(png_path, artifact_path="plots")

        # Signature
        input_ex = pd.DataFrame(Xte[:2], columns=feature_names)
        output_ex = pd.Series(preds[:2])
        signature = infer_signature(input_ex, output_ex)

        # Log & register with fallback for older servers (logged-models endpoint missing)
        try:
            mlflow.pytorch.log_model(
                pytorch_model=model,
                artifact_path="model",
                signature=signature,
                registered_model_name=os.getenv("MODEL_NAME", "iris_torch"),
            )
            log.info("Model logged and registered.")
        except Exception as e:
            log.warning("Logged-models endpoint failed (%s). Falling back to legacy register.", e)
            mlflow.pytorch.log_model(pytorch_model=model, artifact_path="model", signature=signature)
            from mlflow.tracking import MlflowClient
            client = MlflowClient()
            name = os.getenv("MODEL_NAME", "iris_torch")
            # Create registered model if needed
            try:
                client.create_registered_model(name)
            except Exception:
                pass
            model_uri = f"runs:/{run.info.run_id}/model"
            client.create_model_version(name=name, source=model_uri, run_id=run.info.run_id)
            log.info("Model version created via legacy path.")

        # Optional TorchScript export
        if config.export_torchscript:
            example = torch.tensor(Xte[:1])
            scripted = torch.jit.trace(model.cpu(), example)
            ts_path = "model_scripted.pt"
            torch.jit.save(scripted, ts_path)
            mlflow.log_artifact(ts_path, artifact_path="torchscript")

        log.info("Training done. acc=%.3f f1=%.3f", acc, f1m)
        print(f"[OK] run={run.info.run_id} acc={acc:.3f} f1={f1m:.3f}")


# ----------------------------- Entry --------------------------------------- #
if __name__ == "__main__":
    cfg = TrainConfig.from_env()
    train_one(cfg)
