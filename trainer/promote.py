"""
Promote latest registered model version to a target stage (default: Production).
"""

from __future__ import annotations

import os
import sys
from mlflow.tracking import MlflowClient


def main() -> None:
    uri = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    name = os.getenv("MODEL_NAME", "iris_torch")
    stage = os.getenv("MODEL_STAGE", "Production")

    client = MlflowClient(tracking_uri=uri)
    versions = [int(m.version) for m in client.search_model_versions(f"name='{name}'")]
    if not versions:
        sys.exit(f"No versions found for model '{name}'. Run training first.")

    v = str(max(versions))
    client.transition_model_version_stage(name, v, stage, archive_existing_versions=True)
    print(f"[OK] Promoted {name} version {v} -> {stage}")


if __name__ == "__main__":
    main()
