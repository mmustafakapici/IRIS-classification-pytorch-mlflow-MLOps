"""
Gradio UI for Iris inference.

Tabs
----
- Single: sliders for one sample
- Batch : editable dataframe, returns per-row predictions with probabilities
"""

from __future__ import annotations

import os
from typing import Dict

import gradio as gr
import numpy as np
import pandas as pd
import requests

API_URL = os.getenv("API_URL", "http://api:8000")
PORT = int(os.getenv("PORT", "7860"))
CLASS_NAMES = ["setosa", "versicolor", "virginica"]


def predict_one(sepal_length: float, sepal_width: float, petal_length: float, petal_width: float):
    payload = {"instances": [[sepal_length, sepal_width, petal_length, petal_width]]}
    try:
        r = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
        r.raise_for_status()
        res = r.json()
        probs = res["probabilities"][0]
        label = CLASS_NAMES[res["predictions"][0]]
        return label, {CLASS_NAMES[i]: float(probs[i]) for i in range(3)}
    except Exception as e:
        return gr.update(value=f"Error: {e}", visible=True), None


def predict_batch(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    cols = ["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"]
    payload = {"instances": df[cols].values.tolist()}
    try:
        r = requests.post(f"{API_URL}/predict", json=payload, timeout=30)
        r.raise_for_status()
        res = r.json()
        out = df.copy()
        probs = np.array(res["probabilities"])
        out["pred"] = res["predictions"]
        out["label"] = res["labels"]
        out["p_setosa"] = probs[:, 0]
        out["p_versicolor"] = probs[:, 1]
        out["p_virginica"] = probs[:, 2]
        return out
    except Exception as e:
        return pd.DataFrame({"error": [str(e)]})


with gr.Blocks(title="Iris Inference • Gradio") as demo:
    gr.Markdown(f"## 🌸 Iris Inference • Gradio\nAPI: `{API_URL}`")

    with gr.Tab("Single"):
        s1 = gr.Slider(4.0, 8.5, 5.1, step=0.1, label="sepal length (cm)")
        s2 = gr.Slider(2.0, 4.5, 3.5, step=0.1, label="sepal width (cm)")
        s3 = gr.Slider(1.0, 7.0, 1.4, step=0.1, label="petal length (cm)")
        s4 = gr.Slider(0.0, 2.5, 0.2, step=0.1, label="petal width (cm)")
        btn = gr.Button("Predict")
        label = gr.Label(num_top_classes=3)
        probs = gr.Label(label="Probabilities")
        btn.click(predict_one, [s1, s2, s3, s4], [label, probs])

    with gr.Tab("Batch"):
        example = pd.DataFrame(
            [[5.1, 3.5, 1.4, 0.2], [6.1, 3.0, 4.6, 1.4]],
            columns=["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"],
        )
        df_in = gr.Dataframe(value=example, wrap=True, headers=list(example.columns), label="Input")
        run = gr.Button("Predict (batch)")
        df_out = gr.Dataframe(label="Output")
        run.click(predict_batch, inputs=df_in, outputs=df_out)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=PORT)
