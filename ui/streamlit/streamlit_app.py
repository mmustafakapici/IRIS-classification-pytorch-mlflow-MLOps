"""
Streamlit UI for Iris inference.

- Sidebar: single example sliders + predict
- Main: editable table for batch prediction
"""

from __future__ import annotations

import os
import time
from typing import List

import numpy as np
import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://api:8000")
CLASS_NAMES: List[str] = ["setosa", "versicolor", "virginica"]

st.set_page_config(page_title="Iris Inference (Streamlit)", page_icon="🌸", layout="centered")
st.title("🌸 Iris Inference • Streamlit")
st.caption(f"API: {API_URL}")

# ----------------------------- Single -------------------------------------- #
with st.sidebar:
    st.header("Single Example")
    s1 = st.slider("sepal length (cm)", 4.0, 8.5, 5.1, 0.1)
    s2 = st.slider("sepal width (cm)",  2.0, 4.5, 3.5, 0.1)
    s3 = st.slider("petal length (cm)", 1.0, 7.0, 1.4, 0.1)
    s4 = st.slider("petal width (cm)",  0.0, 2.5, 0.2, 0.1)

    if st.button("Predict (single)"):
        payload = {"instances": [[s1, s2, s3, s4]]}
        t0 = time.time()
        try:
            r = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
            r.raise_for_status()
            res = r.json()
            latency = (time.time() - t0) * 1000
            st.success(f"Label: **{res['labels'][0]}**  |  Pred: {res['predictions'][0]}  |  {latency:.1f} ms")
            probs = pd.Series(res["probabilities"][0], index=CLASS_NAMES)
            st.bar_chart(probs)
        except Exception as e:
            st.error(f"Request failed: {e}")

# ----------------------------- Batch --------------------------------------- #
st.header("Batch Prediction")
example = pd.DataFrame(
    [[5.1, 3.5, 1.4, 0.2], [6.1, 3.0, 4.6, 1.4]],
    columns=["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"],
)
edited = st.data_editor(example, num_rows="dynamic", use_container_width=True, key="editor")

if st.button("Predict (batch)"):
    payload = {"instances": edited.values.tolist()}
    try:
        r = requests.post(f"{API_URL}/predict", json=payload, timeout=20)
        r.raise_for_status()
        res = r.json()
        out = edited.copy()
        out["pred"] = res["predictions"]
        out["label"] = res["labels"]
        p = np.array(res["probabilities"])
        out["p_setosa"] = p[:, 0]
        out["p_versicolor"] = p[:, 1]
        out["p_virginica"] = p[:, 2]
        st.dataframe(out, use_container_width=True)
    except Exception as e:
        st.error(f"Request failed: {e}")
