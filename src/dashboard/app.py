"""Streamlit dashboard for tabular demand forecasting."""
from __future__ import annotations
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Gridlock 2.0 Demand Forecasting", layout="wide")
st.title("Gridlock 2.0 - Demand Forecasting Platform")
tabs = st.tabs(["Dataset Overview", "Demand Analytics", "Model Comparison", "Submission"])
with tabs[0]:
    st.header("Dataset Overview")
    train_path = Path("dataset/train.csv")
    test_path = Path("dataset/test.csv")
    if train_path.exists():
        train = pd.read_csv(train_path)
        st.metric("Train Rows", len(train))
        st.metric("Unique Geohashes", train["geohash"].nunique())
        st.dataframe(train.head(20), use_container_width=True)
    if test_path.exists():
        st.metric("Test Rows", len(pd.read_csv(test_path)))
with tabs[1]:
    st.header("Demand Analytics")
    if Path("dataset/train.csv").exists():
        train = pd.read_csv("dataset/train.csv")
        st.plotly_chart(px.histogram(train, x="demand", nbins=60, title="Demand Distribution"), use_container_width=True)
        st.plotly_chart(px.box(train, x="Weather", y="demand", title="Demand by Weather"), use_container_width=True)
with tabs[2]:
    st.header("Model Comparison")
    path = Path("logs/model_comparison.csv")
    if path.exists():
        comp = pd.read_csv(path)
        st.dataframe(comp, use_container_width=True)
        st.plotly_chart(px.bar(comp, x="model", y="rmse", title="Validation RMSE"), use_container_width=True)
    else:
        st.info("Run python train.py to generate model comparison.")
with tabs[3]:
    st.header("Submission")
    path = Path("submissions/submission.csv")
    if path.exists():
        st.dataframe(pd.read_csv(path).head(50), use_container_width=True)
    else:
        st.info("Run python predict.py to generate submission.csv.")
