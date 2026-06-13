# Deployment Guide

Run locally:

```powershell
streamlit run src/dashboard/app.py --server.port 8501
```

Docker base: `python:3.11-slim`, install `requirements.txt`, expose `8501`, and run Streamlit.
