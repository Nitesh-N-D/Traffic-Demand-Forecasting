# Gridlock 2.0 - Demand Forecasting

Tabular regression platform for the Flipkart Gridlock Hackathon. It predicts normalized `demand` from geohash, time, road, vehicle, landmark, weather, and temperature features.

## Run

```powershell
.\venv\Scripts\Activate.ps1
python run_eda.py
python train.py
python predict.py
streamlit run src/dashboard/app.py
```

Outputs are written to `artifacts/`, `logs/`, `data/profiles/`, and `submissions/submission.csv`.
