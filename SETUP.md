# Setup

```powershell
py -3.10 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python train.py
python predict.py
```

Place real competition files in `dataset/train.csv`, `dataset/test.csv`, and `dataset/sample_submission.csv`. If they are absent, the pipeline creates schema-correct synthetic data for local validation.
