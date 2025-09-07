# AquaPulse - MVP (Water)
This repository is a GitHub-ready package for the AquaPulse MVP (water loss detection + meter replacement recommendations).

## Contents
- `app/` : Streamlit app and helper utilities
- `data/` : Synthetic billing-style dataset (no labels)
- `notebooks/` : Jupyter notebook walk-through
- `docs/` : sample screenshots and description

## Quick start (local)
```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/app.py
```

## Notes
- The synthetic dataset is for demo only. Replace with utility CSV: columns CustomerID, Zone, Month, MonthlyConsumption, BilledConsumption
- The IsolationForest is used as a quick unsupervised anomaly detector for MVP.
