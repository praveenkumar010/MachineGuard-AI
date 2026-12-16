# MachineGuard AI
Predictive maintenance prototype: estimate remaining useful life (RUL) from turbofan sensor snapshots and detect unusual readings using trained machine learning models.

## Quick start
Python 3.11–3.13:
```bash
pip install -r requirements.txt
python train.py --demo
python -m pytest -q
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```
Open http://127.0.0.1:8000 or /docs. No paid APIs required.

## Real benchmark
Obtain NASA C-MAPSS FD001 from [NASA PCoE](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/). Extract the complete run-to-failure train_FD001.txt into data/ (not the truncated test file).
```bash
python train.py --data data/train_FD001.txt
python -m pytest -q
```
The label is final cycle minus current cycle. Engine IDs and labels are excluded from input. Whole engines are split 60/20/20; validation MAE selects ridge or histogram gradient boosting. Test MAE/RMSE and median baseline are reported. Isolation forest is fitted to early-life training readings. Baseline replacement sensitivities are not causal explanations or SHAP.

## Demo results observed locally
12,753 synthetic readings; 48/16/16 train/validation/test engines; gradient boosting selected; MAE 10.58 cycles, RMSE 16.22, median baseline MAE 46.07. Four API/fixture tests passed locally on the original package. These are synthetic results, not NASA benchmark accuracy. Do not use this prototype for operational maintenance decisions.

## API
GET /api/info gives model metrics and example; POST /api/predict accepts readings keyed by all feature names. GET /docs provides OpenAPI documentation.

## Limitations
Snapshot-only predictions; no calibrated uncertainty, official external test evaluation, validated failure thresholds, maintenance scheduling, or live deployment. Early-life anomalies may represent normal wear. Train on real data and review limitations before presenting the project. Only load trusted locally trained joblib artifacts.

## Interview topics
Group-based splitting, leakage, MAE versus RMSE, ridge versus gradient boosting, isolation forest, baseline sensitivity versus causation.
