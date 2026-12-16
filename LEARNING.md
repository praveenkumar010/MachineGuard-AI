# Learn MachineGuard AI
## Architecture
NASA FD001 text -> pandas -> remaining life labels -> engine-level train/validation/test split -> ridge and histogram gradient boosting comparison -> selected regression + isolation forest -> joblib -> JSON export -> browser inference. The separate FastAPI backend uses the same trained model.
## Interview guide
1. Why split by engine? Adjacent snapshots are correlated; row-random splitting leaks engine identity across sets.
2. What is the target? Last recorded cycle minus current cycle. Only complete run-to-failure sequences define it.
3. Why gradient boosting? Sequential trees model nonlinear sensor interactions; ridge is a regularized linear baseline.
4. MAE vs RMSE? MAE averages absolute cycle errors; RMSE emphasizes larger errors.
5. Isolation Forest? Random partitions isolate unusual samples in fewer splits. Early-life reference is not a validated failure classifier.
6. Explainability? Replace a sensor with early-life median and compare predicted RUL. This measures model sensitivity, not causal effects.
7. Deployment? GitHub Actions trains, serializes tree parameters, tests JavaScript parity and runs Chromium smoke tests before uploading a static Pages artifact. No Python server on Pages.
8. Improvements? Rolling window features, official FD001 truncated test evaluation, confidence intervals, out-of-distribution checks, maintenance decision validation.
## Study order
Read train.py, then app.py, export_model.py, site/inference.mjs, tests/test_app.py and .github/workflows/pages.yml. Reproduce training locally when possible. Be transparent about AI-assisted development and explain each decision in your own words.
