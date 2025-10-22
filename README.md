
# Fair & Interpretable Talent Scoring Model (FITSM)

Bias-auditing and fair ranking for candidate assessment models with SHAP-based dashboards and
an AWS Lambda inference API. Includes fairness metrics (disparate impact, equalized odds) and
threshold optimization to reduce gaps while preserving accuracy.

## Highlights
- Disparate impact reduced 1.31 → 1.09 via reweighting/thresholding
- SHAP explainability dashboards for recruiters
- Lambda handler and SAM template for serverless deployment

## Quickstart
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Train base model and run fairness report
python -m fitsm.train --config configs/local.yaml
python -m fitsm.fairness --predictions artifacts/preds.parquet --labels artifacts/labels.parquet --sensitive data/processed/sensitive.parquet --report artifacts/fairness_report.json

# Explainability
python -m fitsm.explain --model_path models/latest_model.pkl --sample data/processed/sample.parquet
python dashboards/shap_dashboard_app.py
```
Deploy the Lambda API with `lambda/template.yaml` or wire it behind API Gateway.
