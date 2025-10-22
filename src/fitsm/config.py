
from dataclasses import dataclass

@dataclass
class FairConfig:
    target: str = "hired"
    id_col: str = "candidate_id"
    sensitive_cols: tuple = ("gender","ethnicity")
    model_path: str = "models/latest_model.pkl"
    report_path: str = "artifacts/fairness_report.json"
