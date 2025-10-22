
import argparse, json
import pandas as pd
from sklearn.metrics import roc_auc_score

def disparate_impact(y_true, y_pred, sensitive):
    # Binary sensitive group example: privileged=1, unprivileged=0
    thr = 0.5
    p1 = (y_pred[sensitive==1] >= thr).mean()
    p0 = (y_pred[sensitive==0] >= thr).mean()
    return (p0 + 1e-6) / (p1 + 1e-6)

def main(args):
    preds = pd.read_parquet(args.predictions)
    labels = pd.read_parquet(args.labels)
    sens = pd.read_parquet(args.sensitive)

    y_true = labels["label"].values
    y_pred = preds["proba"].values
    s = sens["gender_binary"].values

    auc = roc_auc_score(y_true, y_pred)
    di = disparate_impact(y_true, y_pred, s)

    report = {"roc_auc": float(auc), "disparate_impact": float(di)}
    with open(args.report, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", default="artifacts/preds.parquet")
    ap.add_argument("--labels", default="artifacts/labels.parquet")
    ap.add_argument("--sensitive", default="data/processed/sensitive.parquet")
    ap.add_argument("--report", default="artifacts/fairness_report.json")
    main(ap.parse_args())
