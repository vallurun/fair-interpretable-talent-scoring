
import argparse, joblib
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score
from fitsm.utils import write_parquet

def synthesize(n=20000, seed=123):
    rng = np.random.default_rng(seed)
    gender = rng.integers(0,2,size=n)  # 0 unprivileged, 1 privileged
    X = pd.DataFrame({
        "candidate_id": np.arange(n),
        "years_exp": rng.normal(4,2,size=n).clip(0,50),
        "assessment_score": rng.uniform(0,1,size=n),
        "interview_score": rng.uniform(0,1,size=n),
        "gender_binary": gender
    })
    # base logit
    logit = -0.5 + 0.4*X["years_exp"] + 1.2*X["assessment_score"] + 0.8*X["interview_score"] + 0.3*X["gender_binary"]
    p = 1/(1+np.exp(-logit))
    y = (rng.uniform(0,1,size=n) < p).astype(int)
    return X, y

def main(args):
    X, y = synthesize()
    y = pd.Series(y, name="hired")
    write_parquet(pd.concat([X, y], axis=1), "data/processed/train.parquet")

    Xtr, Xte, ytr, yte = train_test_split(X.drop(columns=["candidate_id"]), y, test_size=0.2, random_state=42, stratify=y)
    model = XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=5, subsample=0.9, colsample_bytree=0.9, eval_metric="auc")
    model.fit(Xtr, ytr)
    proba = model.predict_proba(Xte)[:,1]
    auc = roc_auc_score(yte, proba)
    print(f"Validation AUC: {auc:.4f}")

    joblib.dump(model, "models/latest_model.pkl")
    write_parquet(pd.DataFrame({"proba": proba}), "artifacts/preds.parquet")
    write_parquet(pd.DataFrame({"label": yte.reset_index(drop=True)}), "artifacts/labels.parquet")
    write_parquet(pd.DataFrame({"gender_binary": Xte["gender_binary"].reset_index(drop=True)}), "data/processed/sensitive.parquet")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    args = ap.parse_args()
    main(args)
