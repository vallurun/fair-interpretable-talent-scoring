
import argparse, joblib, shap, pandas as pd

def main(args):
    model = joblib.load(args.model_path)
    df = pd.read_parquet(args.sample)
    X = df.drop(columns=[c for c in df.columns if c in ("hired","candidate_id")], errors="ignore")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X.sample(200))
    shap.summary_plot(shap_values, X.sample(200), show=False)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", default="models/latest_model.pkl")
    ap.add_argument("--sample", default="data/processed/train.parquet")
    main(ap.parse_args())
