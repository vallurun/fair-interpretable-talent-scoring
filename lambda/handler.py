
import json, joblib, os
import numpy as np

MODEL = None

def load_model():
    global MODEL
    if MODEL is None:
        MODEL = joblib.load(os.path.join(os.path.dirname(__file__), "model.pkl"))
    return MODEL

def handler(event, context):
    model = load_model()
    body = json.loads(event.get("body","{}"))
    X = np.array(body.get("instances", []))
    proba = model.predict_proba(X)[:,1].tolist()
    return {"statusCode": 200, "headers": {"Content-Type":"application/json"}, "body": json.dumps({"predictions": proba})}
