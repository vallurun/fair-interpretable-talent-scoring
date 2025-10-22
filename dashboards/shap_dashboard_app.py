
import pandas as pd
from flask import Flask, render_template_string

app = Flask(__name__)

TEMPLATE = """
<!doctype html>
<title>SHAP Dashboard (Demo)</title>
<h1>Model Feature Importance (Demo)</h1>
<p>This is a placeholder lightweight dashboard. For full interactivity, run SHAP plots in notebooks.</p>
"""

@app.route("/")
def index():
    return render_template_string(TEMPLATE)

if __name__ == "__main__":
    app.run(debug=True)
