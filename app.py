# ==========================================
# app.py
# Flask API for Titanic CSV Prediction
# ==========================================


app = Flask(__name__)

@app.route("/")
def home():
    return "ML API Running"

import pandas as pd
import joblib
import os
from flask import Flask, request, jsonify, send_file

app = Flask(__name__)

# Load trained pipeline
model = joblib.load("titanic_pipeline.pkl")


@app.route("/")
def home():
    return "Titanic Prediction API Running"

@app.route("/predict_csv", methods=["GET", "POST"])
def predict_csv():

    if request.method == "GET":
        return """
        <html>
        <body>

            <h2>Upload Titanic CSV File</h2>

            <form method="POST" enctype="multipart/form-data">

                <input type="file"
                       name="file"
                       accept=".csv"
                       required>

                <br><br>

                <button type="submit">
                    Predict
                </button>

            </form>

        </body>
        </html>
        """

    if "file" not in request.files:
        return {"error": "No file uploaded"}, 400

    file = request.files["file"]

    df = pd.read_csv(file)

    predictions = model.predict(df)
    probabilities = model.predict_proba(df)[:, 1]

    df["Predicted_Survived"] = predictions
    df["Survival_Probability"] = probabilities

    output_file = "predictions.csv"

    df.to_csv(output_file, index=False)

    return send_file(
        output_file,
        as_attachment=True,
        download_name="predictions.csv",
        mimetype="text/csv"
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", port=port)