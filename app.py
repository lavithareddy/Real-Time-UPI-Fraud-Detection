from flask import Flask, render_template, request
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load trained model and scaler
model = joblib.load("upi_fraud_model.pkl")
scaler = joblib.load("scaler.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    # Get inputs from UI
    amount = float(request.form["amount"])
    hour = int(request.form["hour"])
    frequency = int(request.form["frequency"])
    location_change = int(request.form["location_change"])
    failed_attempts = int(request.form["failed_attempts"])

    # -------------------------------
    # FEATURE MAPPING (ACADEMIC LOGIC)
    # -------------------------------
    # Dataset has: Time, V1–V28, Amount
    # We simulate V-features using behavioral inputs

    Time = hour * 3600  # convert hour to seconds

    # Create synthetic V-features (behavioral mapping)
    V_features = np.zeros(28)

    V_features[0] = frequency
    V_features[1] = location_change * 2
    V_features[2] = failed_attempts * 1.5
    V_features[3] = amount / 1000

    # Combine all features
    features = np.concatenate(([Time], V_features, [amount]))
    features = features.reshape(1, -1)

    # Convert to DataFrame (important for sklearn)
    columns = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
    df = pd.DataFrame(features, columns=columns)

    # Scale Time & Amount
    df[["Amount", "Time"]] = scaler.transform(df[["Amount", "Time"]])

    # Predict
    prediction = model.predict(df)[0]
    probability = model.predict_proba(df)[0][1]

    if prediction == 1:
        result = f"❌ FRAUDULENT TRANSACTION (Confidence: {probability*100:.2f}%)"
    else:
        result = f"✅ LEGITIMATE TRANSACTION (Confidence: {(1-probability)*100:.2f}%)"

    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)
