from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import joblib

# Create Flask app
app = Flask(__name__)
CORS(app)   # Allow frontend (Android/Web)

# Load trained ML model
model = joblib.load("model.pkl")


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "status": "Server running",
        "message": "Heart Disease Prediction API"
    })

@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        # Required input fields (NUMERIC)
        features = np.array([[
            float(data["Age"]),
            float(data["Sex"]),
            float(data["ChestPainType"]),
            float(data["RestingBP"]),
            float(data["Cholesterol"]),
            float(data["FastingBS"]),
            float(data["RestingECG"]),
            float(data["MaxHR"]),
            float(data["ExerciseAngina"]),
            float(data["Oldpeak"]),
            float(data["ST_Slope"])
        ]])

        # Prediction
        prediction = model.predict(features)[0]
        probability = model.predict_proba(features)[0][1] * 100

        return jsonify({
            "prediction": int(prediction),
            "probability": round(probability, 2),
            "result": "High Risk of Heart Disease" if prediction == 1 else "Low Risk of Heart Disease"
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)