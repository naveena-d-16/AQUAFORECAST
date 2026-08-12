# ============================================
# AquaForecast - Flask Web Dashboard (pH + Turbidity only)
# ============================================

from flask import Flask, render_template, request, jsonify
import joblib

app = Flask(__name__)
model = joblib.load("water_quality_model_2feat.pkl")

latest_data = {
    "ph": "--", "turbidity": "--",
    "prediction": "--", "status": "waiting"
}

@app.route("/")
def home():
    return render_template("index.html", prediction=None, latest=latest_data)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        ph        = float(request.form["ph"])
        turbidity = float(request.form["turbidity"])

        features = [[ph, turbidity]]
        result = model.predict(features)[0]
        prediction = "SAFE" if result == 1 else "UNSAFE"
    except:
        prediction = "ERROR"

    return render_template("index.html", prediction=prediction, latest=latest_data)

@app.route("/sensor", methods=["POST"])
def sensor():
    global latest_data
    try:
        data      = request.get_json()
        ph        = float(data["ph"])
        turbidity = float(data["turbidity"])

        features = [[ph, turbidity]]
        result = model.predict(features)[0]

        latest_data = {
            "ph": round(ph, 2),
            "turbidity": round(turbidity, 2),
            "prediction": "SAFE" if result == 1 else "UNSAFE",
            "status": "live"
        }
        return jsonify({"status": "success", "prediction": latest_data["prediction"]})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})

@app.route("/live")
def live():
    return jsonify(latest_data)

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)