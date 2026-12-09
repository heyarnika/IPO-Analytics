"""Standalone Flask API for the IPO Analytics capstone."""
from flask import Flask, jsonify, request
from flask_cors import CORS

from analysis import overview, dataset_view, models_view, predict

app = Flask(__name__)
CORS(app)


@app.get("/api/health")
def health():
    return jsonify({"status": "ok", "service": "IPO Analytics"})


@app.get("/api/overview")
def overview_route():
    return jsonify(overview())


@app.get("/api/dataset")
def dataset_route():
    return jsonify(dataset_view())


@app.get("/api/models")
def models_route():
    return jsonify(models_view())


@app.post("/api/predict")
def predict_route():
    try:
        return jsonify(predict(request.get_json(silent=True)))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


if __name__ == "__main__":
    app.run(port=5000, debug=True)
