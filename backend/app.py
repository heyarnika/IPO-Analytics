"""Standalone Flask API for the IPO Analytics capstone."""
from flask import Flask, jsonify, request
from flask_cors import CORS
from live_feed import live_feed

from analysis import overview, dataset_view, models_view, predict, catalog, backtest, simulate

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


@app.get("/api/ipos")
def ipos_route():
    return jsonify(catalog())


@app.get("/api/backtest/<int:ipo_id>")
def backtest_route(ipo_id):
    try:
        return jsonify(backtest(ipo_id))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@app.post("/api/simulate")
def simulate_route():
    try:
        return jsonify(simulate(request.get_json(silent=True)))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@app.get("/api/live")
def live_route():
    return jsonify(live_feed())


if __name__ == "__main__":
    app.run(port=5000, debug=True)
