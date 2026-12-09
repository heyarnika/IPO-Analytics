"""Train ten regression models and expose reproducible holdout comparisons.

The first request trains cached models in memory using the bundled historical
dataset. Only features available before IPO listing are used for prediction.
"""
from functools import lru_cache
from threading import Lock
from live_feed import live_feed
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge, Lasso, HuberRegressor, QuantileRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

CSV_PATH = Path(__file__).resolve().parent / "data" / "ipo_history.csv"
_TRAIN_LOCK = Lock()
INPUTS = ("issue_size", "offer_price", "qib", "hni", "rii", "total")
FEATURES = ("log_issue", "offer_price", "log_total")
LABELS = ("Issue size", "Offer price", "QIB", "HNI", "Retail", "Total subscription")
MODEL_LABELS = ("Issue size", "Offer price", "Total subscription")
SOURCE_URL = "https://github.com/nathriddhima/Indian-IPO-EDA/blob/main/Initial%20Public%20Offering%2000.csv"
RAW_DATA_URL = "https://raw.githubusercontent.com/nathriddhima/Indian-IPO-EDA/main/Initial%20Public%20Offering%2000.csv"


def _numeric(series):
    return pd.to_numeric(series.astype(str).str.replace(",", "", regex=False), errors="coerce")


def ensure_dataset():
    """Fetch the source dataset into a local cache (do not republish the CSV)."""
    if CSV_PATH.is_file():
        return
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        urlretrieve(RAW_DATA_URL, CSV_PATH)
    except Exception as exc:
        raise RuntimeError("Could not download the historical dataset. Download it manually from "
                           + SOURCE_URL + " and save it as backend/data/ipo_history.csv.") from exc


def load_dataset(feed_records=()):
    ensure_dataset()
    frame = pd.read_csv(CSV_PATH, encoding="cp1252").iloc[:, :13].copy()
    frame.columns = ["date", "name", "issue_size", "qib", "hni", "rii", "total",
                     "offer_price", "list_price", "gain", "cmp_bse", "cmp_nse", "cur_gain"]

    def normalize_date(value):
        parts = str(value).strip().split("-")
        if len(parts) == 3 and len(parts[2]) == 4:
            parts[2] = parts[2][-2:]
        return "-".join(parts)

    frame["date"] = pd.to_datetime(frame["date"].map(normalize_date), format="%m-%d-%y", errors="coerce")
    for col in (*INPUTS, "gain"):
        frame[col] = _numeric(frame[col])

    # Never include list_price, cmp_bse, cmp_nse, or cur_gain as predictors:
    # those are known only after the IPO lists and would leak the target.
    frame = frame[["date", "name", *INPUTS, "gain"]].dropna().copy()
    frame = frame[(frame["issue_size"] >= 0) & (frame["offer_price"] > 0)]
    for col in ("qib", "hni", "rii", "total"):
        frame = frame[frame[col] >= 0]
    cutoff = frame.date.max()
    extra = pd.DataFrame([{"date": r["date"], "name": r["name"], "issue_size": r["issue_size"], "offer_price": r["offer_price"], "total": r["total"], "gain": r["gain"]} for r in feed_records if r.get("board") == "mainboard" and r.get("stage") in ("listed", "post_listing") and r.get("date") and all(r.get(k) is not None for k in ("issue_size","offer_price","total","gain"))])
    if not extra.empty:
        extra["date"] = pd.to_datetime(extra.date, errors="coerce")
        extra = extra[(extra.date > cutoff) & (extra.date <= pd.Timestamp.now().normalize()) & (extra.issue_size > 0) & (extra.offer_price > 0) & (extra.total >= 0) & (extra.gain >= -100)].drop_duplicates(["name","date"])
        frame = pd.concat([frame, extra], ignore_index=True)
    frame.sort_values("date", inplace=True)
    frame.reset_index(drop=True, inplace=True)
    frame["log_issue"] = np.log1p(frame["issue_size"])
    for field in ("qib", "hni", "rii", "total"):
        frame["log_" + field] = np.log1p(frame[field])
    return frame


def _model_specs():
    return {
        "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Ridge Regression": make_pipeline(StandardScaler(), Ridge(alpha=10)),
        "Lasso Regression": make_pipeline(StandardScaler(), Lasso(alpha=0.5)),
        "Polynomial Regression": make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False),
                                               StandardScaler(), Ridge(alpha=50)),
        "Decision Tree Regression": DecisionTreeRegressor(max_depth=4, min_samples_leaf=10, random_state=42),
        "Random Forest Regression": RandomForestRegressor(n_estimators=200, max_depth=6,
                                                          min_samples_leaf=5, random_state=42, n_jobs=-1),
        "Gradient Boosting Regression": GradientBoostingRegressor(n_estimators=200, learning_rate=0.05,
                                                                  max_depth=2, subsample=0.8, random_state=42),
        "Support Vector Regression": make_pipeline(StandardScaler(), SVR(kernel="rbf", C=50, epsilon=5)),
        "Huber Regression": make_pipeline(StandardScaler(), HuberRegressor(epsilon=1.35, alpha=1, max_iter=1000)),
        "Quantile Regression": make_pipeline(StandardScaler(), QuantileRegressor(quantile=0.5, alpha=0.01, solver="highs")),
    }


def _metric(actual, predicted):
    return {
        "r2": round(float(r2_score(actual, predicted)), 4),
        "mae": round(float(mean_absolute_error(actual, predicted)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(actual, predicted))), 4),
    }


def _rounded(value):
    return round(float(value), 3)


@lru_cache(maxsize=1)
def _train_bundle(version=None):
    df = load_dataset(_feed_records)
    training = df[df.date < pd.Timestamp("2023-01-01")]
    testing = df[df.date >= pd.Timestamp("2023-01-01")]
    if len(training) < 50 or len(testing) < 20:
        raise RuntimeError("Dataset has insufficient IPOs for the chronological evaluation.")
    x_train, y_train = training[list(FEATURES)], training.gain
    x_test, y_test = testing[list(FEATURES)], testing.gain

    metrics, diagnostics, final_models = [], {}, {}
    baseline_train_mean = float(y_train.mean())
    baseline_predictions = np.full(len(y_test), baseline_train_mean)
    metrics.append({
        "name": "Baseline (training mean)", "family": "Baseline",
        "train": {"r2": 0.0, "mae": round(float(mean_absolute_error(y_train, np.full(len(y_train), baseline_train_mean))), 4),
                  "rmse": round(float(np.sqrt(mean_squared_error(y_train, np.full(len(y_train), baseline_train_mean)))), 4)},
        "test": _metric(y_test, baseline_predictions),
    })
    diagnostics["Baseline (training mean)"] = _points(y_test, baseline_predictions, testing)

    for name, model in _model_specs().items():
        model.fit(x_train, y_train)
        train_pred, test_pred = model.predict(x_train), model.predict(x_test)
        metrics.append({
            "name": name, "family": "Regression",
            "train": _metric(y_train, train_pred), "test": _metric(y_test, test_pred)
        })
        diagnostics[name] = _points(y_test, test_pred, testing)
        # Deployment models are refitted on ALL history only after holdout metrics.
        final_models[name] = _model_specs()[name].fit(df[list(FEATURES)], df.gain)

    metrics.sort(key=lambda item: item["test"]["mae"])
    best_name = next(m["name"] for m in metrics if m["family"] == "Regression")
    lower_model = make_pipeline(StandardScaler(), QuantileRegressor(quantile=0.1, alpha=0.01, solver="highs"))
    upper_model = make_pipeline(StandardScaler(), QuantileRegressor(quantile=0.9, alpha=0.01, solver="highs"))
    lower_model.fit(x_train, y_train)
    upper_model.fit(x_train, y_train)
    lo = lower_model.predict(x_test)
    hi = upper_model.predict(x_test)
    lower_bound, upper_bound = np.minimum(lo, hi), np.maximum(lo, hi)
    interval_coverage = float(np.mean((y_test.to_numpy() >= lower_bound) & (y_test.to_numpy() <= upper_bound)))
    lower_model.fit(df[list(FEATURES)], df.gain)
    upper_model.fit(df[list(FEATURES)], df.gain)

    # Permutation importance of the evaluation best model, measured on held-out IPOs.
    reference_model = _model_specs()[best_name].fit(x_train, y_train)
    pi = permutation_importance(reference_model, x_test, y_test, scoring="neg_mean_absolute_error",
                                n_repeats=6, random_state=42)
    importance = [{"name": name, "importance": _rounded(value)}
                  for name, value in zip(MODEL_LABELS, pi.importances_mean)]
    importance.sort(key=lambda d: d["importance"], reverse=True)

    return {
        "data": df, "metrics": metrics, "diagnostics": diagnostics,
        "models": final_models, "q10": lower_model, "q90": upper_model,
        "best": best_name, "importance": importance,
        "coverage": round(interval_coverage, 4),
        "train_count": len(training), "test_count": len(testing),
        "baseline_mean_all": float(df.gain.mean()),
    }


_feed_records = []
_feed_version = None

def get_bundle():
    global _feed_records, _feed_version
    with _TRAIN_LOCK:
        feed = live_feed()
        version = feed.get("generated")
        if version != _feed_version:
            _feed_records = feed["records"]
            _feed_version = version
            backtest.cache_clear()
        return _train_bundle(version)


def _points(actual, predicted, testing):
    return [{"actual": _rounded(a), "predicted": _rounded(p), "residual": _rounded(a - p),
             "name": str(company), "date": date.strftime("%Y-%m-%d")}
            for a, p, company, date in zip(actual, predicted, testing.name, testing.date)]


def overview():
    bundle = get_bundle()
    df = bundle["data"]
    best = next(m for m in bundle["metrics"] if m["name"] == bundle["best"])
    baseline = next(m for m in bundle["metrics"] if m["family"] == "Baseline")
    return {
        "count": len(df), "train_count": bundle["train_count"], "test_count": bundle["test_count"],
        "start": df.date.min().date().isoformat(), "end": df.date.max().date().isoformat(),
        "model_count": len(bundle["models"]), "best": bundle["best"],
        "best_mae": best["test"]["mae"], "best_r2": best["test"]["r2"],
        "baseline_mae": baseline["test"]["mae"], "interval_coverage": bundle["coverage"],
        "source": SOURCE_URL,
    }


def _histogram(arr, count=18):
    heights, edges = np.histogram(arr, bins=count)
    return [{"range": f"{edges[i]:.0f} to {edges[i + 1]:.0f}",
             "mid": _rounded((edges[i] + edges[i + 1]) / 2),
             "count": int(value)} for i, value in enumerate(heights)]


def dataset_view():
    df = get_bundle()["data"]
    corr = df[list(INPUTS) + ["gain"]].corr()
    matrix = [{"name": col, "values": [{"name": other, "value": _rounded(corr.loc[col, other])}
                                      for other in corr.columns]} for col in corr.index]
    yearly = df.groupby(df.date.dt.year).agg(avg_gain=("gain", "mean"), count=("gain", "count")).reset_index()
    preview = df.tail(18).iloc[::-1]
    return {
        "count": len(df), "source": SOURCE_URL,
        "gain_histogram": _histogram(df.gain),
        "subscription_histogram": _histogram(df.total, 18),
        "yearly": [{"year": str(int(row.date)), "gain": _rounded(row.avg_gain), "count": int(row.count)}
                   for row in yearly.itertuples(index=False)],
        "correlations": matrix,
        "summary": [{"name": label, "min": _rounded(df[col].min()), "median": _rounded(df[col].median()),
                     "max": _rounded(df[col].max())} for col, label in zip(INPUTS + ("gain",), LABELS + ("Listing gain",))],
        "preview": [{"name": row["name"], "date": row["date"].date().isoformat(),
                     "issue_size": _rounded(row["issue_size"]), "total": _rounded(row["total"]),
                     "gain": _rounded(row["gain"])} for _, row in preview.iterrows()],
    }


def models_view():
    bundle = get_bundle()
    return {
        "metrics": bundle["metrics"], "best": bundle["best"],
        "diagnostics": bundle["diagnostics"], "importance": bundle["importance"],
        "coverage": bundle["coverage"], "split": {"train": bundle["train_count"], "test": bundle["test_count"]},
    }


def predict(inputs):
    if not isinstance(inputs, dict):
        raise ValueError("Provide JSON with three IPO input values.")
    values = {}
    for field in ("issue_size", "offer_price", "total"):
        try:
            number = float(inputs[field])
        except (KeyError, TypeError, ValueError, OverflowError):
            raise ValueError(f"Enter a valid number for {field}.") from None
        if not np.isfinite(number) or number < 0 or number > 1e10 or (field == "offer_price" and number <= 0):
            raise ValueError(f"{field} must be within its allowed nonnegative range; offer price must be positive.")
        values[field] = number

    row = {
        "log_issue": np.log1p(values["issue_size"]), "offer_price": values["offer_price"],
        "log_total": np.log1p(values["total"]),
    }
    x = pd.DataFrame([row], columns=list(FEATURES))
    bundle = get_bundle()
    all_results = []
    for name, model in bundle["models"].items():
        gain = float(model.predict(x)[0])
        all_results.append({"name": name, "gain": round(gain, 2),
                            "listing_price": round(max(0, values["offer_price"] * (1 + gain / 100)), 2),
                            "is_best": name == bundle["best"]})
    all_results.sort(key=lambda item: next(i for i, m in enumerate(bundle["metrics"]) if m["name"] == item["name"]))
    lower = float(bundle["q10"].predict(x)[0])
    upper = float(bundle["q90"].predict(x)[0])
    return {
        "predictions": all_results, "best_model": bundle["best"],
        "best_prediction": next(p for p in all_results if p["is_best"]),
        "interval": [round(min(lower, upper), 2), round(max(lower, upper), 2)],
        "historical_end": bundle["data"].date.max().date().isoformat(),
        "disclaimer": "Educational statistical estimates, not investment advice. Historical accuracy does not guarantee future results.",
    }


def catalog():
    df = get_bundle()["data"]
    return [{"id": int(i), "name": str(r["name"]), "date": r.date.date().isoformat(),
             **{k: (float(r[k]) if pd.notna(r[k]) else None) for k in INPUTS}, "gain": float(r.gain)}
            for i, r in df.iloc[::-1].iterrows()]


@lru_cache(maxsize=64)
def backtest(ipo_id):
    df = get_bundle()["data"]
    if ipo_id not in df.index:
        raise ValueError("IPO not found.")
    row = df.loc[ipo_id]
    train = df[df.date < row.date]
    if len(train) < 50:
        raise ValueError("At least 50 earlier IPOs are needed for this replay.")
    x = row[list(FEATURES)].to_frame().T.astype(float)
    actual = float(row.gain)
    results = []
    for name, model in _model_specs().items():
        model.fit(train[list(FEATURES)], train.gain)
        gain = float(model.predict(x)[0])
        results.append({"name": name, "gain": round(gain, 2),
                        "error": round(abs(gain-actual), 2)})
    results.sort(key=lambda r: r["error"])
    return {"name": str(row["name"]), "date": row.date.date().isoformat(),
            "actual": actual, "training_count": len(train), "predictions": results}


def simulate(payload):
    if not isinstance(payload, dict):
        raise ValueError("Invalid scenario.")
    values = payload.get("inputs")
    predict(values)  # validate inputs
    field = payload.get("field", "total")
    if field != "total":
        raise ValueError("Choose a subscription variable.")
    try:
        maximum = float(payload.get("maximum", 100))
    except (TypeError, ValueError):
        raise ValueError("Invalid maximum.")
    if not np.isfinite(maximum) or not 1 <= maximum <= 1000:
        raise ValueError("Maximum must be between 1 and 1000.")
    bundle = get_bundle()
    levels = np.linspace(0, maximum, 61)
    rows = []
    for level in levels:
        v = {k: float(values[k]) for k in ("issue_size","offer_price","total")}
        v[field] = level
        rows.append({"log_issue": np.log1p(v["issue_size"]), "offer_price": v["offer_price"],
                     "log_total": np.log1p(v["total"])})
    x = pd.DataFrame(rows, columns=list(FEATURES))
    curves = {name: model.predict(x) for name, model in bundle["models"].items()}
    return [{"subscription": round(float(level), 3),
             **{name: round(float(y[i]), 3) for name, y in curves.items()}}
            for i, level in enumerate(levels)]
