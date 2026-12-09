"""Quick smoke tests for the real dataset and all-model inference."""
import unittest
from app import app
from analysis import load_dataset, overview


class CapstoneTests(unittest.TestCase):
    def test_clean_data(self):
        df = load_dataset()
        self.assertGreater(len(df), 500)
        self.assertTrue(df.date.is_monotonic_increasing)
        self.assertFalse(df.gain.isna().any())

    def test_models_and_holdout(self):
        data = overview()
        self.assertEqual(data["model_count"], 10)
        self.assertGreater(data["test_count"], 100)
        self.assertLess(data["best_mae"], data["baseline_mae"])

    def test_endpoints(self):
        client = app.test_client()
        self.assertEqual(client.get("/api/health").status_code, 200)
        response = client.post("/api/predict", json={
            "issue_size": 500, "offer_price": 100, "qib": 20,
            "hni": 12, "rii": 5, "total": 12,
        })
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.get_json()["predictions"]), 10)
        self.assertEqual(client.post("/api/predict", json={"offer_price": -1}).status_code, 400)


class InteractiveTests(unittest.TestCase):
    def test_replay_and_simulator(self):
        client = app.test_client()
        records = client.get("/api/ipos").get_json()
        self.assertGreater(len(records), 500)
        latest = records[0]
        replay = client.get("/api/backtest/" + str(latest["id"]))
        self.assertEqual(replay.status_code, 200)
        data = replay.get_json()
        self.assertEqual(len(data["predictions"]), 10)
        self.assertEqual(data["training_count"], sum(r["date"] < latest["date"] for r in records))
        scenario = client.post("/api/simulate", json={"inputs": latest, "field": "total", "maximum": 100})
        self.assertEqual(scenario.status_code, 200)
        self.assertEqual(len(scenario.get_json()), 61)
        self.assertEqual(len(scenario.get_json()[0]), 11)


if __name__ == "__main__":
    unittest.main()
