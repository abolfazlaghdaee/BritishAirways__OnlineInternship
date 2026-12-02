import unittest

from fastapi.testclient import TestClient

from app.main import app


class DashboardApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_overview_uses_project_datasets(self):
        response = self.client.get("/api/overview")

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["reviews"]["total"], 900)
        self.assertEqual(data["bookings"]["total"], 50000)
        self.assertEqual(data["bookings"]["completed"], 7478)
        self.assertAlmostEqual(data["bookings"]["conversion_rate"], 15.0, places=1)
        self.assertGreater(len(data["options"]["routes"]), 0)

    def test_reviews_can_be_searched_and_filtered(self):
        response = self.client.get("/api/reviews", params={"search": "family", "sentiment": "Positive"})

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertGreater(data["total"], 0)
        self.assertTrue(all(item["sentiment"] == "Positive" for item in data["items"]))
        self.assertTrue(all("family" in item["text"].lower() for item in data["items"]))

    def test_prediction_validates_form_input(self):
        response = self.client.post("/api/predict", json={"num_passengers": 0})

        self.assertEqual(response.status_code, 422)

    def test_prediction_returns_project_model_estimate(self):
        response = self.client.post(
            "/api/predict",
            json={
                "num_passengers": 1,
                "sales_channel": "Internet",
                "trip_type": "RoundTrip",
                "purchase_lead": 30,
                "length_of_stay": 7,
                "flight_hour": 9,
                "flight_day": "Mon",
                "route": "AKLKUL",
                "booking_origin": "Australia",
                "wants_extra_baggage": 1,
                "wants_preferred_seat": 0,
                "wants_in_flight_meals": 0,
                "flight_duration": 7.6,
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["model"], "Random Forest")
        self.assertEqual(response.json()["training_rows"], 50000)
        self.assertGreaterEqual(response.json()["probability"], 0)
        self.assertLessEqual(response.json()["probability"], 100)


if __name__ == "__main__":
    unittest.main()
