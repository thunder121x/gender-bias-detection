import unittest

from app import create_app


class PredictionApiTest(unittest.TestCase):
    def setUp(self):
        self.client = create_app(
            predictor=lambda text: {"predicted_label": "neutral", "input_text": text}
        ).test_client()

    def test_home_and_health(self):
        self.assertIn(b"Thai Bias Lab", self.client.get("/").data)
        self.assertEqual(self.client.get("/api/health").json["status"], "ok")

    def test_predict(self):
        response = self.client.post("/api/predict", json={"text": "  ทุกคนมีสิทธิเท่าเทียมกัน  "})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["input_text"], "ทุกคนมีสิทธิเท่าเทียมกัน")
        self.assertEqual(response.headers["Cache-Control"], "no-store")

    def test_rejects_invalid_inputs(self):
        for data in ({}, {"text": None}, {"text": []}, {"text": " "}, {"text": "x" * 5001}):
            with self.subTest(data_type=type(data.get("text"))):
                self.assertEqual(self.client.post("/api/predict", json=data).status_code, 400)
        self.assertEqual(self.client.post("/api/predict", data="x").status_code, 415)
        self.assertEqual(
            self.client.post("/api/predict", json={"text": "x" * 200_000}).status_code, 413
        )

    def test_runtime_failure_returns_generic_message(self):
        def fail(_text):
            raise RuntimeError("private model details")

        client = create_app(predictor=fail).test_client()
        response = client.post("/api/predict", json={"text": "hello"})
        self.assertEqual(response.status_code, 500)
        self.assertNotIn(b"private model details", response.data)
