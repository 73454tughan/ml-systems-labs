"""Locust user for POST /predict latency under concurrency."""

from locust import HttpUser, between, task

IMAGE = [[0.25 if (row + col) % 3 else 0.75 for col in range(28)] for row in range(28)]


class PredictionUser(HttpUser):
    wait_time = between(0.01, 0.05)

    @task
    def predict(self):
        self.client.post("/predict", json={"pixels": IMAGE}, name="POST /predict")
