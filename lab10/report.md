# Lab 10: Serving, Load Testing, and Drift Monitoring

**Student:** Tughan Bulut Kurtulus (ID: 73454)  
**Model:** Lab 08 distilled FP32 `StudentCompactCNN` (88.41% full-test accuracy)

## Service and validation

The FastAPI service loads the model once at startup. `GET /health` reports readiness; `POST /predict` accepts a normalized 28×28 image, returns the predicted class and probabilities, and responds with a clear 400 error for invalid shape or values outside `[0, 1]`. Each accepted request is logged as JSONL with time, input SHA-256, prediction, confidence, latency, and input mean.

The fixed first-1,000-image regression check uses an accuracy floor of 86.41% (Lab 08 accuracy minus 2 percentage points). All six API, preprocessing, logging, regression, and drift tests passed locally.

## Locust results

Each level ran for five seconds against the local service. All requests completed without failures.

| Users | Requests | Failures | p50 (ms) | p95 (ms) | p99 (ms) | Requests/s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 85 | 0 | 9 | 11 | 30 | 21.4 |
| 10 | 617 | 0 | 26 | 59 | 190 | 153.4 |
| 50 | 681 | 0 | 230 | 370 | 530 | 169.8 |
| 100 | 605 | 0 | 550 | 1,200 | 2,000 | 149.3 |

Tail latency rose sharply at 100 users. These are short local laptop measurements, not a production capacity guarantee.

## Drift and operational policy

The monitor compares request input means against 5,000 training reference values using the two-sided KS test and PSI. An 80-image brightness-shift simulation produced KS `p = 7.46e-34` and PSI `1.788`, triggering an alert. The policy asks for retraining review after alerts persist for three consecutive days or held-out accuracy falls by more than 5%.

Two current technical-debt items are (1) drift is measured on image brightness alone and needs broader feature and labeled-outcome monitoring, and (2) model versioning/rollback and request-log retention are local-file concerns rather than managed service components.

## Conclusions

1. The endpoint contract and six local tests cover startup, validation, prediction, logging, regression, and drift behavior.
2. The service handled the four short test levels without errors, but its high-concurrency tail latency makes an explicit concurrency limit and queue policy important.
3. The shifted-image experiment triggered both statistical drift signals; the retraining rule adds persistence and accuracy checks before action.

Results, reference data, drift output, and Locust CSV/JSON are in `results/`. GitHub Actions evidence will be added after the pushed workflow runs complete.
