# Prediction service

`models.lock` pins the model bundles that the prediction service image
(`Dockerfile.predictor`) fetches and serves. The service's code is `src/bench/serving/`.

How bundles are exported, released and pinned, how to run the service, and its HTTP API are
documented in [`docs/serving.md`](../docs/serving.md).
