# Prediction service

Serves trained models to ProvideQ: given an instance and candidate solvers, it returns each
solver's predicted anytime curve. Its client is toolbox-server's `HttpPerformancePredictor`.

## Model lifecycle

```
experiments/provideq-qrisp-curve.toml   [provideq.<solver>] binds the solver to a ProvideQ solver id
   make all EXPERIMENT=...              train as usual
   bench export-bundle --model results/<RUN>/models/anytime_curve/<solver> \
                       --bundle-id qrisp-qubo-curve --version 1.0.0
   → bundles/qrisp-qubo-curve-1.0.0.tar.gz   publish as a GitHub Release asset,
     bundles/qrisp-qubo-curve-1.0.0-training.tar.gz (+ .sha256)   with the run it came from
   serving/models.lock                  pin id, version, url, sha256
   docker build -f Dockerfile.predictor  fetches, verifies, serves
```

The training archive is not served. Its top directory is the run id: unpacked into
`results/`, it is a run again (`bench use-current <RUN_ID>`, `bench evaluate`), so a
published model can be inspected and retrained. `model.json` records its name and hash under
`bundle.training_archive`.

A bundle is refused at load in any of these cases:
- its checksums fail;
- its extractor's weights differ from the ones used in training;
- its task is not one the service can serve;
- another bundle already serves the same ProvideQ solver.

`GET /v1/ready` lists the refused bundles and the reason for each.

## Releasing a bundle

1. Export it (above). A published version is immutable: the export refuses to overwrite one.
2. Create a GitHub release named `<id>-<version>` with the bundle, the training archive and
   its `.sha256` attached. The `verify-bundle` workflow then loads the bundle exactly as the
   service would, checks the training archive's hash, and prints the bundle's sha256.
3. Pin it in `serving/models.lock` (id, version, url, sha256) and rebuild the image:
   `docker build -f Dockerfile.predictor .` fetches every pinned bundle and checks its hash.
   CI's `image` job does the same on every push and probes `/v1/health`, so a pin that does
   not download or does not match fails there.

Rolling back means reverting `models.lock` and rebuilding.

## Running locally

```bash
uv sync --extra serving     # or --all-extras for the tests
PREDICTOR_MODEL_DIR=bundles uvicorn bench.serving.app:app --port 8090
curl localhost:8090/v1/models
```

| Variable | Default | |
|---|---|---|
| `PREDICTOR_MODEL_DIR` | `serving/models` | one directory per bundle |
| `PREDICTOR_FEEDBACK_DB` | `feedback/feedback.db` | SQLite; mount a volume |
| `PREDICTOR_MAX_EXTRACTIONS` | `1` | concurrent feature extractions |
| `PREDICTOR_EXTRACTION_TIMEOUT` | `60` | seconds a request may spend on features, then `FAILED`; below toolbox-server's 90 s |
| `PREDICTOR_MAX_INSTANCE_BYTES` | `20000000` | larger requests get `413` |

## Endpoints (`/v1`)

| | |
|---|---|
| `GET /health` | liveness |
| `GET /ready` | `503` until at least one bundle is loaded |
| `GET /models[?problemType=]` | what is served, with x-axis unit, quality meaning, solver code |
| `POST /predictions` | `{problemType, inputFormat, instance, solverIds?}` returns a per-solver status, curve, samples and applicability |
| `POST /feedback` | the actual trace of a solve, kept for monitoring and retraining |

Statuses:

| Status | Meaning |
|---|---|
| `AVAILABLE` | a prediction was made |
| `OUT_OF_DOMAIN` | the curve is returned, but the instance lies outside the training range; see the warnings |
| `UNSUPPORTED` | no model for this solver or input format, or the solver cannot run the instance (the message says why) |
| `FAILED` | feature extraction or prediction failed, or the prediction was not finite |

The service is internal. Expose it only on the network shared with toolbox-server, never
publicly.
