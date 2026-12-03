"""The prediction service, end to end over HTTP, with a bundle the real stages trained.

Skipped where the web stack is not installed (`uv sync --extra serving`).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from bench.serving.app import Settings, create_app  # noqa: E402
from bench.serving.bundles import BundleRegistry  # noqa: E402

TOY_INSTANCE = json.dumps({"name": "toy_x", "size": 84, "hardness": 0.33, "family": 0})


def client_for(model_dir: Path, tmp_path: Path, **settings) -> TestClient:
    application = create_app(Settings(model_dir=model_dir, feedback_db=tmp_path / "feedback.db", **settings))
    return TestClient(application)


@pytest.fixture
def model_dir(toy_curve_bundle: Path, tmp_path: Path) -> Path:
    directory = tmp_path / "models"
    shutil.copytree(toy_curve_bundle, directory / toy_curve_bundle.name)
    return directory


def predict(client: TestClient, instance: str = TOY_INSTANCE, **overrides):
    body = {"problemType": "TOY", "inputFormat": "json", "instance": instance, **overrides}
    response = client.post("/v1/predictions", json=body)
    assert response.status_code == 200, response.text
    return response.json()


def test_models_lists_the_bundle_and_its_binding(model_dir, tmp_path):
    with client_for(model_dir, tmp_path) as client:
        assert client.get("/v1/health").json() == {"status": "ok"}
        assert client.get("/v1/ready").status_code == 200
        (model,) = client.get("/v1/models").json()

    assert model["solverId"] == "ToyAnytimeSolver"
    assert model["problemType"] == "TOY"
    assert model["version"] == "1.0.0"
    assert model["xAxis"]["unit"] == "steps"


def test_a_prediction_carries_the_curve_its_samples_and_its_model(model_dir, tmp_path):
    with client_for(model_dir, tmp_path) as client:
        body = predict(client)

    (result,) = body["results"]
    assert result["status"] in {"AVAILABLE", "OUT_OF_DOMAIN"}
    assert result["model"] == {"id": "toy-curve", "version": "1.0.0"}
    assert set(result["curve"]["params"]) == {"quality_ceiling", "gap_amplitude", "decay_exponent"}
    steps = [step for step, _ in result["samples"]]
    assert steps[0] == 1 and steps == sorted(steps)
    qualities = [quality for _, quality in result["samples"]]
    assert qualities == sorted(qualities), "a power law with positive parameters only rises"
    assert len(body["instanceHash"]) == 64


def test_unknown_solvers_are_unsupported_and_keep_the_requested_order(model_dir, tmp_path):
    with client_for(model_dir, tmp_path) as client:
        body = predict(client, solverIds=["NoSuchSolver", "ToyAnytimeSolver"])

    assert [result["solverId"] for result in body["results"]] == ["NoSuchSolver", "ToyAnytimeSolver"]
    assert body["results"][0]["status"] == "UNSUPPORTED"


def test_an_instance_far_outside_training_is_flagged_not_hidden(model_dir, tmp_path):
    huge = json.dumps({"name": "toy_huge", "size": 10_000_000, "hardness": 0.33, "family": 0})
    with client_for(model_dir, tmp_path) as client:
        (result,) = predict(client, instance=huge)["results"]

    assert result["status"] == "OUT_OF_DOMAIN"
    assert result["applicability"]["inDomain"] is False
    assert any("size" in warning for warning in result["applicability"]["warnings"])
    assert "curve" in result, "the prediction is still returned, labelled"


def test_an_unreadable_instance_fails_that_request_only(model_dir, tmp_path):
    with client_for(model_dir, tmp_path) as client:
        (result,) = predict(client, instance="{not json")["results"]
        assert result["status"] == "FAILED"
        assert "could not describe" in result["message"]
        (again,) = predict(client)["results"]

    assert again["status"] in {"AVAILABLE", "OUT_OF_DOMAIN"}


def test_features_are_extracted_once_per_instance(model_dir, tmp_path, monkeypatch):
    import bench.serving.predictions

    calls = []
    original = bench.serving.predictions.extract_raw_row
    monkeypatch.setattr(
        bench.serving.predictions,
        "extract_raw_row",
        lambda *arguments: calls.append(1) or original(*arguments),
    )
    with client_for(model_dir, tmp_path) as client:
        predict(client)
        predict(client)

    assert calls == [1], "the second request is served from the feature cache"


def test_extraction_past_the_request_deadline_fails_the_request(model_dir, tmp_path, monkeypatch):
    import time

    import bench.serving.predictions

    monkeypatch.setattr(bench.serving.predictions, "extract_raw_row", lambda *arguments: time.sleep(1.0))
    with client_for(model_dir, tmp_path, extraction_timeout_sec=0.1) as client:
        (result,) = predict(client)["results"]

    assert result["status"] == "FAILED"
    assert "exceeded" in result["message"]


def test_a_non_finite_prediction_fails_instead_of_breaking_the_response(model_dir, tmp_path):
    import numpy as np

    from bench.plugins.tasks.anytime_curve import CurvePrediction

    with client_for(model_dir, tmp_path) as client:
        (bundle,) = client.app.state.registry.bundles.values()
        bundle.model.predict = lambda features: CurvePrediction(np.full(3, np.nan))
        (result,) = predict(client)["results"]

    assert result["status"] == "FAILED"
    assert "non-finite" in result["message"]


def test_a_tampered_bundle_is_refused_and_the_service_is_not_ready(model_dir, tmp_path):
    (bundle_dir,) = list(model_dir.iterdir())
    booster = bundle_dir / "booster.json"
    booster.write_text(booster.read_text().replace("1", "2", 1))

    registry = BundleRegistry.load(model_dir, 10.0)
    assert not registry.bundles
    assert "checksum" in registry.rejected[bundle_dir.name]
    with client_for(model_dir, tmp_path) as client:
        assert client.get("/v1/ready").status_code == 503
        (result,) = predict(client, solverIds=["ToyAnytimeSolver"])["results"]
    assert result["status"] == "UNSUPPORTED"


def test_feedback_is_stored(model_dir, tmp_path):
    record = {
        "problemType": "TOY",
        "solverId": "ToyAnytimeSolver",
        "inputFormat": "json",
        "instance": TOY_INSTANCE,
        "trace": [{"step": 1, "elapsed_sec": 0.1, "best_in_batch_energy": -1.0, "expected_energy": -0.5}],
        "solverCode": "abc123",
    }
    with client_for(model_dir, tmp_path) as client:
        assert client.post("/v1/feedback", json=record).status_code == 202
        assert client.post("/v1/feedback", json={**record, "trace": []}).status_code == 422
        assert client.app.state.feedback.count() == 1


def test_oversized_instances_are_refused(model_dir, tmp_path):
    with client_for(model_dir, tmp_path, max_instance_bytes=10) as client:
        response = client.post(
            "/v1/predictions",
            json={"problemType": "TOY", "inputFormat": "json", "instance": TOY_INSTANCE},
        )
    assert response.status_code == 413


def test_bodies_over_the_limit_are_refused_before_they_are_parsed(model_dir, tmp_path):
    oversized = b'{"instance": "' + b"x" * 1_000_200 + b'"}'

    def chunks():
        for start in range(0, len(oversized), 65_536):
            yield oversized[start : start + 65_536]

    with client_for(model_dir, tmp_path, max_instance_bytes=10) as client:
        declared = client.post("/v1/predictions", content=oversized, headers={"content-type": "application/json"})
        chunked = client.post("/v1/predictions", content=chunks(), headers={"content-type": "application/json"})
        assert client.get("/v1/health").status_code == 200
    assert declared.status_code == 413
    assert chunked.status_code == 413


PROVIDEQ_EXAMPLE = Path(__file__).parent / "data" / "provideq_qubo.lp"


@pytest.fixture
def qubo_model_dir(qubo_curve_bundle: Path, tmp_path: Path) -> Path:
    directory = tmp_path / "qubo-models"
    shutil.copytree(qubo_curve_bundle, directory / qubo_curve_bundle.name)
    return directory


def predict_lp(client: TestClient, instance: str) -> dict:
    body = {"problemType": "QUBO", "inputFormat": "lp", "instance": instance, "solverIds": ["QrispQuboSolver"]}
    response = client.post("/v1/predictions", json=body)
    assert response.status_code == 200, response.text
    (result,) = response.json()["results"]
    return result


def test_provideqs_lp_instance_gets_a_curve_from_a_qubo_model(qubo_model_dir, tmp_path):
    with client_for(qubo_model_dir, tmp_path) as client:
        result = predict_lp(client, PROVIDEQ_EXAMPLE.read_text())

    assert result["status"] in {"AVAILABLE", "OUT_OF_DOMAIN"}, result
    assert result["model"] == {"id": "qubo-curve", "version": "1.0.0"}
    assert result["xAxis"]["unit"] == "circuit_evaluations"
    assert result["samples"] and all(0.0 <= quality <= 1.05 for _, quality in result["samples"])


def test_an_instance_the_bound_solver_refuses_is_unsupported(qubo_model_dir, tmp_path):
    with client_for(qubo_model_dir, tmp_path) as client:
        (bundle,) = client.app.state.registry.bundles.values()
        bundle.solver.refusal = lambda instance_path: "k = 5 exceeds the size gate 4"
        result = predict_lp(client, PROVIDEQ_EXAMPLE.read_text())

    assert result["status"] == "UNSUPPORTED"
    assert result["message"] == "k = 5 exceeds the size gate 4"
    assert "curve" not in result


def test_the_service_loads_without_the_training_only_packages():
    """The serving extra installs none of them, so nothing the service imports may need them."""
    import subprocess
    import sys

    from conftest import PROJECT_ROOT

    blocked = "import sys\nfor name in ('optuna', 'lifelines', 'matplotlib', 'qrisp'):\n    sys.modules[name] = None\n"
    completed = subprocess.run(
        [sys.executable, "-c", blocked + "import bench.serving.app"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
