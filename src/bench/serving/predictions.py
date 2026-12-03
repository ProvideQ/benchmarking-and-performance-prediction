"""One request: describe the instance once per extractor, then ask every requested model.

Feature extraction is the expensive part (up to tens of seconds for the graph encoder),
and every model whose bundle shares an extractor fingerprint would compute the same row.
So rows are computed once per (instance, extractor) and kept in a small LRU cache, which
also serves the same sub-problem appearing twice in a ProvideQ tree.

The service shares a small machine with the solvers it predicts. Extractions run on a
bounded pool, and a request that cannot get all its features within the timeout is
answered FAILED rather than held open.
"""

from __future__ import annotations

import hashlib
import logging
import math
import tempfile
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from enum import Enum
from pathlib import Path
from typing import Any

from bench.core.features import spec_of
from bench.core.inference import DescriptionFailed, extract_raw_row
from bench.features.encoding import align_to_model
from bench.serving.applicability import out_of_domain_warnings
from bench.serving.bundles import BundleRegistry, LoadedBundle
from bench.serving.responses import RESPONSE_BUILDERS

logger = logging.getLogger("bench.serving.predictions")

# The file suffix an extractor sees for each input format a bundle may declare.
INPUT_FORMAT_SUFFIXES = {"lp": ".lp", "npy": ".npy", "json": ".json"}


class PredictionStatus(str, Enum):
    AVAILABLE = "AVAILABLE"
    OUT_OF_DOMAIN = "OUT_OF_DOMAIN"
    UNSUPPORTED = "UNSUPPORTED"
    FAILED = "FAILED"


def solver_refusal(bundle: LoadedBundle, instance_path: Path) -> str | None:
    """Why the bound solver cannot run this instance, if it says so. Unreadable input is left to extraction."""
    refusal = getattr(bundle.solver, "refusal", None)
    if refusal is None:
        return None
    try:
        return refusal(instance_path)
    except (OSError, ValueError):
        return None


def all_finite(value: Any) -> bool:
    """JSON cannot carry NaN or infinity, so a response holding one must not be sent."""
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, dict):
        return all(all_finite(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(all_finite(item) for item in value)
    return True


class FeatureCache:
    """A bounded LRU of extracted rows, keyed by instance hash and extractor fingerprint."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self._rows: OrderedDict[tuple[str, str], Any] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: tuple[str, str]) -> Any | None:
        with self._lock:
            if key not in self._rows:
                return None
            self._rows.move_to_end(key)
            return self._rows[key]

    def put(self, key: tuple[str, str], value: Any) -> None:
        with self._lock:
            self._rows[key] = value
            self._rows.move_to_end(key)
            while len(self._rows) > self.capacity:
                self._rows.popitem(last=False)


class PredictionService:
    def __init__(
        self,
        registry: BundleRegistry,
        max_concurrent_extractions: int = 1,
        extraction_timeout_sec: float = 60.0,
        feature_cache_size: int = 256,
    ) -> None:
        self.registry = registry
        self.extraction_timeout_sec = extraction_timeout_sec
        self.cache = FeatureCache(feature_cache_size)
        self._pool = ThreadPoolExecutor(max_workers=max_concurrent_extractions, thread_name_prefix="extraction")

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)

    def predict(
        self,
        problem_type: str,
        input_format: str,
        instance: str,
        solver_ids: list[str] | None,
    ) -> dict[str, Any]:
        instance_hash = hashlib.sha256(instance.encode()).hexdigest()
        available = {bundle.solver_id: bundle for bundle in self.registry.for_problem_type(problem_type)}
        requested = solver_ids if solver_ids is not None else sorted(available)

        suffix = INPUT_FORMAT_SUFFIXES.get(input_format)
        if suffix is None:
            unsupported = f"unknown input format {input_format!r}"
            results = [self._status(solver_id, PredictionStatus.UNSUPPORTED, unsupported) for solver_id in requested]
            return {"instanceHash": instance_hash, "featureMs": 0.0, "results": results}

        with tempfile.TemporaryDirectory(prefix="prediction-") as directory:
            instance_path = Path(directory) / f"instance{suffix}"
            instance_path.write_text(instance)
            results, feature_ms = self._predict_all(requested, available, input_format, instance_hash, instance_path)

        order = {solver_id: index for index, solver_id in enumerate(requested)}
        results.sort(key=lambda result: order.get(result["solverId"], len(order)))
        return {"instanceHash": instance_hash, "featureMs": round(feature_ms, 1), "results": results}

    def _predict_all(
        self,
        requested: list[str],
        available: dict[str, LoadedBundle],
        input_format: str,
        instance_hash: str,
        instance_path: Path,
    ) -> tuple[list[dict[str, Any]], float]:
        results = []
        # Group by extractor so each distinct description is computed once.
        groups: dict[str, list[LoadedBundle]] = {}
        for solver_id in requested:
            bundle = available.get(solver_id)
            if bundle is None:
                results.append(self._status(solver_id, PredictionStatus.UNSUPPORTED, "no model for this solver"))
            elif input_format not in bundle.binding["input_formats"]:
                results.append(
                    self._status(
                        solver_id,
                        PredictionStatus.UNSUPPORTED,
                        f"the model reads {bundle.binding['input_formats']}, not {input_format!r}",
                        bundle,
                    )
                )
            elif refusal := solver_refusal(bundle, instance_path):
                results.append(self._status(solver_id, PredictionStatus.UNSUPPORTED, refusal, bundle))
            else:
                groups.setdefault(bundle.extractor_fingerprint, []).append(bundle)

        # One deadline for the whole request: the caller times out the request, not each group.
        deadline = time.monotonic() + self.extraction_timeout_sec
        feature_ms = 0.0
        for fingerprint, bundles in groups.items():
            started = time.perf_counter()
            try:
                raw_row = self._raw_row(instance_hash, fingerprint, bundles[0], instance_path, deadline)
            except (DescriptionFailed, FutureTimeout, ValueError) as error:
                message = (
                    f"feature extraction exceeded {self.extraction_timeout_sec:g}s"
                    if isinstance(error, FutureTimeout)
                    else str(error)
                )
                for bundle in bundles:
                    results.append(self._status(bundle.solver_id, PredictionStatus.FAILED, message, bundle))
                continue
            feature_ms += (time.perf_counter() - started) * 1000.0
            for bundle in bundles:
                results.append(self._predict_one(bundle, raw_row))
        return results, feature_ms

    def _raw_row(
        self, instance_hash: str, fingerprint: str, bundle: LoadedBundle, instance_path: Path, deadline: float
    ):
        """The extractor's raw row for this instance, from the cache or computed before the deadline."""
        key = (instance_hash, fingerprint)
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise FutureTimeout()
        future = self._pool.submit(extract_raw_row, bundle.extractor, instance_path)
        raw_row = future.result(timeout=remaining)
        self.cache.put(key, raw_row)
        return raw_row

    def _predict_one(self, bundle: LoadedBundle, raw_row) -> dict[str, Any]:
        try:
            aligned = align_to_model(raw_row, spec_of(bundle.extractor), bundle.manifest["feature_names"])
            prediction = bundle.model.predict(aligned.frame)
            body = RESPONSE_BUILDERS[bundle.manifest["task"]](bundle, prediction)
        except Exception:  # a broken model must not take the other solvers down
            logger.exception("prediction failed for %s", bundle.solver_id)
            # The exception is in the log; its text may name internal paths, so the caller gets none.
            return self._status(bundle.solver_id, PredictionStatus.FAILED, "prediction failed", bundle)
        if not all_finite(body):
            message = "the model predicted non-finite values"
            return self._status(bundle.solver_id, PredictionStatus.FAILED, message, bundle)

        warnings = out_of_domain_warnings(aligned.frame, bundle.binding.get("training_domain", {}))
        status = PredictionStatus.OUT_OF_DOMAIN if warnings else PredictionStatus.AVAILABLE
        result = self._status(bundle.solver_id, status, None, bundle)
        result.update(body)
        result["applicability"] = {
            "inDomain": not warnings,
            "warnings": warnings + list(aligned.concerns),
        }
        return result

    @staticmethod
    def _status(solver_id: str, status: PredictionStatus, message: str | None, bundle: LoadedBundle | None = None):
        result: dict[str, Any] = {"solverId": solver_id, "status": status.value, "message": message}
        if bundle is not None:
            binding = bundle.binding
            result["model"] = {"id": bundle.bundle_id, "version": bundle.version}
            result["xAxis"] = bundle.x_axis
            result["quality"] = binding["quality"]
        return result
