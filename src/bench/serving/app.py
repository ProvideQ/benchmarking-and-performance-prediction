"""The prediction service, a FastAPI app under /v1.

Run with `uvicorn bench.serving.app:app --port 8090`. Configured by `PREDICTOR_*` environment variables, see `Settings`.
"""

from __future__ import annotations

import hashlib
import logging
import os
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.types import ASGIApp, Message, Receive, Scope, Send

import bench.plugins  # noqa: F401  # fills the plugin registries
from bench.serving.bundles import BundleRegistry
from bench.serving.feedback import FeedbackStore
from bench.serving.predictions import PredictionService

logger = logging.getLogger("serving")


@dataclass(frozen=True)
class Settings:
    model_dir: Path = Path("serving/models")
    feedback_db: Path = Path("feedback/feedback.db")
    max_concurrent_extractions: int = 1
    extraction_timeout_sec: float = 60.0
    max_instance_bytes: int = 20_000_000

    @classmethod
    def from_environment(cls) -> Settings:
        defaults = cls()
        environment = os.environ
        return cls(
            model_dir=Path(environment.get("PREDICTOR_MODEL_DIR", defaults.model_dir)),
            feedback_db=Path(environment.get("PREDICTOR_FEEDBACK_DB", defaults.feedback_db)),
            max_concurrent_extractions=int(
                environment.get("PREDICTOR_MAX_EXTRACTIONS", defaults.max_concurrent_extractions)
            ),
            extraction_timeout_sec=float(
                environment.get("PREDICTOR_EXTRACTION_TIMEOUT", defaults.extraction_timeout_sec)
            ),
            max_instance_bytes=int(environment.get("PREDICTOR_MAX_INSTANCE_BYTES", defaults.max_instance_bytes)),
        )


class PredictionRequest(BaseModel):
    problemType: str
    inputFormat: str
    instance: str
    # None: every solver of the problem type that has a model.
    solverIds: list[str] | None = None


class FeedbackRequest(BaseModel):
    problemType: str
    solverId: str
    inputFormat: str
    instance: str
    trace: list[dict[str, Any]] = Field(min_length=1)
    solverCode: str | None = None
    solverSettings: Any = None
    shownPrediction: dict[str, Any] | None = None
    wallRuntimeMs: int | None = None


class BodyTooLarge(Exception):
    pass


class BodySizeLimit:
    """Refuses a request body over `limit` bytes while it arrives, chunked uploads included."""

    def __init__(self, app: ASGIApp, limit: int) -> None:
        self.app = app
        self.limit = limit

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        declared = dict(scope["headers"]).get(b"content-length")
        if declared is not None and declared.isdigit() and int(declared) > self.limit:
            await self._refuse(send)
            return

        received = 0
        too_large = False
        refused = False

        async def counting_receive() -> Message:
            nonlocal received, too_large
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.limit:
                    too_large = True
                    raise BodyTooLarge
            return message

        # replaces FastAPI's 400 for the aborted read with the 413
        async def replacing_send(message: Message) -> None:
            nonlocal refused
            if not too_large:
                await send(message)
            elif not refused:
                refused = True
                await self._refuse(send)

        try:
            await self.app(scope, counting_receive, replacing_send)
        except BodyTooLarge:
            if not refused:
                await self._refuse(send)

    async def _refuse(self, send: Send) -> None:
        await JSONResponse({"detail": f"request body exceeds {self.limit} bytes"}, status_code=413)(
            {"type": "http"}, _no_receive, send
        )


async def _no_receive() -> Message:
    return {"type": "http.disconnect"}


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_environment()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        registry = BundleRegistry.load(settings.model_dir, settings.extraction_timeout_sec)
        application.state.registry = registry
        application.state.predictions = PredictionService(
            registry,
            max_concurrent_extractions=settings.max_concurrent_extractions,
            extraction_timeout_sec=settings.extraction_timeout_sec,
        )
        application.state.feedback = FeedbackStore(settings.feedback_db)
        logger.info("serving %d bundles, %d rejected", len(registry.bundles), len(registry.rejected))
        yield
        application.state.predictions.shutdown()
        application.state.feedback.close()

    application = FastAPI(title="ProvideQ performance predictor", version="1", lifespan=lifespan)
    # loose bound: JSON escaping and the feedback trace grow the body; `check_size` is exact
    application.add_middleware(BodySizeLimit, limit=2 * settings.max_instance_bytes + 1_000_000)

    def check_size(instance: str) -> None:
        if len(instance.encode()) > settings.max_instance_bytes:
            raise HTTPException(413, f"instance exceeds {settings.max_instance_bytes} bytes")

    @application.get("/v1/health")
    def health() -> dict[str, str]:
        """Returns ok while the process runs."""
        return {"status": "ok"}

    @application.get("/v1/ready")
    def ready(request: Request) -> JSONResponse:
        """Returns 200 once a bundle is loaded, else 503; lists rejected bundles."""
        registry: BundleRegistry = request.app.state.registry
        body = {"models": len(registry.bundles), "rejected": registry.rejected}
        return JSONResponse(body, status_code=200 if registry.bundles else 503)

    @application.get("/v1/models")
    def models(request: Request, problemType: str | None = None) -> list[dict[str, Any]]:
        registry: BundleRegistry = request.app.state.registry
        return [
            bundle.describe()
            for bundle in registry.bundles.values()
            if problemType is None or bundle.problem_type == problemType
        ]

    # sync handler: runs on FastAPI's thread pool, off the event loop
    @application.post("/v1/predictions")
    def predict(request: Request, body: PredictionRequest) -> dict[str, Any]:
        check_size(body.instance)
        service: PredictionService = request.app.state.predictions
        return service.predict(body.problemType, body.inputFormat, body.instance, body.solverIds)

    @application.post("/v1/feedback", status_code=202)
    def feedback(request: Request, body: FeedbackRequest) -> dict[str, Any]:
        check_size(body.instance)
        store: FeedbackStore = request.app.state.feedback
        record_id = store.append(body.model_dump(), hashlib.sha256(body.instance.encode()).hexdigest())
        return {"id": record_id}

    return application


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
app = create_app()
