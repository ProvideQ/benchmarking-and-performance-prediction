# The pipeline image: Python, the pipeline and the QUBO experiments.
#
#   docker build -t qubo-pipeline .


FROM python:3.12-slim AS qubo

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
# The image has no .git: run manifests record the commit it was built from (`make build`).
ARG BENCH_GIT_SHA=
ENV BENCH_GIT_SHA=${BENCH_GIT_SHA}

WORKDIR /app

COPY --from=ghcr.io/astral-sh/uv:0.13.12 /uv /bin/uv
# The environment lives outside /app so that a bind mount cannot shadow it. Installed from
# uv.lock exactly; the dependencies first, so that a code change reuses their layer.
ENV UV_PROJECT_ENVIRONMENT=/opt/venv UV_LINK_MODE=copy
ENV PATH="/opt/venv/bin:${PATH}"
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --extra train --no-install-project

# The committed encoder weights define the qubo_gnn columns, so the image carries them.
COPY tools/qubo_gnn.npz tools/qubo_gnn.json /app/tools/
COPY src/ ./src/
RUN uv sync --frozen --no-dev --extra train --no-editable && rm -rf src
COPY experiments/ ./experiments/

RUN python -c "from bench.plugins.features.qubo_gnn import QuboGnnFeatureExtractor; QuboGnnFeatureExtractor().precheck()"
