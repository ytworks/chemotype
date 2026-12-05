# syntax=docker/dockerfile:1
#
# Official image for the `scaf` CLI.
#
#   CPU image:  docker build -t chemotype .
#   GPU image:  docker build -t chemotype:gpu --build-arg VARIANT=gpu .
#   Test image: docker build -t chemotype:test --target test .
#
#   docker run --rm -v "$PWD":/data chemotype describe
#   docker run --rm --gpus all -v "$PWD":/data chemotype:gpu search --engine gpu ...

ARG VARIANT=cpu

# ---- runtime bases -------------------------------------------------------
# Both variants start from the same Python image. The GPU variant gets the CUDA
# runtime, NVRTC and headers from the wheels that CuPy's "ctk" extra installs;
# the NVIDIA driver libraries are injected by the container runtime (--gpus).
FROM python:3.12-slim-bookworm AS runtime-cpu

FROM python:3.12-slim-bookworm AS runtime-gpu
# CuPy caches compiled kernels under $HOME by default, which is the mounted data
# directory for this image; keep the cache out of the user's data.
ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    CUPY_CACHE_DIR=/tmp/cupy-cache

FROM runtime-${VARIANT} AS runtime-base

# ---- build: install the package into a relocatable venv ------------------
FROM runtime-base AS build
ARG VARIANT
WORKDIR /src
# The compiler is only needed here, for the native CPU kernel (src/chemotype/_ckernel.c).
RUN apt-get update \
 && apt-get install -y --no-install-recommends gcc libc6-dev \
 && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
COPY pyproject.toml setup.py README.md LICENSE ./
COPY src ./src
RUN if [ "$VARIANT" = "gpu" ]; then pip install ".[gpu]"; else pip install .; fi

# ---- test: the same venv plus pytest and the test suite ------------------
FROM build AS test
RUN pip install "pytest>=8"
COPY tests ./tests
COPY examples ./examples
COPY benchmarks ./benchmarks
CMD ["python", "-m", "pytest"]

# ---- final ---------------------------------------------------------------
FROM runtime-base AS final
COPY --from=build /opt/venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1
RUN groupadd --system --gid 10001 scaf \
 && useradd --system --uid 10001 --gid scaf --home-dir /data --no-create-home scaf \
 && mkdir -p /data && chown scaf:scaf /data
USER scaf
WORKDIR /data
ENTRYPOINT ["scaf"]
CMD ["describe"]
