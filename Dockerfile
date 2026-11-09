# syntax=docker/dockerfile:1.7
#
# ZenBot image. Based on the Chipzen IP-protected Python starter: the
# builder stage compiles bot.py and the zenbot package to Cython .so
# modules, and the runtime stage ships only the compiled modules.
#
# Build:   docker build --platform linux/amd64 -t zenbot:v1 .
# Export:  docker save zenbot:v1 | gzip > zenbot-v1.tar.gz

# Alpine keeps the image well under the platform's 200 MB cap (slim + numpy is ~290 MB).
# Build for the platform's architecture: docker build --platform linux/amd64 ...
FROM python:3.12-alpine AS builder
WORKDIR /build
RUN apk add --no-cache gcc musl-dev
RUN pip install --no-cache-dir "cython==3.0.*" "setuptools>=68"
COPY bot.py .
COPY zenbot/ zenbot/
# Compile every module except the package __init__ (empty), then drop the sources.
RUN cythonize -i -3 bot.py zenbot/[!_]*.py \
    && rm bot.py \
    && find zenbot -name "*.py" ! -name "__init__.py" -delete \
    && find zenbot -name "*.c" -delete \
    && rm -rf build

FROM python:3.12-alpine
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1
WORKDIR /bot
COPY requirements.txt .
RUN pip install -r requirements.txt \
    && find /usr/local/lib/python3.12 -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true \
    && find /usr/local/lib/python3.12 -type d -name tests -exec rm -rf {} + 2>/dev/null || true
COPY --from=builder /build/*.so /bot/
COPY --from=builder /build/zenbot/ /bot/zenbot/
RUN addgroup -S -g 10001 bot && \
    adduser -S -u 10001 -G bot -h /bot -s /sbin/nologin bot && \
    chown -R bot:bot /bot
USER 10001
ENTRYPOINT ["python", "-c", "from bot import main; main()"]
