# Copyright 2026 Utkarsh Verma
# Licensed under the Apache License, Version 2.0 (see LICENSE).
#
# Auvora EyeAuth production image (CPU). Model files and keys are NOT baked in: mount the models read-only at /models
# and pass keys through the environment or a secrets manager. See deploy/README.md.

# ---- build stage: compile wheels (insightface needs a C++ compiler) ------------------------------------------
FROM python:3.12-slim AS build
RUN apt-get update && apt-get install -y --no-install-recommends build-essential && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY pyproject.toml README.md LICENSE NOTICE THIRD_PARTY_NOTICES.md ./
COPY eyeauth ./eyeauth
RUN pip wheel --no-cache-dir --wheel-dir /wheels ".[server]"

# ---- runtime stage -------------------------------------------------------------------------------------------
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libglib2.0-0 && rm -rf /var/lib/apt/lists/* \
 && useradd --uid 10001 --create-home --shell /usr/sbin/nologin eyeauth
# insightface depends on the GUI build `opencv-python`, which needs X11/OpenGL libraries the slim image lacks and
# shadows the headless build. Keep only `opencv-python-headless` (same cv2 API, no GUI libraries).
RUN --mount=type=bind,from=build,source=/wheels,target=/wheels \
    pip install --no-cache-dir --no-index --find-links=/wheels "auvora-eyeauth[server]" \
 && pip uninstall -y opencv-python opencv-python-headless \
 && pip install --no-cache-dir --no-index --find-links=/wheels --no-deps opencv-python-headless \
 && python -c "import cv2, onnxruntime, insightface, eyeauth.auth.web.app"
USER eyeauth
WORKDIR /home/eyeauth
ENV PYTHONUNBUFFERED=1 \
    EYEAUTH_MODEL=/models/eyeband_ir50_v0.1.onnx.enc \
    EYEAUTH_LIVENESS_DIR=/models/liveness \
    INSIGHTFACE_ROOT=/models/insightface \
    EYEAUTH_CACHE=/home/eyeauth/.cache \
    WORKERS=2
EXPOSE 8000
# The app rejects Host headers not in EYEAUTH_ALLOWED_HOSTS, so the health check sends the first allowed host.
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import os,sys,urllib.request as u; h=os.environ.get('EYEAUTH_ALLOWED_HOSTS','127.0.0.1').split(',')[0].strip(); sys.exit(0 if u.urlopen(u.Request('http://127.0.0.1:8000/healthz',headers={'Host':h}),timeout=4).status==200 else 1)"
CMD ["sh", "-c", "exec uvicorn eyeauth.auth.web.app:create_app --factory --host 0.0.0.0 --port 8000 --workers ${WORKERS} --proxy-headers --forwarded-allow-ips '*' --no-server-header --no-access-log"]
