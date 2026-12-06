# Official Strata v0.2.27 CUDA 13 runtime image (pinned by digest).
# Bundles /opt/strata/terminal (Python 3.12 + serve.server), strata, strata-q4-lite, strata-vision, and tini.
FROM ghcr.io/niko1221/strata:0.2.27-cuda13@sha256:b6dd088e08ccf41c6332e5b7e07dbc2789e49813eedd9d7b748e1ee5cff3e42b

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    CONFIG_DIR=/app/configs \
    MODEL_PROFILE=qwen4-35b-a3b

WORKDIR /app

COPY controller/requirements.txt /app/controller/requirements.txt
RUN apt-get update \
 && apt-get install -y --no-install-recommends python3 python3-venv \
 && rm -rf /var/lib/apt/lists/* \
 && python3 -m venv /opt/controller-venv \
 && /opt/controller-venv/bin/pip install --no-cache-dir -r /app/controller/requirements.txt

COPY controller/ /app/controller/
COPY configs/ /app/configs/

EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=5s --start-period=15s --retries=5 \
  CMD ["/opt/controller-venv/bin/python3", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"]

STOPSIGNAL SIGTERM
ENTRYPOINT ["/usr/bin/tini", "--", "/opt/controller-venv/bin/uvicorn", "controller.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
CMD []
