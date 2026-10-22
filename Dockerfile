FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    POLICY_PATH=/app/config/policy.yaml

WORKDIR /app

RUN groupadd --gid 10001 appgroup \
    && useradd --uid 10001 --gid appgroup --no-create-home --shell /usr/sbin/nologin appuser \
    && chown -R appuser:appgroup /app

COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip \
    && pip install -r /app/requirements.txt

COPY --chown=appuser:appgroup app /app/app
COPY --chown=appuser:appgroup config /app/config

USER 10001:10001

EXPOSE 8100

# When ENABLE_LOCAL_MODEL=true the router waits for JEV-27B to load before it
# starts listening, which can take up to VLLM_STARTUP_TIMEOUT_SECONDS (900s).
HEALTHCHECK --interval=30s --timeout=5s --start-period=1200s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('PORT', '8100') + '/health/ready', timeout=4)" || exit 1

CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8100} --workers 1"]
