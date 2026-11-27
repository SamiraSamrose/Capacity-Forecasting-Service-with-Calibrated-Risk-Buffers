FROM node:20-slim AS ui
WORKDIR /ui
COPY dashboard/package.json ./
RUN npm install --no-audit --no-fund
COPY dashboard/ ./
RUN npm run build

FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PORT=8080 ARTIFACT_DIR=/app/artifacts DASHBOARD_DIST=/app/dashboard/dist \
    REQUEST_TIMEOUT_S=5 LOG_LEVEL=INFO
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir -e .
COPY artifacts ./artifacts
COPY --from=ui /ui/dist ./dashboard/dist
RUN useradd -m app && chown -R app /app
USER app
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import os,urllib.request;urllib.request.urlopen('http://localhost:'+os.environ['PORT']+'/health')"
CMD exec uvicorn capfc.api:app --host 0.0.0.0 --port ${PORT} --timeout-keep-alive 30
