#!/usr/bin/env bash
# Deploy to Cloud Run. Requires: gcloud auth, PROJECT_ID. Optional: REGION, SVC. Model artifacts are baked into the image.
set -euo pipefail
: "${PROJECT_ID:?set PROJECT_ID}" ; REGION="${REGION:-us-central1}" ; SVC="${SVC:-capfc}"
IMG="${REGION}-docker.pkg.dev/${PROJECT_ID}/capfc/${SVC}:$(git rev-parse --short HEAD)"
gcloud config set project "$PROJECT_ID" >/dev/null
gcloud services enable run.googleapis.com artifactregistry.googleapis.com cloudbuild.googleapis.com
gcloud artifacts repositories describe capfc --location "$REGION" >/dev/null 2>&1 || \
  gcloud artifacts repositories create capfc --repository-format=docker --location "$REGION"
gcloud builds submit --tag "$IMG" .
gcloud run deploy "$SVC" --image "$IMG" --region "$REGION" --allow-unauthenticated \
  --cpu 2 --memory 2Gi --min-instances "${MIN_INSTANCES:-0}" --max-instances 5 --concurrency 40 --port 8080 \
  --timeout 30 --set-env-vars "LOG_LEVEL=INFO,REQUEST_TIMEOUT_S=5"
gcloud run services describe "$SVC" --region "$REGION" --format='value(status.url)'
