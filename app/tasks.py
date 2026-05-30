"""Celery task entrypoints. Kept thin — real work is in app.pipeline."""
from __future__ import annotations

from .celery_app import celery_app


@celery_app.task(name="generate_video", bind=True, max_retries=0)
def generate_video(self, job_id: str) -> str:
    # Imported lazily so the (heavy) ML modules load only inside the worker.
    from .pipeline.pipeline import run_pipeline

    run_pipeline(job_id)
    return job_id
