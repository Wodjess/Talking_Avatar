"""Celery application — Redis as broker and result backend.

Background processing lives here: the API enqueues ``generate_video`` and
returns immediately, so request handling never blocks on the GPU pipeline.
The worker runs single-task-at-a-time (prefetch 1) because each job uses the
GPU exclusively.
"""
from __future__ import annotations

from celery import Celery

from .config import settings

celery_app = Celery(
    "talking_avatar",
    broker=settings.redis_url,
    backend=settings.redis_url,
    include=["app.tasks"],
)

celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    task_track_started=True,
    worker_prefetch_multiplier=1,
    task_acks_late=True,
    worker_max_tasks_per_child=50,
    broker_connection_retry_on_startup=True,
)
