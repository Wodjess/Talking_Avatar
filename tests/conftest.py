"""Test bootstrap: force the no-ML engine and an in-memory Redis before imports."""
import os

os.environ.setdefault("LIPSYNC_ENGINE", "dummy")
os.environ.setdefault("DEVICE", "cpu")
os.environ.setdefault("REDIS_URL", "redis://localhost:6379/15")
