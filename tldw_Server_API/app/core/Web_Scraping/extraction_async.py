"""Compatibility name for the shared bounded extraction executor."""

from .orchestration.executor import run_extraction as run_extraction_in_thread

__all__ = ["run_extraction_in_thread"]
