"""Public exports for the MagtuAI benchmark."""

from .metrics import score_run
from .runner import run_suite

__all__ = ["run_suite", "score_run"]
