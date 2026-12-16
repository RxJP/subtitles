"""Resumable subtitle generation with faster-whisper."""

from .pipeline import PipelineConfig, PipelineResult, run_pipeline

__version__ = "0.1.0"

__all__ = ["PipelineConfig", "PipelineResult", "__version__", "run_pipeline"]
