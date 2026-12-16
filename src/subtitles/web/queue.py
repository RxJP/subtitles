"""In-memory job queue and background worker for the subtitle web interface."""

from __future__ import annotations

import re
import threading
import uuid
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from ..checkpoint import default_transcript_path
from ..errors import SubtitleError, ValidationError
from ..languages import normalize_language, validate_language_pair
from ..pipeline import PipelineConfig, PipelineResult, run_pipeline, validate_vad_options

JobStatus = Literal["queued", "running", "paused", "done", "failed", "canceled"]

Runner = Callable[..., PipelineResult]

MAX_LOG_LINES = 200
_PROGRESS_RE = re.compile(r"^\[[^\]]+\]\s+(\d+(?:\.\d+)?)%\s*\|\s*(.*)$")
_AUDIO_READY_RE = re.compile(r"Audio ready:\s*([\d.]+)s\.")
_RESUMING_RE = re.compile(r"Resuming from checkpoint:\s*(\d+)\s+segment")
_FINISHED_RE = re.compile(r"Finished:\s*(\d+)\s+subtitle segment")


class JobNotFoundError(KeyError):
    """No job exists with the requested id."""


class InvalidJobError(ValueError):
    """A job cannot be added or moved because of its current state or inputs."""


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def default_output_path(input_path: Path) -> Path:
    """Derive e.g. ``movie.mp4`` -> ``movie.srt``."""
    return input_path.with_name(f"{input_path.stem}.srt")


def build_config(
    *,
    input_path: str | Path,
    output_path: str | Path | None = None,
    input_language: str | None = "auto",
    output_language: str = "en",
    model: str = "large-v3",
    device: str = "cuda",
    compute_type: str | None = None,
    beam_size: int = 5,
    vad: bool = True,
    vad_threshold: float = 0.5,
    vad_min_silence_ms: int = 2000,
    vad_speech_pad_ms: int = 400,
    fresh: bool = False,
) -> PipelineConfig:
    """Validate web form values and resolve them into a ``PipelineConfig``."""
    raw_input = str(input_path).strip()
    if not raw_input:
        raise ValidationError("Input path must not be empty.")
    resolved_input = Path(raw_input).expanduser().resolve()
    if not resolved_input.exists():
        raise ValidationError(f"Input file does not exist: {raw_input}")
    if not resolved_input.is_file():
        raise ValidationError(f"Input path is not a file: {raw_input}")

    normalized_output_language = normalize_language(output_language, name="output language")
    assert normalized_output_language is not None
    normalized_input_language = normalize_language(
        input_language or "auto",
        allow_auto=True,
        name="input language",
    )
    validate_language_pair(normalized_input_language, normalized_output_language)
    validate_vad_options(vad_threshold, vad_min_silence_ms, vad_speech_pad_ms)

    normalized_model = model.strip() if isinstance(model, str) else ""
    if not normalized_model:
        raise ValidationError("Model name must not be empty.")
    if device not in {"cuda", "cpu", "auto"}:
        raise ValidationError("device must be one of: cuda, cpu, auto.")
    if beam_size < 1:
        raise ValidationError("beam_size must be at least 1.")

    if output_path is not None and str(output_path).strip():
        resolved_output = Path(str(output_path).strip()).expanduser().resolve()
        if resolved_output.exists() and resolved_output.is_dir():
            raise ValidationError(f"SRT output path is a directory: {output_path}")
    else:
        resolved_output = default_output_path(resolved_input).resolve()

    if resolved_output == resolved_input:
        raise ValidationError("Input and SRT output paths must be different.")

    resolved_transcript = default_transcript_path(resolved_output).expanduser().resolve()
    if resolved_transcript.exists() and resolved_transcript.is_dir():
        raise ValidationError(f"Transcript output path is a directory: {resolved_transcript}")
    if len({resolved_input, resolved_output, resolved_transcript}) != 3:
        raise ValidationError(
            "Input, SRT output, and transcript output paths must all be different."
        )

    normalized_compute = compute_type.strip() if isinstance(compute_type, str) else None
    if normalized_compute == "":
        normalized_compute = None

    return PipelineConfig(
        input_path=resolved_input,
        output_path=resolved_output,
        output_language=normalized_output_language,
        input_language=normalized_input_language,
        model=normalized_model,
        device=device,
        compute_type=normalized_compute,
        beam_size=beam_size,
        vad=vad,
        vad_threshold=vad_threshold,
        vad_min_silence_ms=vad_min_silence_ms,
        vad_speech_pad_ms=vad_speech_pad_ms,
        fresh=fresh,
    )


class JobPause:
    """Cooperative pause flag passed to the pipeline."""

    def __init__(self) -> None:
        self._event = threading.Event()

    @property
    def requested(self) -> bool:
        return self._event.is_set()

    def request(self) -> None:
        self._event.set()

    def reset(self) -> None:
        self._event.clear()


@dataclass
class Job:
    id: str
    config: PipelineConfig
    status: JobStatus = "queued"
    created_at: str = field(default_factory=_utc_now)
    started_at: str | None = None
    finished_at: str | None = None
    progress: float = 0.0
    segments: int = 0
    audio_duration: float | None = None
    detected_language: str | None = None
    last_message: str = "Queued."
    logs: deque[str] = field(default_factory=lambda: deque(maxlen=MAX_LOG_LINES))
    error: str | None = None
    pause: JobPause = field(default_factory=JobPause)
    cancel_requested: bool = False
    result: dict[str, str] | None = None

    def to_dict(self) -> dict[str, Any]:
        output = self.config.output_path
        transcript = Path(self.result["transcript_path"]) if self.result else None
        if transcript is None:
            transcript = default_transcript_path(output)
        return {
            "id": self.id,
            "status": self.status,
            "input_path": str(self.config.input_path),
            "input_name": self.config.input_path.name,
            "output_path": str(output),
            "output_name": output.name,
            "transcript_path": str(transcript),
            "transcript_name": transcript.name,
            "output_exists": output.exists() if self.status == "done" else False,
            "input_language": self.config.input_language or "auto",
            "output_language": self.config.output_language,
            "model": self.config.model,
            "device": self.config.device,
            "compute_type": self.config.compute_type,
            "beam_size": self.config.beam_size,
            "vad": self.config.vad,
            "vad_threshold": self.config.vad_threshold,
            "vad_min_silence_ms": self.config.vad_min_silence_ms,
            "vad_speech_pad_ms": self.config.vad_speech_pad_ms,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "progress": round(max(0.0, min(100.0, self.progress)), 1),
            "segments": self.segments,
            "audio_duration": (
                round(self.audio_duration, 2) if self.audio_duration is not None else None
            ),
            "detected_language": self.detected_language,
            "last_message": self.last_message,
            "logs": list(self.logs)[-80:],
            "error": self.error,
            "pause_requested": self.pause.requested,
            "cancel_requested": self.cancel_requested,
            "result": self.result,
        }


class JobQueue:
    """Thread-safe FIFO queue that runs subtitle jobs one at a time."""

    def __init__(
        self,
        *,
        runner: Runner = run_pipeline,
        start_worker: bool = True,
    ) -> None:
        self._runner = runner
        self._jobs: dict[str, Job] = {}
        self._order: list[str] = []
        self._current_id: str | None = None
        self._lock = threading.RLock()
        self._wakeup = threading.Condition(self._lock)
        self._stop_requested = False
        self._version = 0
        self._worker: threading.Thread | None = None
        self._started = False
        if start_worker:
            self.start()

    # ------------------------------------------------------------- lifecycle
    def start(self) -> None:
        with self._lock:
            if self._started:
                return
            self._started = True
            self._stop_requested = False
            self._worker = threading.Thread(
                target=self._worker_loop,
                name="subtitles-web-worker",
                daemon=True,
            )
            self._worker.start()
            self._wakeup.notify_all()

    def shutdown(self, timeout: float = 5.0) -> None:
        with self._lock:
            self._stop_requested = True
            for job in self._jobs.values():
                if job.status == "running":
                    job.pause.request()
            self._wakeup.notify_all()
            worker = self._worker
        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout=timeout)

    def is_worker_alive(self) -> bool:
        with self._lock:
            return self._worker is not None and self._worker.is_alive()

    @property
    def stopping(self) -> bool:
        with self._lock:
            return self._stop_requested

    def _notify_locked(self) -> None:
        self._version += 1
        self._wakeup.notify_all()

    def wait_for_change(self, version: int, timeout: float = 1.0) -> int:
        """Wait until the queue snapshot version changes or shutdown starts."""
        with self._wakeup:
            self._wakeup.wait_for(
                lambda: self._version != version or self._stop_requested,
                timeout=timeout,
            )
            return self._version

    # --------------------------------------------------------------- queries
    def _require(self, job_id: str) -> Job:
        job = self._jobs.get(job_id)
        if job is None:
            raise JobNotFoundError(job_id)
        return job

    def get_job(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            return self._require(job_id).to_dict()

    def get_output_paths(self, job_id: str) -> tuple[Path, Path, Job]:
        with self._lock:
            job = self._require(job_id)
            return job.config.output_path, default_transcript_path(job.config.output_path), job

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            jobs = [self._jobs[job_id].to_dict() for job_id in self._order]
            counts = Counter(job["status"] for job in jobs)
            return {
                "version": self._version,
                "jobs": jobs,
                "current_id": self._current_id,
                "worker_alive": self.is_worker_alive(),
                "counts": {
                    "queued": counts.get("queued", 0),
                    "running": counts.get("running", 0),
                    "paused": counts.get("paused", 0),
                    "done": counts.get("done", 0),
                    "failed": counts.get("failed", 0),
                    "canceled": counts.get("canceled", 0),
                    "active": (
                        counts.get("queued", 0) + counts.get("running", 0) + counts.get("paused", 0)
                    ),
                },
            }

    # ------------------------------------------------------------- mutations
    def _active_output_exists(self, output_path: Path) -> bool:
        resolved = output_path.resolve()
        return any(
            job.status in {"queued", "running", "paused"}
            and job.config.output_path.resolve() == resolved
            for job in self._jobs.values()
        )

    def add_job(self, config: PipelineConfig) -> dict[str, Any]:
        with self._lock:
            if self._active_output_exists(config.output_path):
                raise InvalidJobError(
                    f"A job for output '{config.output_path}' is already queued or running."
                )
            job = Job(id=uuid.uuid4().hex[:10], config=config)
            self._jobs[job.id] = job
            self._order.append(job.id)
            self._notify_locked()
            return job.to_dict()

    def add_jobs(
        self, configs: list[tuple[int, PipelineConfig]]
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        created: list[dict[str, Any]] = []
        errors: list[dict[str, Any]] = []
        with self._lock:
            for index, config in configs:
                if self._active_output_exists(config.output_path):
                    errors.append(
                        {
                            "index": index,
                            "input_path": str(config.input_path),
                            "error": (
                                f"A job for output '{config.output_path}' is already "
                                "queued or running."
                            ),
                        }
                    )
                    continue
                job = Job(id=uuid.uuid4().hex[:10], config=config)
                self._jobs[job.id] = job
                self._order.append(job.id)
                created.append(job.to_dict())
            if created:
                self._notify_locked()
        return created, errors

    def request_pause(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._require(job_id)
            if job.status != "running":
                raise InvalidJobError("Only a running job can be paused.")
            if job.cancel_requested:
                raise InvalidJobError("This job is already stopping.")
            job.pause.request()
            job.last_message = "Pause requested — will pause after the current segment."
            self._notify_locked()
            return job.to_dict()

    def resume_job(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._require(job_id)
            if job.status != "paused":
                raise InvalidJobError("Only a paused job can be resumed.")
            job.status = "queued"
            job.pause.reset()
            job.cancel_requested = False
            job.error = None
            job.finished_at = None
            job.last_message = "Resumed from the last saved segment."
            self._append_log_locked(job, "— Job resumed —")
            self._notify_locked()
            return job.to_dict()

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._require(job_id)
            if job.status == "running":
                job.cancel_requested = True
                job.pause.request()
                job.last_message = "Cancel requested — stopping after the current segment."
                self._notify_locked()
                return job.to_dict()
            if job.status == "queued":
                job.status = "canceled"
                job.finished_at = _utc_now()
                job.last_message = "Canceled before starting."
                self._append_log_locked(job, "— Job canceled before starting —")
                self._notify_locked()
                return job.to_dict()
            if job.status == "paused":
                job.status = "canceled"
                job.finished_at = _utc_now()
                job.pause.reset()
                job.last_message = "Canceled while paused. Saved progress is kept."
                self._append_log_locked(job, "— Job canceled —")
                self._notify_locked()
                return job.to_dict()
            raise InvalidJobError("Only queued, running, or paused jobs can be canceled.")

    def retry_job(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._require(job_id)
            if job.status not in {"failed", "canceled"}:
                raise InvalidJobError("Only failed or canceled jobs can be retried.")
            if self._active_output_exists(job.config.output_path):
                raise InvalidJobError(
                    f"A job for output '{job.config.output_path}' is already active."
                )
            job.status = "queued"
            job.pause.reset()
            job.cancel_requested = False
            job.error = None
            job.finished_at = None
            job.last_message = "Queued for retry."
            self._append_log_locked(job, "— Retrying job —")
            self._notify_locked()
            return job.to_dict()

    def remove_job(self, job_id: str) -> None:
        with self._lock:
            job = self._require(job_id)
            if job.status == "running":
                raise InvalidJobError("Pause or cancel a running job before removing it.")
            del self._jobs[job_id]
            self._order.remove(job_id)
            self._notify_locked()

    def clear_history(self) -> int:
        with self._lock:
            removable = [
                job_id
                for job_id in self._order
                if self._jobs[job_id].status in {"done", "failed", "canceled"}
            ]
            for job_id in removable:
                del self._jobs[job_id]
                self._order.remove(job_id)
            if removable:
                self._notify_locked()
            return len(removable)

    # ---------------------------------------------------------------- worker
    def _next_queued_locked(self) -> Job | None:
        for job_id in self._order:
            job = self._jobs[job_id]
            if job.status == "queued":
                return job
        return None

    def _append_log_locked(self, job: Job, message: str) -> None:
        cleaned = message.rstrip("\r\n")
        if not cleaned:
            return
        job.logs.append(cleaned)
        job.last_message = cleaned
        progress_match = _PROGRESS_RE.match(cleaned)
        if progress_match:
            job.progress = max(0.0, min(100.0, float(progress_match.group(1))))
            job.segments += 1
            job.last_message = progress_match.group(2).strip() or cleaned
            return
        audio_match = _AUDIO_READY_RE.search(cleaned)
        if audio_match:
            job.audio_duration = float(audio_match.group(1))
            return
        resume_match = _RESUMING_RE.search(cleaned)
        if resume_match:
            job.segments = int(resume_match.group(1))
            return
        finished_match = _FINISHED_RE.search(cleaned)
        if finished_match:
            job.segments = int(finished_match.group(1))
            job.progress = 100.0

    def _make_log_callback(self, job: Job) -> Callable[[str], None]:
        def log(message: str) -> None:
            with self._lock:
                self._append_log_locked(job, message)
                self._notify_locked()

        return log

    def _worker_loop(self) -> None:
        while True:
            with self._wakeup:
                job = self._next_queued_locked()
                while job is None and not self._stop_requested:
                    self._wakeup.wait()
                    job = self._next_queued_locked()
                if job is None or self._stop_requested:
                    return
                job.status = "running"
                job.started_at = _utc_now()
                job.finished_at = None
                job.error = None
                job.result = None
                job.pause.reset()
                job.cancel_requested = False
                self._current_id = job.id
                self._append_log_locked(job, "Starting job...")
                self._notify_locked()
            self._execute(job)

    def _execute(self, job: Job) -> None:
        log = self._make_log_callback(job)
        outcome: JobStatus
        error: str | None = None
        result: PipelineResult | None = None
        try:
            result = self._runner(job.config, pause=job.pause, log=log)
        except SubtitleError as exc:
            if job.cancel_requested:
                outcome = "canceled"
                log("— Job canceled —")
            else:
                outcome = "failed"
                error = str(exc)
                log(f"Error: {error}")
        except Exception as exc:  # noqa: BLE001 - surface unexpected failures in the UI
            if job.cancel_requested:
                outcome = "canceled"
                log("— Job canceled —")
            else:
                outcome = "failed"
                error = f"Unexpected error: {exc}"
                log(error)
        else:
            if job.cancel_requested:
                outcome = "canceled"
                log("— Job canceled —")
            elif result.paused:
                outcome = "paused"
                log("Paused. Progress saved.")
            elif result.completed:
                outcome = "done"
            else:
                outcome = "failed"
                error = "The pipeline stopped without completing."

        with self._lock:
            job.status = outcome
            job.error = error
            if result is not None:
                state = result.state
                job.segments = len(state.segments)
                job.audio_duration = state.audio_duration
                job.detected_language = state.language
                if outcome == "done":
                    job.progress = 100.0
                    job.result = {
                        "output_path": str(result.output_path),
                        "transcript_path": str(result.transcript_path),
                    }
                elif outcome == "paused" and state.segments:
                    job.progress = max(
                        job.progress,
                        min(
                            100.0,
                            state.segments[-1].end / max(state.audio_duration, 1e-9) * 100,
                        ),
                    )
            if outcome == "done":
                job.last_message = f"Finished — {job.segments} subtitle segment(s) ready."
            elif outcome == "paused":
                job.last_message = f"Paused after {job.segments} segment(s)."
            if outcome in {"done", "failed", "canceled"}:
                job.finished_at = _utc_now()
            if outcome == "paused":
                job.finished_at = None
                job.pause.reset()
            elif outcome == "canceled":
                job.pause.reset()
            self._current_id = None
            self._notify_locked()
