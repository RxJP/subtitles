"""Atomic file writes and checkpoint persistence."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from .errors import CheckpointError
from .schema import CheckpointState, JobOptions, SourceFingerprint

CHECKPOINT_FILENAME = "checkpoint.json"
AUDIO_FILENAME = "audio.wav"


def atomic_write_text(path: Path, content: str) -> None:
    """Write UTF-8 text to ``path`` via a temporary file and atomic rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    except BaseException:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        raise


def default_work_dir(output_path: Path) -> Path:
    """Return the default per-output work directory, e.g. ``subs.srt.work``."""
    return output_path.parent / f"{output_path.name}.work"


def default_transcript_path(output_path: Path) -> Path:
    """Return the default transcript JSON path for an SRT output path."""
    if output_path.suffix.lower() == ".srt":
        return output_path.with_suffix(".transcript.json")
    return output_path.parent / f"{output_path.name}.transcript.json"


def load_checkpoint(work_dir: Path) -> CheckpointState | None:
    """Load a checkpoint, returning ``None`` if none exists.

    Raises:
        CheckpointError: if the file exists but cannot be parsed.
    """
    path = work_dir / CHECKPOINT_FILENAME
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return CheckpointState.from_dict(raw)
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise CheckpointError(f"Checkpoint '{path}' is unreadable: {exc}") from exc


def save_checkpoint(state: CheckpointState, work_dir: Path) -> None:
    """Atomically persist checkpoint state."""
    path = work_dir / CHECKPOINT_FILENAME
    payload = json.dumps(state.to_dict(), ensure_ascii=False, indent=2) + "\n"
    atomic_write_text(path, payload)


def checkpoint_mismatch_reason(
    state: CheckpointState,
    source: SourceFingerprint,
    options: JobOptions,
) -> str | None:
    """Explain why a checkpoint cannot be reused, or return ``None`` if it can."""
    if state.source != source:
        return "the input file or its modification time changed"
    if state.options != options:
        previous = state.options.to_dict()
        requested = options.to_dict()
        return f"job options changed (checkpoint: {previous}, requested: {requested})"
    return None


def clear_checkpoint_artifacts(work_dir: Path) -> None:
    """Remove files owned by the pipeline from ``work_dir``.

    Unrelated files in a user-supplied work directory are left untouched, and
    the directory itself is removed only if it is empty.
    """
    if not work_dir.exists():
        return
    for filename in (CHECKPOINT_FILENAME, AUDIO_FILENAME):
        (work_dir / filename).unlink(missing_ok=True)
        for temp_file in work_dir.glob(f".{filename}.*.tmp"):
            temp_file.unlink(missing_ok=True)
    try:
        work_dir.rmdir()
    except OSError:
        pass
