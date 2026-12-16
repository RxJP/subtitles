"""SRT and transcript serialization."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from .schema import CheckpointState, Segment


def format_srt_timestamp(seconds: float) -> str:
    """Format seconds as ``HH:MM:SS,mmm``."""
    total_ms = max(0, round(seconds * 1000))
    hours, remainder = divmod(total_ms, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def render_srt(segments: Sequence[Segment]) -> str:
    """Render timed segments to SubRip (SRT) text."""
    blocks: list[str] = []
    for index, segment in enumerate(segments, start=1):
        start = max(0.0, segment.start)
        end = max(start, segment.end)
        text = "\n".join(line.strip() for line in segment.text.strip().splitlines() if line.strip())
        blocks.append(
            f"{index}\n{format_srt_timestamp(start)} --> {format_srt_timestamp(end)}\n{text}\n"
        )
    return "\n".join(blocks)


def render_transcript(state: CheckpointState) -> str:
    """Render the timed transcript as pretty-printed JSON."""
    payload: dict[str, Any] = {
        "source_file": state.source.path,
        "source_language": state.language,
        "source_language_probability": (
            round(state.language_probability, 4) if state.language_probability is not None else None
        ),
        "output_language": state.options.output_language,
        "task": state.task,
        "model": state.options.model,
        "duration_seconds": round(state.audio_duration, 3),
        "segments": [
            {
                "id": index,
                "start": round(segment.start, 3),
                "end": round(segment.end, 3),
                "text": segment.text,
            }
            for index, segment in enumerate(state.segments, start=1)
        ],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
