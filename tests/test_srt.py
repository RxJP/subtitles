"""Tests for SRT and transcript formatting."""

from __future__ import annotations

import json

from subtitles.schema import CheckpointState, JobOptions, Segment, SourceFingerprint
from subtitles.srt import format_srt_timestamp, render_srt, render_transcript


def test_format_srt_timestamp() -> None:
    assert format_srt_timestamp(0) == "00:00:00,000"
    assert format_srt_timestamp(1.234) == "00:00:01,234"
    assert format_srt_timestamp(59.9999) == "00:01:00,000"
    assert format_srt_timestamp(3600) == "01:00:00,000"
    assert format_srt_timestamp(3661.5) == "01:01:01,500"
    assert format_srt_timestamp(360000.123) == "100:00:00,123"
    assert format_srt_timestamp(-1) == "00:00:00,000"


def test_render_srt_numbers_blocks_and_normalizes_text() -> None:
    segments = [
        Segment(0.0, 1.5, "  Hello world  "),
        Segment(1.5, 3.0004, "First line\n  second line  "),
        Segment(4.0, 4.0, "Zero length"),
    ]
    assert render_srt(segments) == (
        "1\n"
        "00:00:00,000 --> 00:00:01,500\n"
        "Hello world\n"
        "\n"
        "2\n"
        "00:00:01,500 --> 00:00:03,000\n"
        "First line\n"
        "second line\n"
        "\n"
        "3\n"
        "00:00:04,000 --> 00:00:04,000\n"
        "Zero length\n"
    )


def test_render_empty_srt() -> None:
    assert render_srt([]) == ""


def test_render_transcript_json() -> None:
    state = CheckpointState(
        source=SourceFingerprint(path="/videos/talk.mp4", size=123, mtime_ns=456),
        options=JobOptions(model="large-v3", input_language=None, output_language="en"),
        audio_duration=12.3456,
        language="es",
        language_probability=0.98765,
        task="translate",
        segments=[
            Segment(0.0, 2.5, "Hello"),
            Segment(2.5, 4.25, "World"),
        ],
        complete=True,
    )
    payload = json.loads(render_transcript(state))
    assert payload == {
        "source_file": "/videos/talk.mp4",
        "source_language": "es",
        "source_language_probability": 0.9877,
        "output_language": "en",
        "task": "translate",
        "model": "large-v3",
        "duration_seconds": 12.346,
        "segments": [
            {"id": 1, "start": 0.0, "end": 2.5, "text": "Hello"},
            {"id": 2, "start": 2.5, "end": 4.25, "text": "World"},
        ],
    }
