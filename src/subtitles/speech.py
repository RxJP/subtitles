"""Voice activity detection using the Silero VAD bundled with faster-whisper."""

from __future__ import annotations

from pathlib import Path

from .media import read_wav_float32, wav_duration

SAMPLE_RATE = 16000


def _merge_regions(regions: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Merge overlapping or touching speech regions, ignoring empty ones."""
    merged: list[tuple[float, float]] = []
    for start, end in sorted(regions):
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def detect_speech_regions(
    wav_path: Path,
    *,
    start: float = 0.0,
    end: float | None = None,
    threshold: float = 0.5,
    min_silence_ms: int = 2000,
    speech_pad_ms: int = 400,
) -> list[tuple[float, float]]:
    """Return absolute ``[start, end]`` speech regions in a 16 kHz mono WAV.

    Only the ``[start, end]`` slice is analyzed. The returned regions are
    clamped to that slice and sorted, with overlapping regions merged.
    """
    duration = wav_duration(wav_path)
    range_start = min(max(start, 0.0), duration)
    range_end = duration if end is None else min(max(end, range_start), duration)
    if range_end <= range_start:
        return []
    samples = read_wav_float32(wav_path, start=range_start, end=range_end)

    # Imported lazily so importing this module does not initialize the
    # Whisper/CTranslate2 stack and so the VAD dependency is only needed when
    # speech detection is actually enabled.
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    chunks = get_speech_timestamps(
        samples,
        VadOptions(
            threshold=threshold,
            min_silence_duration_ms=min_silence_ms,
            speech_pad_ms=speech_pad_ms,
        ),
        sampling_rate=SAMPLE_RATE,
    )
    regions = [
        (
            max(range_start, range_start + chunk["start"] / SAMPLE_RATE),
            min(range_end, range_start + chunk["end"] / SAMPLE_RATE),
        )
        for chunk in chunks
    ]
    return _merge_regions(regions)
