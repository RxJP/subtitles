"""Silero VAD speech detection tests (no Whisper model required)."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest

from subtitles.errors import MediaError
from subtitles.media import read_wav_float32
from subtitles.speech import detect_speech_regions

pytest.importorskip("onnxruntime", reason="Silero VAD requires onnxruntime")

SPEECH_WAV = Path(__file__).parent / "data" / "speech.wav"
SAMPLE_RATE = 16000


def read_frames(path: Path) -> bytes:
    with wave.open(str(path), "rb") as wav_file:
        assert wav_file.getnchannels() == 1
        assert wav_file.getsampwidth() == 2
        assert wav_file.getframerate() == SAMPLE_RATE
        return wav_file.readframes(wav_file.getnframes())


def write_silence(path: Path, duration: float) -> None:
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(SAMPLE_RATE)
        wav_file.writeframes(b"\x00\x00" * int(SAMPLE_RATE * duration))


def write_speech_silence_speech(path: Path, silence_seconds: float = 20.0) -> None:
    speech = read_frames(SPEECH_WAV)
    silence = b"\x00\x00" * int(SAMPLE_RATE * silence_seconds)
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(SAMPLE_RATE)
        wav_file.writeframes(speech)
        wav_file.writeframes(silence)
        wav_file.writeframes(speech)


def test_read_wav_float32_normalizes_pcm(tmp_path: Path) -> None:
    samples = read_wav_float32(SPEECH_WAV)
    assert samples.ndim == 1
    assert samples.dtype == np.float32
    assert len(samples) == round(10.435 * SAMPLE_RATE)
    assert samples.min() >= -1.0
    assert samples.max() <= 1.0


def test_read_wav_float32_reads_requested_slice() -> None:
    full = read_wav_float32(SPEECH_WAV)
    sliced = read_wav_float32(SPEECH_WAV, start=2.0, end=4.0)
    assert len(sliced) == round(2.0 * SAMPLE_RATE)
    assert np.array_equal(sliced, full[2 * SAMPLE_RATE : 4 * SAMPLE_RATE])
    assert read_wav_float32(SPEECH_WAV, start=100.0).size == 0


def test_read_wav_float32_rejects_wrong_format(tmp_path: Path) -> None:
    stereo = tmp_path / "stereo.wav"
    with wave.open(str(stereo), "wb") as wav_file:
        wav_file.setnchannels(2)
        wav_file.setsampwidth(2)
        wav_file.setframerate(SAMPLE_RATE)
        wav_file.writeframes(b"\x00\x00" * 2 * SAMPLE_RATE)
    with pytest.raises(MediaError, match="not 16 kHz mono 16-bit PCM"):
        read_wav_float32(stereo)


def test_detects_speech_and_skips_long_silence(tmp_path: Path) -> None:
    combined = tmp_path / "combined.wav"
    write_speech_silence_speech(combined)

    regions = detect_speech_regions(combined)

    assert regions
    assert any(start <= 1.0 and end >= 9.0 for start, end in regions)
    assert any(start <= 31.0 and end >= 39.0 for start, end in regions)
    # No region may stretch through the middle of the 20-second silence.
    assert all(not (start < 28.0 and end > 13.0) for start, end in regions)
    kept = sum(end - start for start, end in regions)
    assert kept == pytest.approx(20.87, abs=2.0)


def test_detection_respects_requested_slice(tmp_path: Path) -> None:
    regions = detect_speech_regions(SPEECH_WAV, start=5.0, end=10.0)
    assert regions
    assert all(start >= 5.0 and end <= 10.0 for start, end in regions)
    assert regions[-1][1] <= 10.0


def test_silence_only_audio_has_no_speech(tmp_path: Path) -> None:
    silence = tmp_path / "silence.wav"
    write_silence(silence, duration=5.0)
    assert detect_speech_regions(silence) == []


def test_empty_slice_has_no_speech() -> None:
    assert detect_speech_regions(SPEECH_WAV, start=5.0, end=5.0) == []
