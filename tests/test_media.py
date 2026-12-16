"""FFmpeg audio extraction tests (skipped when FFmpeg is unavailable)."""

from __future__ import annotations

import shutil
import subprocess
import wave
from pathlib import Path

import pytest

from subtitles.errors import MediaError
from subtitles.media import extract_audio, wav_duration

pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None,
    reason="ffmpeg is required for media integration tests",
)


def run_ffmpeg(*args: str) -> None:
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args],
        check=True,
        capture_output=True,
        text=True,
    )


def test_extract_audio_from_video(tmp_path: Path) -> None:
    video = tmp_path / "sample.mp4"
    # A tiny video with a 1-second stereo 44.1 kHz tone as its audio track.
    run_ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=64x64:r=5:d=1",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=44100:duration=1",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-c:a",
        "aac",
        "-ac",
        "2",
        "-shortest",
        str(video),
    )

    wav_path = tmp_path / "work" / "audio.wav"
    extract_audio(video, wav_path)

    with wave.open(str(wav_path), "rb") as wav_file:
        assert wav_file.getnchannels() == 1
        assert wav_file.getframerate() == 16000
        assert wav_file.getsampwidth() == 2
        assert wav_file.getnframes() == 16000
    assert wav_duration(wav_path) == pytest.approx(1.0, abs=0.05)
    assert list(wav_path.parent.glob("*.tmp")) == []


def test_extract_audio_without_audio_stream_reports_error(tmp_path: Path) -> None:
    video = tmp_path / "silent.mp4"
    run_ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=64x64:r=5:d=1",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        str(video),
    )
    wav_path = tmp_path / "audio.wav"
    with pytest.raises(MediaError, match="Could not extract audio"):
        extract_audio(video, wav_path)
    assert not wav_path.exists()


def test_extract_audio_missing_ffmpeg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    input_path = tmp_path / "input.mp4"
    input_path.write_bytes(b"data")
    monkeypatch.setattr(shutil, "which", lambda name: None)
    with pytest.raises(MediaError, match="ffmpeg was not found"):
        extract_audio(input_path, tmp_path / "audio.wav")


def test_wav_duration_rejects_invalid_file(tmp_path: Path) -> None:
    bad = tmp_path / "audio.wav"
    bad.write_text("not a wav file", encoding="utf-8")
    with pytest.raises(MediaError, match="Could not read extracted audio"):
        wav_duration(bad)
