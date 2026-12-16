"""Audio extraction and inspection via FFmpeg."""

from __future__ import annotations

import os
import shutil
import subprocess
import wave
from pathlib import Path

from .errors import MediaError


def extract_audio(input_path: Path, wav_path: Path) -> None:
    """Extract the first audio stream as 16 kHz mono 16-bit PCM WAV.

    FFmpeg writes to a temporary file in the destination directory and the
    result is moved into place atomically, so an interrupted extraction never
    leaves a truncated ``audio.wav`` behind.
    """
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise MediaError(
            "ffmpeg was not found on PATH. Install FFmpeg (with ffprobe) and try again."
        )

    wav_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = wav_path.parent / f".{wav_path.name}.{os.getpid()}.tmp"
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-y",
        "-i",
        str(input_path),
        "-map",
        "0:a:0",
        "-vn",
        "-sn",
        "-dn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        "-f",
        "wav",
        str(temp_path),
    ]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "").strip()
            if len(detail) > 1200:
                detail = "..." + detail[-1200:]
            raise MediaError(
                f"Could not extract audio from '{input_path}' with FFmpeg"
                + (f": {detail}" if detail else ".")
            )
        if not temp_path.exists() or temp_path.stat().st_size == 0:
            raise MediaError(f"FFmpeg produced no audio for '{input_path}'.")
        temp_path.replace(wav_path)
    finally:
        temp_path.unlink(missing_ok=True)


def wav_duration(wav_path: Path) -> float:
    """Return the duration of a PCM WAV file in seconds."""
    try:
        with wave.open(str(wav_path), "rb") as wav_file:
            frames = wav_file.getnframes()
            rate = wav_file.getframerate()
    except (OSError, EOFError, wave.Error) as exc:
        raise MediaError(f"Could not read extracted audio '{wav_path}': {exc}") from exc
    if rate <= 0:
        raise MediaError(f"Extracted audio '{wav_path}' has an invalid sample rate.")
    return frames / rate
