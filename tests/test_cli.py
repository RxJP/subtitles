"""CLI argument and exit-code tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from subtitles import cli
from subtitles.errors import SubtitleError
from subtitles.pipeline import PipelineResult
from subtitles.schema import CheckpointState, JobOptions, SourceFingerprint


def test_parser_defaults(tmp_path: Path) -> None:
    parser = cli.build_parser()
    args = parser.parse_args([str(tmp_path / "in.mp4"), str(tmp_path / "out.srt"), "-l", "en"])
    assert args.input == tmp_path / "in.mp4"
    assert args.output == tmp_path / "out.srt"
    assert args.output_language == "en"
    assert args.input_language is None
    assert args.model == "large-v3"
    assert args.device == "cuda"
    assert args.compute_type is None
    assert args.beam_size == 5
    assert args.vad is True
    assert args.vad_threshold == 0.5
    assert args.vad_min_silence_ms == 2000
    assert args.vad_speech_pad_ms == 400
    assert args.fresh is False


def test_vad_flags_parse(tmp_path: Path) -> None:
    parser = cli.build_parser()
    args = parser.parse_args(
        [
            str(tmp_path / "in.mp4"),
            str(tmp_path / "out.srt"),
            "-l",
            "en",
            "--no-vad",
            "--vad-threshold",
            "0.7",
            "--vad-min-silence-ms",
            "500",
            "--vad-speech-pad-ms",
            "100",
        ]
    )
    assert args.vad is False
    assert args.vad_threshold == 0.7
    assert args.vad_min_silence_ms == 500
    assert args.vad_speech_pad_ms == 100


@pytest.mark.parametrize(
    "extra_args",
    [
        ["--vad-threshold", "1.5"],
        ["--vad-min-silence-ms", "-1"],
        ["--vad-speech-pad-ms", "-1"],
    ],
)
def test_invalid_vad_options_exit_with_usage_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], extra_args: list[str]
) -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli.main([str(tmp_path / "in.mp4"), str(tmp_path / "out.srt"), "-l", "en", *extra_args])
    assert excinfo.value.code == 2
    assert "VAD" in capsys.readouterr().err


def test_vad_flags_are_forwarded_to_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    captured: dict[str, object] = {}

    def fake_run(config, *, pause, log):
        captured["config"] = config
        return SimpleNamespace(
            output_path=tmp_path / "out.srt",
            transcript_path=tmp_path / "out.transcript.json",
            paused=False,
            completed=True,
        )

    monkeypatch.setattr(cli, "run_pipeline", fake_run)
    code = cli.main(
        [
            str(tmp_path / "in.mp4"),
            str(tmp_path / "out.srt"),
            "-l",
            "en",
            "--no-vad",
            "--vad-threshold",
            "0.7",
            "--vad-min-silence-ms",
            "500",
            "--vad-speech-pad-ms",
            "100",
        ]
    )
    assert code == 0
    config = captured["config"]
    assert config.vad is False
    assert config.vad_threshold == 0.7
    assert config.vad_min_silence_ms == 500
    assert config.vad_speech_pad_ms == 100


def test_output_language_is_required(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli.main([str(tmp_path / "in.mp4"), str(tmp_path / "out.srt")])
    assert excinfo.value.code == 2
    assert "--output-language" in capsys.readouterr().err


@pytest.mark.parametrize(
    "extra_args",
    [
        ["-l", "auto"],
        ["-l", "en", "--input-language", "not-a-language"],
    ],
)
def test_invalid_languages_exit_with_usage_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], extra_args: list[str]
) -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli.main([str(tmp_path / "in.mp4"), str(tmp_path / "out.srt"), *extra_args])
    assert excinfo.value.code == 2
    assert "Unsupported" in capsys.readouterr().err


def test_unsupported_language_pair_exits_with_usage_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli.main(
            [
                str(tmp_path / "in.mp4"),
                str(tmp_path / "out.srt"),
                "-l",
                "de",
                "-i",
                "fr",
            ]
        )
    assert excinfo.value.code == 2
    assert "only translate into English" in capsys.readouterr().err


def test_pipeline_error_returns_exit_code_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fake_run(config, *, pause, log):
        raise SubtitleError("something failed")

    monkeypatch.setattr(cli, "run_pipeline", fake_run)
    code = cli.main([str(tmp_path / "in.mp4"), str(tmp_path / "out.srt"), "-l", "en"])
    assert code == 1
    assert "Error: something failed" in capsys.readouterr().err


def test_paused_result_prints_resume_instructions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fake_run(config, *, pause, log):
        state = CheckpointState(
            source=SourceFingerprint(path="/in.mp4", size=1, mtime_ns=1),
            options=JobOptions(output_language="en"),
            audio_duration=10.0,
            segments=[],
        )
        return PipelineResult(
            output_path=tmp_path / "out.srt",
            transcript_path=tmp_path / "out.transcript.json",
            work_dir=tmp_path / "out.srt.work",
            state=state,
            completed=False,
            paused=True,
            resumed=False,
        )

    monkeypatch.setattr(cli, "run_pipeline", fake_run)
    code = cli.main([str(tmp_path / "in.mp4"), str(tmp_path / "out.srt"), "-l", "en"])
    captured = capsys.readouterr()
    assert code == 130
    assert "Paused (no segments completed yet)" in captured.err
    assert "Rerun the same command to resume" in captured.err
    assert captured.out == ""


def test_success_prints_output_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fake_run(config, *, pause, log):
        state = CheckpointState(
            source=SourceFingerprint(path="/in.mp4", size=1, mtime_ns=1),
            options=JobOptions(output_language="en"),
            audio_duration=1.0,
            segments=[],
            complete=True,
        )
        return PipelineResult(
            output_path=tmp_path / "out.srt",
            transcript_path=tmp_path / "out.transcript.json",
            work_dir=tmp_path / "out.srt.work",
            state=state,
            completed=True,
            paused=False,
            resumed=False,
        )

    monkeypatch.setattr(cli, "run_pipeline", fake_run)
    code = cli.main([str(tmp_path / "in.mp4"), str(tmp_path / "out.srt"), "-l", "en"])
    captured = capsys.readouterr()
    assert code == 0
    assert str(tmp_path / "out.srt") in captured.out
    assert str(tmp_path / "out.transcript.json") in captured.out
