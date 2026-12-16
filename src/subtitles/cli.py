"""Command-line interface for subtitle generation."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from . import __version__
from .errors import SubtitleError, ValidationError
from .languages import normalize_language, validate_language_pair
from .pause import PauseController
from .pipeline import PipelineConfig, run_pipeline, validate_vad_options
from .srt import format_srt_timestamp


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="subtitles",
        description=(
            "Generate a timed JSON transcript and SRT subtitles from a video or "
            "audio file using faster-whisper (large-v3 by default) on the GPU."
        ),
        epilog=(
            "Pause and resume:\n"
            "  Press Ctrl+C once to pause after the current segment. Progress is\n"
            "  checkpointed continuously. Rerun the exact same command to continue\n"
            "  from the last saved segment.\n\n"
            "Translation:\n"
            "  Whisper transcribes in the spoken language and can translate only\n"
            "  into English. Use --output-language en to translate; for other\n"
            "  languages, --output-language must match the input language.\n\n"
            "Speech detection:\n"
            "  Silero VAD is enabled by default and skips long silences before\n"
            "  transcription. Use --no-vad to process the raw audio instead, or\n"
            "  tune --vad-threshold, --vad-min-silence-ms, and\n"
            "  --vad-speech-pad-ms."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("input", type=Path, help="Path to the input video or audio file.")
    parser.add_argument(
        "output",
        type=Path,
        metavar="OUTPUT_SRT",
        help="Path for the generated SRT file (for example, subtitles.srt).",
    )
    parser.add_argument(
        "-l",
        "--output-language",
        required=True,
        metavar="LANG",
        help=(
            "Language of the subtitles: 'en' to translate, or a Whisper language "
            "code matching the spoken language (for example es, fr, ja)."
        ),
    )
    parser.add_argument(
        "-i",
        "--input-language",
        default=None,
        metavar="LANG",
        help="Spoken language code (for example en, es, ja). Omit or use 'auto' to detect it.",
    )
    parser.add_argument(
        "-m",
        "--model",
        default="large-v3",
        help="faster-whisper model name or local CTranslate2 model path (default: large-v3).",
    )
    parser.add_argument(
        "--device",
        choices=("cuda", "cpu", "auto"),
        default="cuda",
        help="Inference device (default: cuda).",
    )
    parser.add_argument(
        "--compute-type",
        default=None,
        metavar="TYPE",
        help=(
            "CTranslate2 compute type. Defaults to float16 on CUDA, int8 on CPU, "
            "and default for auto."
        ),
    )
    parser.add_argument(
        "--beam-size",
        type=int,
        default=5,
        metavar="N",
        help="Whisper beam size (default: 5).",
    )
    parser.add_argument(
        "--vad",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Detect speech with Silero VAD and skip long silences (default: enabled). "
            "Use --no-vad to transcribe the raw audio."
        ),
    )
    parser.add_argument(
        "--vad-threshold",
        type=float,
        default=0.5,
        metavar="P",
        help="Silero VAD speech probability threshold, 0 to 1 (default: 0.5).",
    )
    parser.add_argument(
        "--vad-min-silence-ms",
        type=int,
        default=2000,
        metavar="MS",
        help="Silence duration that separates speech regions (default: 2000 ms).",
    )
    parser.add_argument(
        "--vad-speech-pad-ms",
        type=int,
        default=400,
        metavar="MS",
        help="Padding added around detected speech regions (default: 400 ms).",
    )
    parser.add_argument(
        "--transcript",
        type=Path,
        default=None,
        metavar="PATH",
        help="Timed transcript JSON path (default: next to the SRT as *.transcript.json).",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        metavar="DIR",
        help="Directory for cached audio and checkpoint state (default: <OUTPUT_SRT>.work).",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Ignore any saved checkpoint for this output and start from the beginning.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        # Validate language arguments early so mistakes fail before any work.
        output_language = normalize_language(args.output_language, name="output language")
        assert output_language is not None
        input_language = normalize_language(
            args.input_language or "auto",
            allow_auto=True,
            name="input language",
        )
        validate_language_pair(input_language, output_language)
        validate_vad_options(
            args.vad_threshold,
            args.vad_min_silence_ms,
            args.vad_speech_pad_ms,
        )
        config = PipelineConfig(
            input_path=args.input,
            output_path=args.output,
            output_language=output_language,
            input_language=input_language,
            model=args.model,
            device=args.device,
            compute_type=args.compute_type,
            beam_size=args.beam_size,
            vad=args.vad,
            vad_threshold=args.vad_threshold,
            vad_min_silence_ms=args.vad_min_silence_ms,
            vad_speech_pad_ms=args.vad_speech_pad_ms,
            work_dir=args.work_dir,
            transcript_path=args.transcript,
            fresh=args.fresh,
        )
    except ValidationError as exc:
        parser.error(str(exc))

    def log(message: str) -> None:
        print(message, file=sys.stderr, flush=True)

    controller = PauseController()
    with controller:
        try:
            result = run_pipeline(config, pause=controller, log=log)
        except KeyboardInterrupt:
            print(
                "\nInterrupted. Progress through the last completed segment is saved; "
                "rerun the same command to resume.",
                file=sys.stderr,
                flush=True,
            )
            return 130
        except SubtitleError as exc:
            print(f"Error: {exc}", file=sys.stderr, flush=True)
            return 1
        except OSError as exc:
            print(f"Error: I/O failure: {exc}", file=sys.stderr, flush=True)
            return 1

    if result.paused:
        count = len(result.state.segments)
        if count:
            last_end = format_srt_timestamp(result.state.segments[-1].end)
            progress = f"{count} segment(s) saved through {last_end}"
        else:
            progress = "no segments completed yet"
        print(
            f"Paused ({progress}). Progress is saved in '{result.work_dir}'. "
            "Rerun the same command to resume.",
            file=sys.stderr,
            flush=True,
        )
        return 130

    print(f"SRT written to: {result.output_path}")
    print(f"Transcript written to: {result.transcript_path}")
    return 0
