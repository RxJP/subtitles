"""Resumable subtitle generation pipeline."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .checkpoint import (
    AUDIO_FILENAME,
    CHECKPOINT_FILENAME,
    atomic_write_text,
    checkpoint_mismatch_reason,
    clear_checkpoint_artifacts,
    default_transcript_path,
    default_work_dir,
    load_checkpoint,
    save_checkpoint,
)
from .cuda_libs import preload_cuda_libraries
from .errors import (
    CheckpointError,
    MediaError,
    ModelLoadError,
    SpeechDetectionError,
    SubtitleError,
    TranscriptionError,
    UnsupportedLanguageError,
    ValidationError,
)
from .languages import normalize_language, validate_language_pair
from .media import extract_audio, read_wav_float32, wav_duration
from .pause import NeverPause, PauseSignal
from .schema import CheckpointState, JobOptions, PipelineConfig, Segment, SourceFingerprint
from .speech import detect_speech_regions
from .srt import format_srt_timestamp, render_srt, render_transcript

LogFn = Callable[[str], None]
AudioExtractor = Callable[[Path, Path], None]
ModelFactory = Callable[[str, str, str], Any]
SpeechDetector = Callable[..., list[tuple[float, float]]]


@dataclass(frozen=True)
class PipelineResult:
    """Outcome of a pipeline run."""

    output_path: Path
    transcript_path: Path
    work_dir: Path
    state: CheckpointState
    completed: bool
    paused: bool
    resumed: bool


def _noop_log(message: str) -> None:
    return None


def _default_model_factory(model_name: str, device: str, compute_type: str) -> Any:
    if device != "cpu":
        preload_cuda_libraries()
    from faster_whisper import WhisperModel

    return WhisperModel(model_name, device=device, compute_type=compute_type)


def resolve_compute_type(device: str, compute_type: str | None) -> str:
    """Choose a sensible default compute type for the requested device."""
    if compute_type:
        return compute_type
    if device == "cuda":
        return "float16"
    if device == "cpu":
        return "int8"
    return "default"


def task_for_options(options: JobOptions) -> str:
    """Whisper task for a validated language pair."""
    if options.output_language == "en" and options.input_language != "en":
        return "translate"
    return "transcribe"


def validate_vad_options(
    vad_threshold: float,
    vad_min_silence_ms: int,
    vad_speech_pad_ms: int,
) -> None:
    """Validate VAD tuning values before any work starts."""
    if not 0.0 <= vad_threshold <= 1.0:
        raise ValidationError("VAD threshold must be between 0 and 1.")
    if vad_min_silence_ms < 0:
        raise ValidationError("VAD minimum silence duration must not be negative.")
    if vad_speech_pad_ms < 0:
        raise ValidationError("VAD speech padding must not be negative.")


def _validate_config(config: PipelineConfig) -> tuple[PipelineConfig, Path, Path, Path, JobOptions]:
    output_language = normalize_language(config.output_language, name="output language")
    assert output_language is not None
    input_language = normalize_language(
        config.input_language or "auto",
        allow_auto=True,
        name="input language",
    )
    validate_language_pair(input_language, output_language)

    if not config.model or not config.model.strip():
        raise ValidationError("Model name must not be empty.")
    if config.beam_size < 1:
        raise ValidationError("beam_size must be at least 1.")
    if config.device not in {"cuda", "cpu", "auto"}:
        raise ValidationError("device must be one of: cuda, cpu, auto.")
    validate_vad_options(
        config.vad_threshold,
        config.vad_min_silence_ms,
        config.vad_speech_pad_ms,
    )

    input_path = config.input_path.expanduser().resolve()
    if not input_path.exists():
        raise ValidationError(f"Input file does not exist: {config.input_path}")
    if not input_path.is_file():
        raise ValidationError(f"Input path is not a file: {config.input_path}")

    output_path = config.output_path.expanduser().resolve()
    if output_path.exists() and output_path.is_dir():
        raise ValidationError(f"SRT output path is a directory: {config.output_path}")

    transcript_source = config.transcript_path or default_transcript_path(output_path)
    transcript_path = transcript_source.expanduser().resolve()
    if transcript_path.exists() and transcript_path.is_dir():
        raise ValidationError(f"Transcript output path is a directory: {transcript_source}")

    if len({input_path, output_path, transcript_path}) != 3:
        raise ValidationError(
            "Input, SRT output, and transcript output paths must all be different."
        )

    work_source = config.work_dir or default_work_dir(output_path)
    work_dir = work_source.expanduser().resolve()
    if work_dir.exists() and not work_dir.is_dir():
        raise ValidationError(f"Work directory path is not a directory: {work_source}")

    reserved = {
        (work_dir / CHECKPOINT_FILENAME).resolve(),
        (work_dir / AUDIO_FILENAME).resolve(),
    }
    if input_path in reserved or output_path in reserved or transcript_path in reserved:
        raise ValidationError(
            "Input, SRT output, and transcript paths must not point at the checkpoint's "
            "internal files."
        )

    options = JobOptions(
        model=config.model.strip(),
        input_language=input_language,
        output_language=output_language,
        beam_size=config.beam_size,
        vad=config.vad,
        vad_threshold=config.vad_threshold,
        vad_min_silence_ms=config.vad_min_silence_ms,
        vad_speech_pad_ms=config.vad_speech_pad_ms,
    )
    normalized = PipelineConfig(
        input_path=input_path,
        output_path=output_path,
        output_language=output_language,
        input_language=input_language,
        model=options.model,
        device=config.device,
        compute_type=config.compute_type,
        beam_size=config.beam_size,
        vad=options.vad,
        vad_threshold=options.vad_threshold,
        vad_min_silence_ms=options.vad_min_silence_ms,
        vad_speech_pad_ms=options.vad_speech_pad_ms,
        work_dir=work_dir,
        transcript_path=transcript_path,
        fresh=config.fresh,
    )
    return normalized, input_path, output_path, transcript_path, options


def _format_model_error(model: str, device: str, compute_type: str, exc: BaseException) -> str:
    message = (
        f"Could not load Whisper model '{model}' on '{device}' with compute type "
        f"'{compute_type}': {exc}"
    )
    if device != "cpu":
        message += (
            "\nCheck that a CUDA GPU and driver are available. "
            "To run without a GPU, retry with: --device cpu --compute-type int8"
        )
    return message


def _progress_line(segment: Segment, duration: float) -> str:
    percent = 100.0 if duration <= 0 else min(100.0, segment.end / duration * 100.0)
    return (
        f"[{format_srt_timestamp(segment.start)} --> {format_srt_timestamp(segment.end)}] "
        f"{percent:5.1f}% | {segment.text}"
    )


def run_pipeline(
    config: PipelineConfig,
    *,
    pause: PauseSignal | None = None,
    log: LogFn | None = None,
    model_factory: ModelFactory | None = None,
    audio_extractor: AudioExtractor | None = None,
    speech_detector: SpeechDetector | None = None,
) -> PipelineResult:
    """Run (or resume) a subtitle job.

    The pipeline extracts and caches 16 kHz mono audio, optionally detects
    speech with Silero VAD, transcribes it in segments, and atomically
    checkpoints after every saved segment. A pause signal is honored between
    segments. Re-running with the same arguments resumes from the last saved
    segment.
    """
    pause = pause or NeverPause()
    log = log or _noop_log
    extractor = audio_extractor or extract_audio
    detector = speech_detector or detect_speech_regions

    normalized, input_path, output_path, transcript_path, options = _validate_config(config)
    work_dir = normalized.work_dir
    assert work_dir is not None
    audio_path = work_dir / AUDIO_FILENAME
    device = normalized.device
    compute_type = resolve_compute_type(device, normalized.compute_type)

    source = SourceFingerprint.from_path(input_path)

    # ------------------------------------------------------------------ restore
    state: CheckpointState | None = None
    resumed = False
    if normalized.fresh:
        clear_checkpoint_artifacts(work_dir)
    else:
        try:
            state = load_checkpoint(work_dir)
        except CheckpointError as exc:
            log(f"Warning: {exc} Starting a new job.")
            clear_checkpoint_artifacts(work_dir)
            state = None
        if state is not None:
            mismatch = checkpoint_mismatch_reason(state, source, options)
            if mismatch is not None:
                log(f"Saved checkpoint ignored because {mismatch}. Starting a new job.")
                clear_checkpoint_artifacts(work_dir)
                state = None
            else:
                resumed = True

    if state is not None and state.complete:
        log("Found a completed checkpoint; writing final outputs.")
        return _finalize(state, output_path, transcript_path, work_dir, resumed=True, log=log)

    # -------------------------------------------------------------------- audio
    if state is None:
        # No usable checkpoint: remove orphaned files from an interrupted start.
        clear_checkpoint_artifacts(work_dir)
        log(f"Extracting 16 kHz mono audio from '{input_path.name}'...")
        extractor(input_path, audio_path)
        duration = wav_duration(audio_path)
        state = CheckpointState(source=source, options=options, audio_duration=duration)
        save_checkpoint(state, work_dir)
        log(f"Audio ready: {duration:.2f}s.")
    else:
        audio_ok = False
        if audio_path.exists():
            try:
                cached_duration = wav_duration(audio_path)
                audio_ok = True
            except MediaError:
                log("Warning: cached audio is unreadable; extracting it again.")
        else:
            log("Cached audio is missing; extracting it again.")
        if not audio_ok:
            extractor(input_path, audio_path)
            cached_duration = wav_duration(audio_path)
            state.audio_duration = cached_duration
            save_checkpoint(state, work_dir)

        if state.segments:
            log(
                f"Resuming from checkpoint: {len(state.segments)} segment(s) saved, "
                f"continuing after {format_srt_timestamp(state.segments[-1].end)}."
            )
        else:
            log("Resuming saved job: audio is ready, no segments completed yet.")

    if pause.requested:
        save_checkpoint(state, work_dir)
        return PipelineResult(
            output_path=output_path,
            transcript_path=transcript_path,
            work_dir=work_dir,
            state=state,
            completed=False,
            paused=True,
            resumed=resumed,
        )

    # ------------------------------------------------------- already at the end
    resume_from = state.segments[-1].end if state.segments else 0.0
    if state.audio_duration <= 0 or resume_from >= state.audio_duration:
        state.complete = True
        save_checkpoint(state, work_dir)
        return _finalize(state, output_path, transcript_path, work_dir, resumed=resumed, log=log)

    # ---------------------------------------------------------- speech detection
    # Fresh runs let faster-whisper apply Silero VAD to the whole audio.
    # Resumes cannot use ``vad_filter`` together with ``clip_timestamps``, so
    # they transcribe only the remaining audio slice and let VAD filter that.
    vad_parameters: dict[str, Any] | None = None
    audio_input: Any = str(audio_path)
    audio_time_offset = 0.0
    if options.vad:
        vad_parameters = {
            "threshold": options.vad_threshold,
            "min_silence_duration_ms": options.vad_min_silence_ms,
            "speech_pad_ms": options.vad_speech_pad_ms,
        }
        if resume_from > 0:
            try:
                regions = detector(
                    audio_path,
                    start=resume_from,
                    end=state.audio_duration,
                    threshold=options.vad_threshold,
                    min_silence_ms=options.vad_min_silence_ms,
                    speech_pad_ms=options.vad_speech_pad_ms,
                )
            except SubtitleError:
                raise
            except Exception as exc:
                raise SpeechDetectionError(
                    f"Voice activity detection failed: {exc}\n"
                    "Completed segments are saved; rerun the same command to resume."
                ) from exc

            regions = sorted(
                (max(resume_from, float(start)), min(state.audio_duration, float(end)))
                for start, end in regions
            )
            regions = [(start, end) for start, end in regions if end > start]
            if not regions:
                log("No speech was detected after the last saved segment; finishing.")
                state.complete = True
                save_checkpoint(state, work_dir)
                return _finalize(
                    state, output_path, transcript_path, work_dir, resumed=resumed, log=log
                )

            speech_seconds = sum(end - start for start, end in regions)
            available = max(0.0, state.audio_duration - resume_from)
            log(
                f"Voice activity detection: {speech_seconds:.1f}s of speech kept, "
                f"{max(0.0, available - speech_seconds):.1f}s of silence skipped."
            )
            audio_input = read_wav_float32(audio_path, start=resume_from)
            audio_time_offset = resume_from

            if pause.requested:
                save_checkpoint(state, work_dir)
                return PipelineResult(
                    output_path=output_path,
                    transcript_path=transcript_path,
                    work_dir=work_dir,
                    state=state,
                    completed=False,
                    paused=True,
                    resumed=resumed,
                )

    # -------------------------------------------------------------------- model
    log(f"Loading Whisper model '{options.model}' on {device} ({compute_type})...")
    factory = model_factory or _default_model_factory
    try:
        model = factory(options.model, device, compute_type)
    except Exception as exc:
        raise ModelLoadError(_format_model_error(options.model, device, compute_type, exc)) from exc

    if pause.requested:
        save_checkpoint(state, work_dir)
        return PipelineResult(
            output_path=output_path,
            transcript_path=transcript_path,
            work_dir=work_dir,
            state=state,
            completed=False,
            paused=True,
            resumed=resumed,
        )

    # -------------------------------------------------------------- transcribe
    expected_task = task_for_options(options)
    language_arg = state.language if state.language is not None else options.input_language
    transcribe_kwargs: dict[str, Any] = {
        "language": language_arg,
        "task": expected_task,
        "beam_size": options.beam_size,
        "log_progress": False,
    }
    if options.vad:
        transcribe_kwargs["vad_filter"] = True
        transcribe_kwargs["vad_parameters"] = vad_parameters
    elif resume_from > 0:
        # Process only the audio after the last saved segment. faster-whisper
        # accepts flat [start, end, start, end, ...] clip boundaries.
        transcribe_kwargs["clip_timestamps"] = [resume_from, state.audio_duration]

    try:
        raw_segments, info = model.transcribe(audio_input, **transcribe_kwargs)
    except Exception as exc:
        raise TranscriptionError(
            f"Transcription could not start: {exc}\n"
            "Completed segments are saved; rerun the same command to resume."
        ) from exc

    if options.vad and resume_from == 0:
        duration_after_vad = getattr(info, "duration_after_vad", None)
        if duration_after_vad is not None:
            speech_seconds = max(0.0, min(float(duration_after_vad), state.audio_duration))
            log(
                f"Voice activity detection: {speech_seconds:.1f}s of speech kept, "
                f"{max(0.0, state.audio_duration - speech_seconds):.1f}s of silence skipped."
            )
            if speech_seconds <= 0:
                state.complete = True
                save_checkpoint(state, work_dir)
                return _finalize(
                    state, output_path, transcript_path, work_dir, resumed=resumed, log=log
                )

    detected_language = getattr(info, "language", None)
    language_probability = getattr(info, "language_probability", None)
    if not isinstance(detected_language, str) or not detected_language:
        raise TranscriptionError(
            "Transcription returned no language information. "
            "Completed segments are saved; rerun the same command to resume."
        )

    if (
        options.input_language is None
        and options.output_language != "en"
        and detected_language != options.output_language
    ):
        if not state.segments:
            # No usable progress was made; do not leave an unusable work
            # directory (audio + checkpoint) behind.
            clear_checkpoint_artifacts(work_dir)
        if detected_language == "en":
            guidance = "Rerun with --output-language en to transcribe the English audio."
        else:
            guidance = (
                "Rerun with --output-language en to translate into English, or with "
                f"--output-language {detected_language} to transcribe the original language."
            )
        raise UnsupportedLanguageError(
            f"The audio language was detected as '{detected_language}', but the requested "
            f"output language is '{options.output_language}'. Whisper can only transcribe "
            f"the spoken language or translate into English. {guidance}"
        )

    # Persist detected language/task before decoding begins, so a pause during
    # the first decoding window does not force language detection to run again.
    state.language = detected_language
    state.language_probability = (
        float(language_probability) if language_probability is not None else None
    )
    state.task = expected_task
    save_checkpoint(state, work_dir)

    if options.input_language is None and language_probability is not None:
        language_description = f"{detected_language} (detected, {language_probability * 100:.1f}%)"
    else:
        language_description = f"{detected_language} (specified)"
    if expected_task == "translate":
        mode_description = f"translate -> {options.output_language}"
    else:
        mode_description = f"transcribe ({options.output_language})"
    log(f"Language: {language_description}; task: {mode_description}.")
    if resume_from > 0:
        log(
            f"Processing audio from {format_srt_timestamp(resume_from)} "
            f"to {format_srt_timestamp(state.audio_duration)}."
        )

    if pause.requested:
        save_checkpoint(state, work_dir)
        return PipelineResult(
            output_path=output_path,
            transcript_path=transcript_path,
            work_dir=work_dir,
            state=state,
            completed=False,
            paused=True,
            resumed=resumed,
        )

    was_paused = False
    try:
        for raw_segment in raw_segments:
            if pause.requested:
                was_paused = True
                break

            text = " ".join(str(getattr(raw_segment, "text", "") or "").split())
            if not text:
                continue
            start = max(0.0, float(raw_segment.start) + audio_time_offset)
            end = max(start, float(raw_segment.end) + audio_time_offset)
            if resume_from > 0:
                # Decoding starts at resume_from (either via a sliced audio
                # array or ``clip_timestamps``); guard against sub-frame
                # rounding that would overlap older cues.
                start = max(start, resume_from)
                end = max(start, end)
            if start >= state.audio_duration:
                # Whisper can hallucinate extra cues past the end of the audio
                # when the file stops abruptly. They cannot be displayed.
                continue
            end = min(end, state.audio_duration)
            if end <= start:
                continue

            segment = Segment(start=round(start, 3), end=round(end, 3), text=text)
            state.segments.append(segment)
            try:
                save_checkpoint(state, work_dir)
            except BaseException:
                # Keep in-memory state consistent with the last durable checkpoint.
                state.segments.pop()
                raise
            log(_progress_line(segment, state.audio_duration))

            if pause.requested:
                was_paused = True
                break
    except KeyboardInterrupt:
        raise
    except SubtitleError:
        raise
    except Exception as exc:
        raise TranscriptionError(
            f"Transcription failed after {len(state.segments)} saved segment(s): {exc}\n"
            "Completed segments are saved; rerun the same command to resume."
        ) from exc

    if was_paused:
        save_checkpoint(state, work_dir)
        return PipelineResult(
            output_path=output_path,
            transcript_path=transcript_path,
            work_dir=work_dir,
            state=state,
            completed=False,
            paused=True,
            resumed=resumed,
        )

    state.complete = True
    save_checkpoint(state, work_dir)
    return _finalize(state, output_path, transcript_path, work_dir, resumed=resumed, log=log)


def _finalize(
    state: CheckpointState,
    output_path: Path,
    transcript_path: Path,
    work_dir: Path,
    *,
    resumed: bool,
    log: LogFn,
) -> PipelineResult:
    try:
        atomic_write_text(output_path, render_srt(state.segments))
        atomic_write_text(transcript_path, render_transcript(state))
    except OSError as exc:
        raise SubtitleError(
            f"Could not write output files: {exc}. "
            "The completed transcript is still saved; rerun the same command to retry."
        ) from exc

    clear_checkpoint_artifacts(work_dir)
    if not state.segments:
        log("Warning: No speech was detected; the SRT and transcript contain no segments.")
    log(f"Finished: {len(state.segments)} subtitle segment(s).")
    return PipelineResult(
        output_path=output_path,
        transcript_path=transcript_path,
        work_dir=work_dir,
        state=state,
        completed=True,
        paused=False,
        resumed=resumed,
    )
