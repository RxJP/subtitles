# subtitles

A simple, resumable subtitle generation pipeline in Python using
[`faster-whisper`](https://github.com/SYSTRAN/faster-whisper) with the
`large-v3` model on an NVIDIA GPU.

Given a video or audio file, the pipeline:

1. Extracts the first audio stream with FFmpeg to 16 kHz mono WAV.
2. Transcribes (or translates, when targeting English) with Whisper `large-v3`
   on CUDA in `float16` by default.
3. Atomically checkpoints after every finished subtitle segment.
4. Writes a final `.srt` subtitle file and a timed `.transcript.json` file.

Pressing `Ctrl+C` once requests a pause after the current segment. Re-running
the same command continues from the last saved segment without re-extracting
audio or redoing finished segments.

## Requirements

- Python 3.11+ and [`uv`](https://docs.astral.sh/uv/)
- FFmpeg available on `PATH`
- An NVIDIA GPU and working driver for GPU inference (a CPU fallback is also
  available)
- Disk space for the model cache (`large-v3` is about 3.1 GB) and the extracted
  audio (16 kHz mono WAV, about 115 MB per hour)

The project declares `nvidia-cublas-cu12` and `nvidia-cudnn-cu12` as
dependencies because CTranslate2 loads CUDA 12 cuBLAS/cuDNN libraries at
runtime. The pipeline preloads them automatically, so you do not need to set
`LD_LIBRARY_PATH`.

## Setup

```bash
uv sync
```

The first run downloads `Systran/faster-whisper-large-v3` into the Hugging Face
cache. No model download happens during setup or tests.

## Usage

```text
uv run subtitles INPUT OUTPUT_SRT --output-language LANG [options]
```

| Argument | Description |
| --- | --- |
| `INPUT` | Path to the input video or audio file. |
| `OUTPUT_SRT` | Path for the generated SRT file, e.g. `movie.srt`. |
| `-l`, `--output-language LANG` | Required. `en` to translate into English, or a Whisper language code matching the spoken language (e.g. `es`, `fr`, `ja`, `zh`). |
| `-i`, `--input-language LANG` | Optional spoken language code. Omit it (or pass `auto`) to detect the language automatically. |
| `-m`, `--model NAME` | faster-whisper model name or local CTranslate2 model directory. Default: `large-v3`. |
| `--device {cuda,cpu,auto}` | Inference device. Default: `cuda`. |
| `--compute-type TYPE` | CTranslate2 compute type. Default: `float16` on CUDA, `int8` on CPU, `default` for `auto`. |
| `--beam-size N` | Whisper beam size. Default: `5`. |
| `--transcript PATH` | Timed transcript JSON path. Default: next to the SRT as `*.transcript.json`. |
| `--work-dir DIR` | Directory for cached `audio.wav` and `checkpoint.json`. Default: `<OUTPUT_SRT>.work`. |
| `--fresh` | Ignore and delete any saved checkpoint for this job and start over. |

### Examples

```bash
# Video with Japanese speech -> auto-detect + translate to English
uv run subtitles sample.mp4 sample.en.srt --output-language en

# Same, with the input language stated explicitly (skips language detection)
uv run subtitles sample.mp4 sample.en.srt --input-language ja --output-language en

# Transcribe in the original language, auto-detecting whether it is Japanese
uv run subtitles sample.mp4 sample.ja.srt --output-language ja

# Audio file, explicit output locations
uv run subtitles interview.wav out/interview.srt \
  --input-language es --output-language en \
  --transcript out/interview.transcript.json \
  --work-dir out/.interview-work

# Run without a GPU
uv run subtitles sample.mp4 sample.en.srt --output-language en \
  --device cpu --compute-type int8
```

## Outputs

- **SRT file** at `OUTPUT_SRT`:

  ```srt
  1
  00:00:00,000 --> 00:00:13,000
  Hello everyone, it's been a long time since I came to Tokyo.

  2
  00:00:13,000 --> 00:00:20,000
  I came back to Tokyo with my friends.
  ```

- **Timed transcript** JSON at the `--transcript` path. For `sample.en.srt`, the
  default is `sample.en.transcript.json`:

  ```json
  {
    "source_file": "/abs/path/sample.mp4",
    "source_language": "ja",
    "source_language_probability": 0.989,
    "output_language": "en",
    "task": "translate",
    "model": "large-v3",
    "duration_seconds": 1299.215,
    "segments": [
      {
        "id": 1,
        "start": 0.0,
        "end": 13.0,
        "text": "Hello everyone, it's been a long time since I came to Tokyo."
      }
    ]
  }
  ```

  Timestamps are in seconds. The SRT and transcript are written atomically;
  work files (`checkpoint.json`, `audio.wav`) are removed after both succeed.

## Pause and resume

1. Start a job normally.
2. Press `Ctrl+C` once (or send `SIGTERM`). The process finishes the current
   decoding call, saves the last completed segment, prints where progress was
   saved, and exits with status `130`. A second `Ctrl+C` forces an immediate
   stop; segments already checkpointed remain safe.
3. Rerun the **same command**. The pipeline validates the saved job, reuses
   `audio.wav` and the saved segments, and continues from the end timestamp of
   the last saved segment using faster-whisper's `clip_timestamps`.

Details:

- Checkpointing happens after **every** saved segment. If the process crashes or
  is killed, at most the in-flight segment is lost.
- The detected source language and task are saved as soon as language detection
  finishes, so they are reused on resume.
- Progress lives in `<OUTPUT_SRT>.work/` (or `--work-dir`):
  - `audio.wav` — cached 16 kHz mono audio
  - `checkpoint.json` — source fingerprint, options, language, and segments
- A checkpoint is discarded and the job starts from the beginning (with a
  warning) if the input path, size, or modification time changed, or if the
  model, input language, output language, or beam size changed. Unreadable
  checkpoints are also discarded automatically.
- `--device` and `--compute-type` may be changed when resuming (for example,
  resume on CPU), since they do not change the intended output.
- Use `--fresh` to explicitly throw away a paused job and start over.
- After a successful run, the work directory is cleaned up. Rerunning a finished
  command starts a new job.

## Languages and translation

Whisper can transcribe in the spoken language and can translate **only into
English**. `--output-language` therefore behaves as follows:

| Input language | Output language | Behaviour |
| --- | --- | --- |
| `es` | `en` | Translate Spanish speech to English (`task="translate"`). |
| `en` | `en` | Transcribe English (`task="transcribe"`). |
| `es` | `es` | Transcribe Spanish (`task="transcribe"`). |
| omitted / `auto` | `en` | Auto-detect the spoken language, then translate to English. |
| omitted / `auto` | non-English | Auto-detect; succeed only if the detected language equals the output language. |
| `fr` | `de` | Rejected before any work with a clear error. |

Arbitrary non-English translation (for example French to German) would require
a separate machine-translation stage and is intentionally out of scope for this
Whisper-only pipeline.

## CLI exit codes

| Code | Meaning |
| --- | --- |
| `0` | Finished; SRT and transcript written. |
| `1` | Input, media, model, or transcription error. Progress up to the last saved segment is kept. |
| `2` | Invalid command-line arguments, unknown language code, or a language pair Whisper cannot handle (e.g. `--input-language fr --output-language de`). |
| `130` | Paused or interrupted. Rerun the same command to resume. |

When the input language is auto-detected and does not match a requested
non-English output language, that is discovered at runtime and reported as an
error with exit code `1`, along with the detected language and a suggested
command.

## Development

```bash
uv run pytest
uv run ruff check src tests
```

The test suite does not download a model: pipeline pause/resume/restart logic is
covered with a fake Whisper model, SRT/checkpoint/CLI formatting is tested
directly, and FFmpeg extraction is tested on a tiny generated video when
`ffmpeg` is available.

## Project layout

```text
src/subtitles/
  cli.py         argparse CLI, signals, exit codes, user messages
  pipeline.py    orchestration: audio, model, segment loop, pause, resume, finalize
  checkpoint.py  atomic writes, checkpoint load/save, work directory cleanup
  schema.py      Segment, JobOptions, CheckpointState, PipelineConfig
  media.py       FFmpeg audio extraction and WAV duration
  srt.py         SRT formatting and JSON transcript rendering
  languages.py   Whisper language-code validation and supported pairs
  pause.py       SIGINT/SIGTERM cooperative pause controller
  cuda_libs.py   preload pip-installed CUDA 12 cuBLAS/cuDNN for CTranslate2
  errors.py      user-facing exception types
tests/           unit and FFmpeg integration tests (no model download)
```
