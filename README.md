# subtitles

A simple, resumable subtitle generation pipeline in Python using
[`faster-whisper`](https://github.com/SYSTRAN/faster-whisper) with the
`large-v3` model on an NVIDIA GPU.

Given a video or audio file, the pipeline:

1. Extracts the first audio stream with FFmpeg to 16 kHz mono WAV.
2. Detects speech with Silero VAD and skips long silences (enabled by default).
3. Transcribes (or translates, when targeting English) with Whisper `large-v3`
   on CUDA in `float16` by default.
4. Atomically checkpoints after every finished subtitle segment.
5. Writes a final `.srt` subtitle file and a timed `.transcript.json` file.

Pressing `Ctrl+C` once requests a pause after the current segment. Re-running
the same command continues from the last saved segment without re-extracting
audio or redoing finished segments.

## Requirements

- Python 3.11+ with the standard `venv` and `pip` modules
- FFmpeg available on `PATH`
- An NVIDIA GPU and working driver for GPU inference (a CPU fallback is also
  available)
- Disk space for the model cache (`large-v3` is about 3.1 GB) and the extracted
  audio (16 kHz mono WAV, about 115 MB per hour)
- Optional: [`uv`](https://docs.astral.sh/uv/) if you prefer it as your
  environment and command runner

The project declares `nvidia-cublas-cu12` and `nvidia-cudnn-cu12` as
dependencies because CTranslate2 loads CUDA 12 cuBLAS/cuDNN libraries at
runtime. The pipeline preloads them automatically, so you do not need to set
`LD_LIBRARY_PATH`.

## Installation

### Python and venv (no uv required)

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
```

Use `python -m pip install .` instead of `-e .` if you do not want an editable
install. This installs the CLI (`subtitles`), the web server (`subtitles-web`),
and the module entry points `python -m subtitles` and
`python -m subtitles.web`.

If you prefer not to activate the environment, run the generated scripts from
`.venv/bin/` directly or use `.venv/bin/python -m ...`.

The first run downloads `Systran/faster-whisper-large-v3` into the Hugging Face
cache. No model download happens during setup or tests.

## CLI usage

```text
subtitles INPUT OUTPUT_SRT --output-language LANG [options]
# or: python -m subtitles INPUT OUTPUT_SRT --output-language LANG [options]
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
| `--vad`, `--no-vad` | Enable or disable Silero VAD speech detection. Default: enabled. |
| `--vad-threshold P` | Silero speech probability threshold from `0` to `1`. Default: `0.5`. |
| `--vad-min-silence-ms MS` | Silence duration that splits separate speech regions. Default: `2000`. |
| `--vad-speech-pad-ms MS` | Padding added before and after detected speech. Default: `400`. |
| `--transcript PATH` | Timed transcript JSON path. Default: next to the SRT as `*.transcript.json`. |
| `--work-dir DIR` | Directory for cached `audio.wav` and `checkpoint.json`. Default: `<OUTPUT_SRT>.work`. |
| `--fresh` | Ignore and delete any saved checkpoint for this job and start over. |

### Examples

```bash
# Video with Japanese speech -> auto-detect + translate to English
subtitles sample.mp4 sample.en.srt --output-language en

# Same, with the input language stated explicitly (skips language detection)
subtitles sample.mp4 sample.en.srt --input-language ja --output-language en

# Transcribe in the original language, auto-detecting whether it is Japanese
subtitles sample.mp4 sample.ja.srt --output-language ja

# Audio file, explicit output locations
subtitles interview.wav out/interview.srt \
  --input-language es --output-language en \
  --transcript out/interview.transcript.json \
  --work-dir out/.interview-work

# Run without a GPU
subtitles sample.mp4 sample.en.srt --output-language en \
  --device cpu --compute-type int8

# Keep background music/noise out of the transcript by raising the VAD threshold
subtitles lecture.mp4 lecture.srt --output-language en \
  --vad-threshold 0.6 --vad-min-silence-ms 1000

# Disable speech detection (for example, to let Whisper see the raw audio)
subtitles music.mp4 music.srt --output-language en --no-vad
```

## Web interface

A small local web queue can serve both the page and the subtitle backend. It
requires a working directory path argument:

```bash
subtitles-web /path/to/working/directory
# or: python -m subtitles.web /path/to/working/directory
# choose another address/port with: --host 0.0.0.0 --port 8080
# restart on Python file changes with: --reload
```

The server changes to `WORKING_DIR` on startup. Relative input/output paths in
the UI resolve from it, suggested media files are listed from it, and
file-picker uploads are stored in `<WORKING_DIR>/.subtitles-web-uploads/`. Then
open <http://127.0.0.1:8000>.

- **Single** accepts either a typed video/audio path or a file selected with the
  file picker. Selected files are uploaded to `.subtitles-web-uploads/` when the
  job is submitted. Leave the output path blank to derive `<input-stem>.srt`
  beside the input file (for example `abc.mp4` → `abc.srt`).
- **Batch** is an ordered list of rows. Each row has four fields: input path,
  output `.srt`, spoken language, and subtitle language. Output defaults to
  `<input-stem>.srt`, and rows can be added, removed, or reordered. Three batch
  checkboxes apply a shared value to every row: **Same output filename**
  (numbered `name-1.srt`, `name-2.srt`, …), **Same input language**, and
  **Same output language**. Valid rows are queued even if another row has an
  error.
- **Tuning** exposes the same model, device, compute type, beam size, and
  Silero VAD options as the CLI.
- The queue runs one job at a time and shows live progress and the latest saved
  subtitle line. Running jobs can be paused after the current segment, resumed
  from their checkpoint, or canceled; failed/canceled jobs can be retried.
- Live queue updates are pushed to the browser over Server-Sent Events at
  `GET /api/events`; `GET /api/jobs` returns the current snapshot. The browser
  reconnects automatically if the stream drops.
- Finished jobs can be previewed and their `.srt` and `.transcript.json` files
  downloaded. Finished, failed, and canceled cards can be cleared from the list.
- `GET /health` reports server health (`status`, `version`, `worker_alive`) for
  monitoring or reverse-proxy checks.

The queue itself lives in memory and resets when the server stops, but pause
checkpoints stay in each job's work directory: re-adding the same input and
output after a restart resumes from the saved segments. Paths are resolved on
the machine running the server, and the server has no authentication, so keep
it bound to `127.0.0.1` unless you trust everyone who can reach it.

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

## Speech detection (VAD)

The pipeline uses the Silero VAD model bundled with faster-whisper to find
speech and skip silence before Whisper runs. This avoids wasted decoding on
long pauses, reduces hallucinations in silent stretches, and keeps subtitle
timestamps aligned with the original audio.

- Speech detection is **enabled by default**. Use `--no-vad` to transcribe the
  raw audio exactly as before.
- `--vad-threshold` (default `0.5`) controls how confident Silero must be.
  Higher values reject more background noise; lower values catch quieter
  speech.
- `--vad-min-silence-ms` (default `2000`) is the shortest silence that splits
  two speech regions. Lower values produce more, shorter regions.
- `--vad-speech-pad-ms` (default `400`) keeps padding around each speech
  region so word onsets and endings are not clipped.
- On a fresh run, faster-whisper applies Silero VAD to the whole audio before
  decoding; final timestamps remain in the original file's time base.
- On resume, only the audio after the last saved segment is analyzed and
  filtered again, so completed work is never redone. If no speech remains, the
  job finishes immediately without loading Whisper.
- If the whole file contains no detected speech, the SRT and transcript are
  written with zero segments, a warning is printed, and the command exits `0`.

The first VAD call loads the small Silero ONNX model (a few megabytes, bundled
with faster-whisper) via `onnxruntime`; nothing extra is downloaded.

## Pause and resume

1. Start a job normally.
2. Press `Ctrl+C` once (or send `SIGTERM`). The process finishes the current
   decoding call, saves the last completed segment, prints where progress was
   saved, and exits with status `130`. A second `Ctrl+C` forces an immediate
   stop; segments already checkpointed remain safe.
3. Rerun the **same command**. The pipeline validates the saved job, reuses
   `audio.wav` and the saved segments, and continues from the end timestamp of
   the last saved segment. With VAD enabled (the default), only the remaining
   audio is decoded and filtered again; with `--no-vad`, faster-whisper's
   `clip_timestamps` limits decoding to the remaining audio.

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
  model, input language, output language, beam size, or any VAD option changed.
  Unreadable checkpoints are also discarded automatically.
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

## Using uv (optional)

If you have [`uv`](https://docs.astral.sh/uv/) installed, you can use it instead
of creating a virtual environment with `venv` and installing with `pip`.

Setup:

```bash
uv sync
```

CLI:

```bash
uv run subtitles sample.mp4 sample.en.srt --output-language en
# or: uv run python -m subtitles sample.mp4 sample.en.srt --output-language en
```

Web interface (the working directory argument is still required):

```bash
uv run subtitles-web /path/to/working/directory
# or: uv run python -m subtitles.web /path/to/working/directory
# choose another address/port with: uv run subtitles-web /path --host 0.0.0.0 --port 8080
```

Development checks:

```bash
uv run pytest
uv run ruff check src tests
uv run ruff format --check src tests
```

## Development

With the virtual environment from the installation section active:

```bash
python -m pip install -e .
python -m pip install pytest ruff httpx
python -m pytest
python -m ruff check src tests
python -m ruff format --check src tests
```

The test suite does not download a model: pipeline pause/resume/restart logic is
covered with a fake Whisper model, SRT/checkpoint/CLI formatting is tested
directly, and FFmpeg extraction is tested on a tiny generated video when
`ffmpeg` is available. VAD is tested with the bundled Silero model on a small
speech fixture and on generated silence, so no network access is required.
Web queue and API tests use an injected fake runner, so they also stay fast and
offline.

## Project layout

```text
src/subtitles/
  cli.py         argparse CLI, signals, exit codes, user messages
  pipeline.py    orchestration: audio, model, segment loop, pause, resume, finalize
  checkpoint.py  atomic writes, checkpoint load/save, work directory cleanup
  schema.py      Segment, JobOptions, CheckpointState, PipelineConfig
  media.py       FFmpeg audio extraction, WAV duration, float32 sample loading
  speech.py      Silero VAD speech-region detection
  srt.py         SRT formatting and JSON transcript rendering
  languages.py   Whisper language-code validation and supported pairs
  pause.py       SIGINT/SIGTERM cooperative pause controller
  cuda_libs.py   preload pip-installed CUDA 12 cuBLAS/cuDNN for CTranslate2
  errors.py      user-facing exception types
  web/
    app.py           FastAPI routes, validation models, static serving, CLI entry point
    __main__.py      allows ``python -m subtitles.web WORKING_DIR``
    queue.py         in-memory FIFO queue, worker thread, pause/cancel/retry
    language_names.py  display names for Whisper language codes
    static/          single-page interface (HTML, CSS, JS)
tests/           unit, API, and FFmpeg integration tests (no model download)
```
