"""FastAPI application for the subtitle queue web interface."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from .. import __version__
from ..errors import ValidationError
from ..languages import SUPPORTED_LANGUAGES
from ..pipeline import PipelineConfig
from .language_names import LANGUAGE_NAMES
from .queue import (
    InvalidJobError,
    JobNotFoundError,
    JobQueue,
    build_config,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
MEDIA_SUFFIXES = {
    ".mp4",
    ".mkv",
    ".mov",
    ".webm",
    ".m4v",
    ".avi",
    ".mp3",
    ".wav",
    ".m4a",
    ".flac",
    ".ogg",
    ".opus",
    ".aac",
}


class JobSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    input_language: str = "auto"
    output_language: str = "en"
    model: str = "large-v3"
    device: Literal["cuda", "cpu", "auto"] = "cuda"
    compute_type: str | None = None
    beam_size: int = Field(default=5, ge=1, le=64)
    vad: bool = True
    vad_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    vad_min_silence_ms: int = Field(default=2000, ge=0, le=600_000)
    vad_speech_pad_ms: int = Field(default=400, ge=0, le=600_000)
    fresh: bool = False


class JobCreate(JobSettings):
    input_path: str = Field(min_length=1)
    output_path: str | None = None


class BatchEntry(BaseModel):
    input_path: str = Field(min_length=1)
    output_path: str | None = None
    input_language: str | None = None
    output_language: str | None = None


class BatchCreate(BaseModel):
    settings: JobSettings = Field(default_factory=JobSettings)
    entries: list[BatchEntry] = Field(min_length=1, max_length=200)


def _resolve_config(
    settings: JobSettings,
    *,
    input_path: str,
    output_path: str | None = None,
    input_language: str | None = None,
    output_language: str | None = None,
) -> PipelineConfig:
    return build_config(
        input_path=input_path,
        output_path=output_path,
        input_language=(
            input_language if input_language not in (None, "") else settings.input_language
        ),
        output_language=(
            output_language if output_language not in (None, "") else settings.output_language
        ),
        model=settings.model,
        device=settings.device,
        compute_type=settings.compute_type,
        beam_size=settings.beam_size,
        vad=settings.vad,
        vad_threshold=settings.vad_threshold,
        vad_min_silence_ms=settings.vad_min_silence_ms,
        vad_speech_pad_ms=settings.vad_speech_pad_ms,
        fresh=settings.fresh,
    )


def _suggested_inputs(directory: Path, limit: int = 8) -> list[dict[str, str]]:
    try:
        entries = sorted(directory.iterdir(), key=lambda path: path.name.lower())
    except OSError:
        return []
    found: list[dict[str, str]] = []
    for path in entries:
        if path.name.startswith(".") or not path.is_file():
            continue
        if path.suffix.lower() in MEDIA_SUFFIXES:
            found.append({"name": path.name, "path": str(path.resolve())})
            if len(found) >= limit:
                break
    return found


def _upload_dir() -> Path:
    return Path.cwd() / ".subtitles-web-uploads"


def _safe_upload_name(name: str) -> str:
    cleaned = Path(name.replace("\\", "/")).name.strip()
    if not cleaned or cleaned in {".", ".."}:
        raise HTTPException(status_code=422, detail="A valid filename is required.")
    return cleaned


def _unique_upload_path(directory: Path, filename: str) -> Path:
    candidate = directory / filename
    stem = candidate.stem
    suffix = candidate.suffix
    counter = 2
    while candidate.exists():
        candidate = directory / f"{stem}-{counter}{suffix}"
        counter += 1
    return candidate


def _preview_output(path: Path, max_blocks: int = 8) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(str(path))
    text = path.read_text(encoding="utf-8", errors="replace")
    blocks = [block.strip() for block in text.split("\n\n") if block.strip()]
    shown = blocks[:max_blocks]
    return {
        "excerpt": "\n\n".join(shown),
        "shown_blocks": len(shown),
        "total_blocks": len(blocks),
        "truncated": len(blocks) > max_blocks,
        "total_bytes": path.stat().st_size,
    }


def create_app(queue: JobQueue | None = None) -> FastAPI:
    """Create the FastAPI app. Pass a custom queue to inject a test runner."""
    job_queue = queue if queue is not None else JobQueue(start_worker=False)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.queue.start()
        try:
            yield
        finally:
            app.state.queue.shutdown()

    app = FastAPI(
        title="Subtitle queue",
        version=__version__,
        lifespan=lifespan,
    )
    app.state.queue = job_queue

    @app.exception_handler(JobNotFoundError)
    async def handle_not_found(_request, exc: JobNotFoundError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": "Job not found."})

    @app.exception_handler(InvalidJobError)
    async def handle_invalid_job(_request, exc: InvalidJobError) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.exception_handler(RequestValidationError)
    async def handle_request_validation(_request, exc: RequestValidationError) -> JSONResponse:
        messages: list[str] = []
        for error in exc.errors():
            location = ".".join(
                str(part) for part in error.get("loc", ()) if part not in {"body", "query"}
            )
            message = str(error.get("msg", "Invalid value"))
            messages.append(f"{location}: {message}" if location else message)
        return JSONResponse(
            status_code=422,
            content={"detail": "; ".join(messages) or "Invalid request."},
        )

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html", media_type="text/html")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "worker_alive": app.state.queue.is_worker_alive(),
        }

    @app.post("/api/uploads", status_code=201)
    async def upload_input(request: Request, filename: str = Query(min_length=1)) -> dict[str, str]:
        safe_name = _safe_upload_name(filename)
        directory = _upload_dir()
        directory.mkdir(parents=True, exist_ok=True)
        target = _unique_upload_path(directory, safe_name)
        temp = target.with_name(f".{target.name}.part")
        try:
            with temp.open("wb") as handle:
                async for chunk in request.stream():
                    if chunk:
                        handle.write(chunk)
            temp.replace(target)
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
        return {"path": str(target.resolve()), "name": safe_name}

    @app.get("/api/config")
    def get_config() -> dict[str, Any]:
        cwd = Path.cwd()
        return {
            "version": __version__,
            "cwd": str(cwd),
            "languages": [
                {"code": code, "name": LANGUAGE_NAMES.get(code, code.upper())}
                for code in SUPPORTED_LANGUAGES
            ],
            "models": ["large-v3", "medium", "small", "base", "tiny"],
            "defaults": JobSettings().model_dump(),
            "suggested_inputs": _suggested_inputs(cwd),
            "max_batch": 200,
        }

    @app.get("/api/events")
    async def job_events(request: Request) -> StreamingResponse:
        queue = app.state.queue

        async def stream() -> AsyncIterator[str]:
            yield "retry: 1500\n\n"
            last_version: int | None = None
            last_keepalive = time.monotonic()
            while not queue.stopping:
                if await request.is_disconnected():
                    break
                snapshot = queue.snapshot()
                version = int(snapshot["version"])
                if version != last_version:
                    last_version = version
                    payload = json.dumps(snapshot, separators=(",", ":"))
                    yield f"event: jobs\nid: {version}\ndata: {payload}\n\n"
                    last_keepalive = time.monotonic()
                    continue
                if time.monotonic() - last_keepalive >= 15.0:
                    yield ": keepalive\n\n"
                    last_keepalive = time.monotonic()
                    continue
                await asyncio.to_thread(queue.wait_for_change, version, 1.0)

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/api/jobs")
    def list_jobs() -> dict[str, Any]:
        return app.state.queue.snapshot()

    @app.post("/api/jobs", status_code=201)
    def add_job(payload: JobCreate) -> dict[str, Any]:
        try:
            config = _resolve_config(
                payload,
                input_path=payload.input_path,
                output_path=payload.output_path,
            )
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        try:
            return app.state.queue.add_job(config)
        except InvalidJobError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/jobs/batch")
    def add_batch(payload: BatchCreate) -> dict[str, Any]:
        valid: list[tuple[int, PipelineConfig]] = []
        errors: list[dict[str, Any]] = []
        for index, entry in enumerate(payload.entries):
            try:
                config = _resolve_config(
                    payload.settings,
                    input_path=entry.input_path,
                    output_path=entry.output_path,
                    input_language=entry.input_language,
                    output_language=entry.output_language,
                )
            except ValidationError as exc:
                errors.append(
                    {
                        "index": index,
                        "input_path": entry.input_path,
                        "error": str(exc),
                    }
                )
                continue
            valid.append((index, config))

        created, queue_errors = app.state.queue.add_jobs(valid)
        combined = sorted(errors + queue_errors, key=lambda item: item["index"])
        return {"created": created, "errors": combined}

    @app.post("/api/jobs/clear-history")
    def clear_history() -> dict[str, int]:
        return {"removed": app.state.queue.clear_history()}

    @app.delete("/api/jobs/{job_id}")
    def remove_job(job_id: str) -> dict[str, bool]:
        app.state.queue.remove_job(job_id)
        return {"ok": True}

    @app.post("/api/jobs/{job_id}/pause")
    def pause_job(job_id: str) -> dict[str, Any]:
        return app.state.queue.request_pause(job_id)

    @app.post("/api/jobs/{job_id}/resume")
    def resume_job(job_id: str) -> dict[str, Any]:
        return app.state.queue.resume_job(job_id)

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str) -> dict[str, Any]:
        return app.state.queue.cancel_job(job_id)

    @app.post("/api/jobs/{job_id}/retry")
    def retry_job(job_id: str) -> dict[str, Any]:
        return app.state.queue.retry_job(job_id)

    @app.get("/api/jobs/{job_id}/preview")
    def preview_job(job_id: str) -> dict[str, Any]:
        output_path, _transcript_path, job = app.state.queue.get_output_paths(job_id)
        try:
            preview = _preview_output(output_path)
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=404, detail="Subtitle file has not been written yet."
            ) from exc
        preview.update(
            {
                "job_id": job.id,
                "output_name": output_path.name,
                "input_name": job.config.input_path.name,
            }
        )
        return preview

    @app.get("/api/jobs/{job_id}/download/srt")
    def download_srt(job_id: str) -> FileResponse:
        output_path, _transcript_path, _job = app.state.queue.get_output_paths(job_id)
        if not output_path.is_file():
            raise HTTPException(status_code=404, detail="Subtitle file not found.")
        return FileResponse(
            output_path,
            media_type="application/x-subrip; charset=utf-8",
            filename=output_path.name,
        )

    @app.get("/api/jobs/{job_id}/download/transcript")
    def download_transcript(job_id: str) -> FileResponse:
        _output_path, transcript_path, _job = app.state.queue.get_output_paths(job_id)
        if not transcript_path.is_file():
            raise HTTPException(status_code=404, detail="Transcript file not found.")
        return FileResponse(
            transcript_path,
            media_type="application/json; charset=utf-8",
            filename=transcript_path.name,
        )

    return app


app = create_app()


def _working_directory(value: str) -> Path:
    path = Path(value).expanduser()
    try:
        resolved = path.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise argparse.ArgumentTypeError(f"working directory does not exist: {value}") from exc
    if not resolved.is_dir():
        raise argparse.ArgumentTypeError(f"not a directory: {value}")
    return resolved


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="subtitles-web",
        description="Serve the subtitle queue web interface from a working directory.",
    )
    parser.add_argument(
        "working_directory",
        metavar="WORKING_DIR",
        type=_working_directory,
        help=(
            "Required directory used as the server working directory for relative "
            "paths, suggested inputs, and file uploads."
        ),
    )
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind (default: 8000).")
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Restart the server automatically when Python files change.",
    )
    args = parser.parse_args(argv)

    try:
        os.chdir(args.working_directory)
    except OSError as exc:
        parser.error(f"cannot use working directory {args.working_directory}: {exc}")

    import uvicorn

    if args.reload:
        uvicorn.run(
            "subtitles.web.app:app",
            host=args.host,
            port=args.port,
            reload=True,
        )
    else:
        uvicorn.run(app, host=args.host, port=args.port)
