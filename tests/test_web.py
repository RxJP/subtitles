"""Tests for the in-memory subtitle queue and the FastAPI web interface."""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from subtitles.checkpoint import default_transcript_path
from subtitles.errors import TranscriptionError, ValidationError
from subtitles.schema import CheckpointState, JobOptions, Segment, SourceFingerprint
from subtitles.web.app import create_app, main
from subtitles.web.queue import (
    InvalidJobError,
    JobNotFoundError,
    JobQueue,
    build_config,
)

Runner = Callable[..., Any]


def wait_until(predicate: Callable[[], bool], timeout: float = 3.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    raise AssertionError("condition was not met before timeout")


def make_result(
    config: Any,
    *,
    segments: list[Segment] | None = None,
    completed: bool = True,
    paused: bool = False,
    audio_duration: float = 100.0,
):
    segments = segments if segments is not None else [Segment(0.0, 5.0, "hello")]
    state = CheckpointState(
        source=SourceFingerprint.from_path(config.input_path),
        options=JobOptions(
            model=config.model,
            input_language=config.input_language,
            output_language=config.output_language,
            beam_size=config.beam_size,
            vad=config.vad,
            vad_threshold=config.vad_threshold,
            vad_min_silence_ms=config.vad_min_silence_ms,
            vad_speech_pad_ms=config.vad_speech_pad_ms,
        ),
        audio_duration=audio_duration,
        language="en",
        task="transcribe",
        segments=segments,
        complete=completed,
    )
    return SimpleNamespace(
        output_path=config.output_path,
        transcript_path=default_transcript_path(config.output_path),
        work_dir=config.output_path.with_name(config.output_path.name + ".work"),
        state=state,
        completed=completed,
        paused=paused,
        resumed=False,
    )


def make_input(tmp_path: Path, name: str = "clip.mp4") -> Path:
    path = tmp_path / name
    path.write_bytes(b"not really a video")
    return path


def write_outputs(config: Any, text: str = "hello from test") -> None:
    config.output_path.parent.mkdir(parents=True, exist_ok=True)
    config.output_path.write_text(
        f"1\n00:00:00,000 --> 00:00:02,000\n{text}\n",
        encoding="utf-8",
    )
    transcript = default_transcript_path(config.output_path)
    transcript.write_text(
        json.dumps({"segments": [{"id": 1, "start": 0, "end": 2, "text": text}]}),
        encoding="utf-8",
    )


@contextmanager
def make_client(runner: Runner) -> Iterator[tuple[TestClient, JobQueue]]:
    queue = JobQueue(runner=runner)
    app = create_app(queue=queue)
    with TestClient(app) as client:
        yield client, queue


# ------------------------------------------------------------------ config


def test_build_config_derives_paths_and_validates(tmp_path: Path) -> None:
    source = make_input(tmp_path, "movie.mp4")
    config = build_config(input_path=str(source), output_language="en")
    assert config.input_path == source.resolve()
    assert config.output_path == (tmp_path / "movie.srt").resolve()
    assert config.input_language is None
    assert config.transcript_path is None
    assert config.work_dir is None

    custom = build_config(
        input_path=str(source),
        output_path=str(tmp_path / "out" / "custom.srt"),
        input_language="ja",
        output_language="en",
        model="small",
        device="cpu",
        compute_type="",
        beam_size=3,
    )
    assert custom.output_path == (tmp_path / "out" / "custom.srt").resolve()
    assert custom.input_language == "ja"
    assert custom.compute_type is None
    assert custom.model == "small"

    with pytest.raises(ValidationError, match="does not exist"):
        build_config(input_path=str(tmp_path / "missing.mp4"))
    with pytest.raises(ValidationError, match="Unsupported output language"):
        build_config(input_path=str(source), output_language="xx")
    with pytest.raises(ValidationError, match="translate into English"):
        build_config(input_path=str(source), input_language="fr", output_language="de")
    with pytest.raises(ValidationError, match="must be different"):
        build_config(input_path=str(source), output_path=str(source))
    with pytest.raises(ValidationError, match="directory"):
        build_config(input_path=str(source), output_path=str(tmp_path))
    with pytest.raises(ValidationError, match="Model name"):
        build_config(input_path=str(source), model="   ")
    with pytest.raises(ValidationError, match="beam_size"):
        build_config(input_path=str(source), beam_size=0)
    with pytest.raises(ValidationError, match="VAD threshold"):
        build_config(input_path=str(source), vad_threshold=1.5)


# ------------------------------------------------------------------- queue


def test_queue_runs_jobs_in_order_and_tracks_progress(tmp_path: Path) -> None:
    first = make_input(tmp_path, "first.mp4")
    second = make_input(tmp_path, "second.mp4")
    seen: list[str] = []

    def runner(config: Any, *, pause: Any, log: Any):
        seen.append(config.input_path.name)
        log("Audio ready: 100.00s.")
        log("[00:00:00,000 --> 00:00:05,000]   5.0% | hello there")
        return make_result(config)

    queue = JobQueue(runner=runner)
    try:
        job_one = queue.add_job(build_config(input_path=str(first)))
        job_two = queue.add_job(build_config(input_path=str(second)))
        wait_until(lambda: queue.snapshot()["counts"]["done"] == 2)

        snapshot = queue.snapshot()
        assert [job["id"] for job in snapshot["jobs"]] == [job_one["id"], job_two["id"]]
        assert [job["status"] for job in snapshot["jobs"]] == ["done", "done"]
        assert seen == ["first.mp4", "second.mp4"]
        finished = snapshot["jobs"][0]
        assert finished["progress"] == 100.0
        assert finished["segments"] == 1
        assert finished["audio_duration"] == 100.0
        assert finished["detected_language"] == "en"
        assert finished["result"]["output_path"].endswith("first.srt")
        assert any("hello there" in line for line in finished["logs"])
        assert snapshot["current_id"] is None
    finally:
        queue.shutdown()


def test_queue_pause_and_resume(tmp_path: Path) -> None:
    source = make_input(tmp_path)
    calls: list[int] = []
    started = threading.Event()

    def runner(config: Any, *, pause: Any, log: Any):
        calls.append(1)
        if len(calls) == 1:
            started.set()
            log("[00:00:00,000 --> 00:00:10,000]  10.0% | first line")
            while not pause.requested:
                time.sleep(0.005)
            return make_result(
                config,
                segments=[Segment(0, 10, "first line")],
                completed=False,
                paused=True,
            )
        return make_result(
            config,
            segments=[Segment(0, 10, "first line"), Segment(10, 16, "second line")],
        )

    queue = JobQueue(runner=runner)
    try:
        job = queue.add_job(build_config(input_path=str(source)))
        assert started.wait(2.0)
        paused_view = queue.request_pause(job["id"])
        assert paused_view["pause_requested"] is True
        wait_until(lambda: queue.get_job(job["id"])["status"] == "paused")
        paused = queue.get_job(job["id"])
        assert paused["segments"] == 1
        assert paused["progress"] == 10.0
        assert paused["pause_requested"] is False

        resumed = queue.resume_job(job["id"])
        assert resumed["status"] in {"queued", "running"}
        wait_until(lambda: queue.get_job(job["id"])["status"] == "done")
        done = queue.get_job(job["id"])
        assert done["segments"] == 2
        assert done["progress"] == 100.0
        assert any("Job resumed" in line for line in done["logs"])
        assert len(calls) == 2
    finally:
        queue.shutdown()


def test_queue_cancel_running_and_queued_jobs(tmp_path: Path) -> None:
    first = make_input(tmp_path, "first.mp4")
    second = make_input(tmp_path, "second.mp4")
    started = threading.Event()

    def runner(config: Any, *, pause: Any, log: Any):
        started.set()
        while not pause.requested:
            time.sleep(0.005)
        return make_result(
            config,
            segments=[Segment(0, 2, "partial")],
            completed=False,
            paused=True,
        )

    queue = JobQueue(runner=runner)
    try:
        running = queue.add_job(build_config(input_path=str(first)))
        assert started.wait(2.0)
        wait_until(lambda: queue.get_job(running["id"])["status"] == "running")
        waiting = queue.add_job(build_config(input_path=str(second)))

        canceled_waiting = queue.cancel_job(waiting["id"])
        assert canceled_waiting["status"] == "canceled"

        stopping = queue.cancel_job(running["id"])
        assert stopping["cancel_requested"] is True
        wait_until(lambda: queue.get_job(running["id"])["status"] == "canceled")
        assert queue.get_job(running["id"])["cancel_requested"] is True
        assert queue.get_job(running["id"])["segments"] == 1
    finally:
        queue.shutdown()


def test_queue_retry_after_failure(tmp_path: Path) -> None:
    source = make_input(tmp_path)
    calls: list[int] = []

    def runner(config: Any, *, pause: Any, log: Any):
        calls.append(1)
        if len(calls) == 1:
            raise TranscriptionError("model took a nap")
        log("Finished: 1 subtitle segment(s).")
        return make_result(config)

    queue = JobQueue(runner=runner)
    try:
        job = queue.add_job(build_config(input_path=str(source)))
        wait_until(lambda: queue.get_job(job["id"])["status"] == "failed")
        failed = queue.get_job(job["id"])
        assert "model took a nap" in failed["error"]

        retried = queue.retry_job(job["id"])
        assert retried["status"] in {"queued", "running"}
        wait_until(lambda: queue.get_job(job["id"])["status"] == "done")
        assert queue.get_job(job["id"])["error"] is None
        assert len(calls) == 2
    finally:
        queue.shutdown()


def test_queue_rejects_duplicate_active_output_and_remove_running(tmp_path: Path) -> None:
    source = make_input(tmp_path)
    release = threading.Event()
    started = threading.Event()

    def runner(config: Any, *, pause: Any, log: Any):
        started.set()
        while not release.is_set() and not pause.requested:
            time.sleep(0.005)
        if pause.requested:
            return make_result(config, completed=False, paused=True)
        return make_result(config)

    queue = JobQueue(runner=runner)
    try:
        config = build_config(input_path=str(source))
        job = queue.add_job(config)
        assert started.wait(2.0)
        wait_until(lambda: queue.get_job(job["id"])["status"] == "running")

        with pytest.raises(InvalidJobError, match="already queued or running"):
            queue.add_job(config)
        with pytest.raises(InvalidJobError, match="Pause or cancel"):
            queue.remove_job(job["id"])
        with pytest.raises(InvalidJobError, match="Only a paused job"):
            queue.resume_job(job["id"])
        with pytest.raises(InvalidJobError, match="Only failed or canceled"):
            queue.retry_job(job["id"])
        with pytest.raises(JobNotFoundError):
            queue.get_job("missing")

        release.set()
        wait_until(lambda: queue.get_job(job["id"])["status"] == "done")
        queue.remove_job(job["id"])
        assert queue.snapshot()["jobs"] == []
    finally:
        release.set()
        queue.shutdown()


def test_queue_clear_history(tmp_path: Path) -> None:
    source = make_input(tmp_path)

    def runner(config: Any, *, pause: Any, log: Any):
        return make_result(config)

    queue = JobQueue(runner=runner)
    try:
        job = queue.add_job(build_config(input_path=str(source)))
        wait_until(lambda: queue.get_job(job["id"])["status"] == "done")
        assert queue.clear_history() == 1
        assert queue.snapshot()["jobs"] == []
        assert queue.clear_history() == 0
    finally:
        queue.shutdown()


# --------------------------------------------------------------------- API


def test_web_index_and_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    make_input(tmp_path, "sample-media.mp4")
    monkeypatch.chdir(tmp_path)

    def runner(config: Any, *, pause: Any, log: Any):
        return make_result(config)

    with make_client(runner) as (client, _queue):
        index = client.get("/")
        assert index.status_code == 200
        assert "Subtitle Queue" in index.text
        assert "/static/app.js" in index.text
        assert 'id="inputFile"' in index.text
        assert 'id="batchRows"' in index.text
        assert 'id="globalOutputEnabled"' in index.text
        assert 'id="globalInputLangEnabled"' in index.text
        assert 'id="globalOutputLangEnabled"' in index.text
        assert "batchInput" not in index.text
        assert client.get("/static/styles.css").status_code == 200
        assert client.get("/static/app.js").status_code == 200
        script = client.get("/static/app.js").text
        assert "/health" in script
        assert "/api/uploads" in script
        assert "/api/events" in script
        assert "EventSource" in script
        assert "pollTimer" not in script
        assert "setInterval" not in script

        config = client.get("/api/config")
        assert config.status_code == 200
        payload = config.json()
        assert payload["cwd"] == str(tmp_path)
        assert {"code": "en", "name": "English"} in payload["languages"]
        assert payload["defaults"]["model"] == "large-v3"
        assert payload["defaults"]["output_language"] == "en"
        assert payload["suggested_inputs"][0]["name"] == "sample-media.mp4"

        jobs = client.get("/api/jobs").json()
        assert jobs["jobs"] == []
        assert jobs["counts"]["active"] == 0
        assert jobs["worker_alive"] is True
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"
        assert health.json()["worker_alive"] is True


def test_web_events_streams_queue_snapshots(tmp_path: Path) -> None:
    source = make_input(tmp_path, "event-source.mp4")
    started = threading.Event()
    release = threading.Event()

    def runner(config: Any, *, pause: Any, log: Any):
        log("Audio ready: 5.00s.")
        started.set()
        while not release.is_set() and not pause.requested:
            time.sleep(0.005)
        return make_result(config)

    def read_event(lines: Iterator[str]) -> tuple[str, str, dict[str, Any]]:
        event_name = ""
        event_id = ""
        data = ""
        for line in lines:
            if line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.startswith("id:"):
                event_id = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data = line.split(":", 1)[1].strip()
            elif line == "" and data:
                return event_name, event_id, json.loads(data)
        raise AssertionError("event stream ended unexpectedly")

    def wait_for_status(lines: Iterator[str], status: str) -> dict[str, Any]:
        for _ in range(20):
            _name, _event_id, snapshot = read_event(lines)
            if any(job["status"] == status for job in snapshot["jobs"]):
                return snapshot
        raise AssertionError(f"did not observe {status!r} snapshot")

    with (
        make_client(runner) as (client, queue),
        client.stream("GET", "/api/events") as response,
    ):
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        assert response.headers["cache-control"] == "no-cache"
        lines = response.iter_lines()
        assert next(lines) == "retry: 1500"
        assert next(lines) == ""

        name, _event_id, initial = read_event(lines)
        assert name == "jobs"
        assert initial["jobs"] == []
        assert initial["worker_alive"] is True

        job = queue.add_job(build_config(input_path=str(source)))
        assert started.wait(2.0)
        running = wait_for_status(lines, "running")
        assert running["jobs"][0]["id"] == job["id"]
        assert running["current_id"] == job["id"]

        release.set()
        done = wait_for_status(lines, "done")
        assert done["jobs"][0]["segments"] == 1
        assert done["current_id"] is None
        assert done["version"] > initial["version"]


def test_web_upload_endpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)

    def runner(config: Any, *, pause: Any, log: Any):
        return make_result(config)

    with make_client(runner) as (client, _queue):
        first = client.post("/api/uploads?filename=clip.mp4", content=b"video-bytes")
        assert first.status_code == 201
        first_payload = first.json()
        uploaded = Path(first_payload["path"])
        assert first_payload["name"] == "clip.mp4"
        assert uploaded.is_file()
        assert uploaded.read_bytes() == b"video-bytes"
        assert uploaded.parent == (tmp_path / ".subtitles-web-uploads").resolve()

        second = client.post("/api/uploads?filename=clip.mp4", content=b"other")
        assert second.status_code == 201
        assert Path(second.json()["path"]).name == "clip-2.mp4"

        # An uploaded file can be queued directly by the returned path.
        created = client.post("/api/jobs", json={"input_path": first_payload["path"]})
        assert created.status_code == 201
        assert created.json()["input_name"] == "clip.mp4"

        bad = client.post("/api/uploads?filename=..", content=b"x")
        assert bad.status_code == 422


def test_web_single_job_preview_download_and_clear(tmp_path: Path) -> None:
    source = make_input(tmp_path, "clip-input.mp4")

    def runner(config: Any, *, pause: Any, log: Any):
        log("[00:00:00,000 --> 00:00:02,000]   2.0% | hello from test")
        write_outputs(config, "hello from test")
        log("Finished: 1 subtitle segment(s).")
        return make_result(config, segments=[Segment(0, 2, "hello from test")])

    with make_client(runner) as (client, _queue):
        response = client.post(
            "/api/jobs",
            json={
                "input_path": str(source),
                "output_language": "en",
                "input_language": "auto",
                "device": "cpu",
                "compute_type": "int8",
                "beam_size": 3,
                "vad": False,
                "vad_threshold": 0.5,
                "vad_min_silence_ms": 1000,
                "vad_speech_pad_ms": 200,
            },
        )
        assert response.status_code == 201
        job = response.json()
        assert job["input_name"] == "clip-input.mp4"
        assert job["output_path"] == str((tmp_path / "clip-input.srt").resolve())
        assert job["model"] == "large-v3"

        wait_until(lambda: client.get("/api/jobs").json()["counts"]["done"] == 1)
        finished = client.get("/api/jobs").json()["jobs"][0]
        assert finished["status"] == "done"
        assert finished["output_exists"] is True
        assert finished["beam_size"] == 3
        assert finished["vad"] is False
        assert finished["device"] == "cpu"
        assert finished["compute_type"] == "int8"

        preview = client.get(f"/api/jobs/{job['id']}/preview")
        assert preview.status_code == 200
        preview_data = preview.json()
        assert preview_data["total_blocks"] == 1
        assert "hello from test" in preview_data["excerpt"]
        assert preview_data["output_name"] == "clip-input.srt"

        srt = client.get(f"/api/jobs/{job['id']}/download/srt")
        assert srt.status_code == 200
        assert "hello from test" in srt.text
        assert "clip-input.srt" in srt.headers["content-disposition"]

        transcript = client.get(f"/api/jobs/{job['id']}/download/transcript")
        assert transcript.status_code == 200
        assert transcript.json()["segments"][0]["text"] == "hello from test"

        cleared = client.post("/api/jobs/clear-history")
        assert cleared.json() == {"removed": 1}
        assert client.get("/api/jobs").json()["jobs"] == []


def test_web_validation_errors(tmp_path: Path) -> None:
    source = make_input(tmp_path, "movie.mp4")
    release = threading.Event()

    def runner(config: Any, *, pause: Any, log: Any):
        while not release.is_set() and not pause.requested:
            time.sleep(0.005)
        if pause.requested:
            return make_result(config, completed=False, paused=True)
        return make_result(config)

    with make_client(runner) as (client, _queue):
        missing = client.post("/api/jobs", json={"input_path": str(tmp_path / "nope.mp4")})
        assert missing.status_code == 422
        assert "does not exist" in missing.json()["detail"]

        bad_pair = client.post(
            "/api/jobs",
            json={
                "input_path": str(source),
                "input_language": "fr",
                "output_language": "de",
            },
        )
        assert bad_pair.status_code == 422
        assert "translate into English" in bad_pair.json()["detail"]

        bad_device = client.post(
            "/api/jobs",
            json={"input_path": str(source), "device": "toaster"},
        )
        assert bad_device.status_code == 422
        assert "device" in bad_device.json()["detail"]

        bad_threshold = client.post(
            "/api/jobs",
            json={"input_path": str(source), "vad_threshold": 5},
        )
        assert bad_threshold.status_code == 422
        assert "less than or equal to 1" in bad_threshold.json()["detail"]

        first = client.post("/api/jobs", json={"input_path": str(source)})
        assert first.status_code == 201
        wait_until(lambda: client.get("/api/jobs").json()["counts"]["running"] == 1)
        duplicate = client.post("/api/jobs", json={"input_path": str(source)})
        assert duplicate.status_code == 409
        assert "already queued or running" in duplicate.json()["detail"]

        assert client.delete(f"/api/jobs/{first.json()['id']}").status_code == 409
        assert client.post("/api/jobs/unknown/pause").status_code == 404
        assert client.post("/api/jobs/unknown/cancel").status_code == 404

        batch = client.post("/api/jobs/batch", json={"entries": []})
        assert batch.status_code == 422
        release.set()


def test_web_batch_adds_valid_entries_and_reports_errors(tmp_path: Path) -> None:
    one = make_input(tmp_path, "one.mp4")
    two = make_input(tmp_path, "two.mkv")
    seen: list[dict[str, Any]] = []

    def runner(config: Any, *, pause: Any, log: Any):
        seen.append(
            {
                "input": config.input_path.name,
                "output": config.output_path.name,
                "input_language": config.input_language,
                "output_language": config.output_language,
            }
        )
        write_outputs(config)
        return make_result(config)

    with make_client(runner) as (client, _queue):
        response = client.post(
            "/api/jobs/batch",
            json={
                "settings": {
                    "input_language": "ja",
                    "output_language": "en",
                    "device": "cpu",
                },
                "entries": [
                    {"input_path": str(one)},
                    {"input_path": str(tmp_path / "missing.mp4")},
                    {
                        "input_path": str(two),
                        "output_path": str(tmp_path / "custom.srt"),
                        "input_language": "fr",
                        "output_language": "fr",
                    },
                ],
            },
        )
        assert response.status_code == 200
        payload = response.json()
        assert len(payload["created"]) == 2
        assert len(payload["errors"]) == 1
        assert payload["errors"][0]["index"] == 1
        assert "does not exist" in payload["errors"][0]["error"]

        wait_until(lambda: len(seen) == 2)
        assert payload["created"][0]["output_path"].endswith("one.srt")
        assert payload["created"][0]["input_language"] == "ja"
        assert payload["created"][0]["device"] == "cpu"
        assert payload["created"][1]["output_path"] == str((tmp_path / "custom.srt").resolve())
        assert payload["created"][1]["input_language"] == "fr"
        assert payload["created"][1]["output_language"] == "fr"

        # Batch duplicate within the same request is reported, not queued.
        release = threading.Event()
        source = make_input(tmp_path, "slow.mp4")

        def slow_runner(config: Any, *, pause: Any, log: Any):
            while not release.is_set() and not pause.requested:
                time.sleep(0.005)
            if pause.requested:
                return make_result(config, completed=False, paused=True)
            return make_result(config)

        with make_client(slow_runner) as (slow_client, _slow_queue):
            first_created = slow_client.post(
                "/api/jobs/batch",
                json={"entries": [{"input_path": str(source)}, {"input_path": str(source)}]},
            ).json()
            assert len(first_created["created"]) == 1
            assert len(first_created["errors"]) == 1
            assert first_created["errors"][0]["index"] == 1
            slow_client.post(f"/api/jobs/{first_created['created'][0]['id']}/cancel", json={})
            wait_until(lambda: slow_client.get("/api/jobs").json()["counts"]["canceled"] == 1)
            release.set()


def test_web_job_actions_pause_resume_cancel_retry_and_delete(tmp_path: Path) -> None:
    source = make_input(tmp_path, "episode.mp4")
    calls: list[int] = []
    started = threading.Event()

    def runner(config: Any, *, pause: Any, log: Any):
        calls.append(1)
        if len(calls) == 1:
            started.set()
            while not pause.requested:
                time.sleep(0.005)
            return make_result(
                config,
                segments=[Segment(0, 4, "partial")],
                completed=False,
                paused=True,
            )
        if len(calls) == 2:
            raise TranscriptionError("second attempt failed")
        write_outputs(config)
        return make_result(config)

    with make_client(runner) as (client, _queue):
        job = client.post("/api/jobs", json={"input_path": str(source)}).json()
        assert started.wait(2.0)
        wait_until(lambda: client.get("/api/jobs").json()["counts"]["running"] == 1)

        paused = client.post(f"/api/jobs/{job['id']}/pause")
        assert paused.status_code == 200
        assert paused.json()["pause_requested"] is True
        wait_until(lambda: client.get("/api/jobs").json()["counts"]["paused"] == 1)

        resumed = client.post(f"/api/jobs/{job['id']}/resume")
        assert resumed.status_code == 200
        wait_until(lambda: client.get("/api/jobs").json()["counts"]["failed"] == 1)
        assert "second attempt failed" in client.get("/api/jobs").json()["jobs"][0]["error"]

        retried = client.post(f"/api/jobs/{job['id']}/retry")
        assert retried.status_code == 200
        wait_until(lambda: client.get("/api/jobs").json()["counts"]["done"] == 1)
        assert client.get(f"/api/jobs/{job['id']}/preview").status_code == 200

        # Cancel a finished job is not allowed, but removal is.
        assert client.post(f"/api/jobs/{job['id']}/cancel").status_code == 409
        assert client.delete(f"/api/jobs/{job['id']}").status_code == 200
        assert client.get("/api/jobs").json()["jobs"] == []


def test_web_main_requires_and_validates_working_directory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as missing_arg:
        main([])
    assert missing_arg.value.code == 2
    assert "WORKING_DIR" in capsys.readouterr().err

    missing_dir = tmp_path / "missing"
    with pytest.raises(SystemExit) as missing_dir_error:
        main([str(missing_dir)])
    assert missing_dir_error.value.code == 2
    assert "working directory does not exist" in capsys.readouterr().err.lower()

    file_path = make_input(tmp_path, "not-a-directory.mp4")
    with pytest.raises(SystemExit) as not_dir_error:
        main([str(file_path)])
    assert not_dir_error.value.code == 2
    assert "not a directory" in capsys.readouterr().err.lower()


def test_web_main_changes_to_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "workspace"
    target.mkdir()
    calls: list[tuple[Any, dict[str, Any], Path]] = []

    def fake_run(application: Any, **kwargs: Any) -> None:
        calls.append((application, kwargs, Path.cwd()))

    monkeypatch.setattr("uvicorn.run", fake_run)
    original_cwd = Path.cwd()
    try:
        main([str(target), "--host", "0.0.0.0", "--port", "9100"])
    finally:
        os.chdir(original_cwd)

    assert len(calls) == 1
    application, kwargs, cwd = calls[0]
    assert cwd == target.resolve()
    assert kwargs == {"host": "0.0.0.0", "port": 9100}
    assert getattr(application, "title", None) == "Subtitle queue"

    calls.clear()
    try:
        main([str(target), "--reload"])
    finally:
        os.chdir(original_cwd)

    assert len(calls) == 1
    application_name, kwargs, cwd = calls[0]
    assert cwd == target.resolve()
    assert application_name == "subtitles.web.app:app"
    assert kwargs == {"host": "127.0.0.1", "port": 8000, "reload": True}


def test_web_cancel_paused_and_queued_jobs(tmp_path: Path) -> None:
    first = make_input(tmp_path, "first.mp4")
    second = make_input(tmp_path, "second.mp4")
    started = threading.Event()

    def runner(config: Any, *, pause: Any, log: Any):
        started.set()
        while not pause.requested:
            time.sleep(0.005)
        return make_result(config, completed=False, paused=True)

    with make_client(runner) as (client, _queue):
        running = client.post("/api/jobs", json={"input_path": str(first)}).json()
        assert started.wait(2.0)
        wait_until(lambda: client.get("/api/jobs").json()["counts"]["running"] == 1)
        queued = client.post("/api/jobs", json={"input_path": str(second)}).json()

        canceled_queued = client.post(f"/api/jobs/{queued['id']}/cancel")
        assert canceled_queued.status_code == 200
        assert canceled_queued.json()["status"] == "canceled"

        client.post(f"/api/jobs/{running['id']}/pause")
        wait_until(lambda: client.get("/api/jobs").json()["counts"]["paused"] == 1)
        canceled_paused = client.post(f"/api/jobs/{running['id']}/cancel")
        assert canceled_paused.status_code == 200
        assert canceled_paused.json()["status"] == "canceled"
        # Worker is now idle; queued job was canceled so it must not run.
        time.sleep(0.05)
        snapshot = client.get("/api/jobs").json()
        assert snapshot["counts"]["done"] == 0
        assert snapshot["counts"]["running"] == 0
