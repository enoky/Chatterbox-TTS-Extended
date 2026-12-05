"""Tests for the background generation job the web UI polls."""
import threading

import pytest

from test_candidate_generation import _import_app
from test_settings_registry import built_ui  # noqa: F401  (fixture)


@pytest.fixture(scope="module")
def app():
    app = _import_app()
    import tts_extended.ui  # noqa: F401
    return app


def test_job_reports_progress_and_result(app):
    job = app.progress.BackgroundJob()
    release = threading.Event()

    def work(progress):
        progress(0.25, desc="quarter")
        release.wait(5)
        return "done"

    assert job.start(work, progress=job)
    # A second job is refused while the first runs.
    assert not job.start(lambda: "other")
    for _ in range(100):
        if job.snapshot()[3] == "quarter":
            break
        threading.Event().wait(0.01)
    run_id, running, fraction, desc, result = job.snapshot()
    assert (running, fraction, desc, result) == (True, 0.25, "quarter", None)
    release.set()
    job.wait(5)
    assert job.snapshot()[1:] == (False, 0.25, "quarter", "done")
    assert job.snapshot()[0] == run_id


def test_job_keeps_the_error(app):
    job = app.progress.BackgroundJob()

    def fail():
        raise RuntimeError("boom")

    job.start(fail)
    job.wait(5)
    assert isinstance(job.snapshot()[4], RuntimeError)
    # A new job clears the old result.
    job.start(lambda: 1)
    job.wait(5)
    assert job.snapshot()[4] == 1


def test_poll_job_follows_the_job(app, monkeypatch):
    ui = app.ui
    job = app.progress.BackgroundJob()
    monkeypatch.setattr(ui, "JOB", job)

    # Nothing has run: buttons idle, bar hidden, timer off, outputs untouched.
    out = ui.poll_job()
    assert out[0]["interactive"] is True and out[1]["interactive"] is False
    assert out[3]["visible"] is False and out[7].active is False

    release = threading.Event()

    def work(progress):
        progress(0.5, desc="Generating chunk 3/6")
        release.wait(5)
        return ["a.wav"], "dropdown", "a.wav", "✅ Done"

    job.start(work, progress=job)
    for _ in range(100):
        if job.snapshot()[2] == 0.5:
            break
        threading.Event().wait(0.01)
    out = ui.poll_job()
    assert out[0]["interactive"] is False and out[1]["interactive"] is True
    assert "50.0%" in out[2] and "Generating chunk 3/6" in out[2]
    assert out[3]["visible"] is True and "width:50.0%" in out[3]["value"]
    assert out[7].active is True

    release.set()
    job.wait(5)
    out = ui.poll_job()
    assert out[2] == "✅ Done" and out[4:7] == (["a.wav"], "dropdown", "a.wav")
    assert out[7].active is False


def test_poll_job_shows_a_crash(app, monkeypatch):
    ui = app.ui
    job = app.progress.BackgroundJob()
    monkeypatch.setattr(ui, "JOB", job)
    job.start(lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    job.wait(5)
    out = ui.poll_job()
    assert out[2] == "❌ Failed: boom" and out[4] == []


def test_generation_events_skip_the_queue(built_ui):  # noqa: F811
    # Start, poll and page load must be plain requests, not queue streams, so a proxy that
    # buffers or drops long-lived streams can't hide progress or lose the job.
    demo, cfg = built_ui
    names = {getattr(bf.fn, "__name__", None): d for d, bf in zip(cfg["dependencies"], demo.fns.values())}
    polls = [d for d, bf in zip(cfg["dependencies"], demo.fns.values()) if getattr(bf.fn, "__name__", None) == "poll_job"]
    assert names["start_generation"]["queue"] is False
    assert len(polls) == 2  # timer tick and page load
    assert all(d["queue"] is False for d in polls)
    assert {t[1] for d in polls for t in d["targets"]} == {"tick", "load"}
