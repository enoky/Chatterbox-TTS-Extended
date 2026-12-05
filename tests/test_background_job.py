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


class _FakeVCModel:
    sr = 16000

    def generate(self, input_audio_path, target_voice_path=None, apply_watermark=True, pitch_shift=0):
        import soundfile as sf
        import torch
        wav, _ = sf.read(input_audio_path)
        return torch.from_numpy(wav).unsqueeze(0)


def _write_wav(path, seconds):
    import numpy as np
    import soundfile as sf
    sf.write(path, np.zeros(int(16000 * seconds)), 16000)
    return str(path)


def test_voice_conversion_reports_each_chunk(app, monkeypatch, tmp_path):
    import tts_extended.vc as vc
    monkeypatch.setattr(vc, "get_or_load_vc_model", lambda: _FakeVCModel())
    calls = []
    tracker = app.progress.ProgressTracker(lambda fraction, desc: calls.append((fraction, desc)))
    src = _write_wav(tmp_path / "in.wav", 2)
    sr, wav = vc.voice_conversion(src, src, chunk_sec=0.5, tracker=tracker)
    descs = [d for _, d in calls]
    assert descs[0].startswith("Loading the voice conversion model")
    assert any(d.startswith("Converting chunk 1/5") for d in descs)
    assert any(d.startswith("Converting chunk 5/5") for d in descs)
    assert calls[-1][0] == 1.0 and descs[-1].startswith("Joining 5 chunks")


def test_poll_vc_job_follows_the_conversion(app, monkeypatch, tmp_path):
    ui = app.ui
    job = app.progress.BackgroundJob()
    monkeypatch.setattr(ui, "VC_JOB", job)
    monkeypatch.chdir(tmp_path)
    import tts_extended.vc as vc
    monkeypatch.setattr(vc, "get_or_load_vc_model", lambda: _FakeVCModel())

    out = ui.poll_vc_job()
    assert out[0]["interactive"] is True and out[2]["visible"] is False and out[5].active is False

    src = _write_wav(tmp_path / "in.wav", 1)
    job.start(ui.run_voice_conversion, src, src, True, 0, progress=job)
    job.wait(10)
    out = ui.poll_vc_job()
    files, preview, status = out[3], out[4], out[1]
    assert files == [preview] and preview.startswith("output/in_vc_") and (tmp_path / preview).exists()
    assert status.startswith("✅ Done")
    assert out[0]["interactive"] is True and out[5].active is False


def test_poll_vc_job_shows_a_failed_conversion(app, monkeypatch, tmp_path):
    ui = app.ui
    job = app.progress.BackgroundJob()
    monkeypatch.setattr(ui, "VC_JOB", job)

    def broken(*args, **kwargs):
        raise RuntimeError("no model")
    monkeypatch.setattr(ui, "voice_conversion", broken)
    job.start(ui.run_voice_conversion, "in.wav", "target.wav", True, 0, progress=job)
    job.wait(10)
    out = ui.poll_vc_job()
    assert out[1].startswith("❌ Failed") and "no model" in out[1]
    assert out[3] == [] and out[4] is None


def test_start_voice_conversion_needs_both_files(built_ui, app, monkeypatch, tmp_path):  # noqa: F811
    demo, cfg = built_ui
    job = app.progress.BackgroundJob()
    monkeypatch.setattr(app.ui, "VC_JOB", job)
    start = next(bf.fn for bf in demo.fns.values() if getattr(bf.fn, "__name__", None) == "start_voice_conversion")
    src = _write_wav(tmp_path / "in.wav", 1)
    # The message goes in the status box, since a non-queued event shows no error pop-up.
    assert "input audio" in start(None, src, True, 0)[1]
    assert "target" in start(src, None, True, 0)[1]
    assert job.snapshot()[0] == 0  # nothing started


def test_generation_events_skip_the_queue(built_ui):  # noqa: F811
    # Start, poll and page load must be plain requests, not queue streams, so a proxy that
    # buffers or drops long-lived streams can't hide progress or lose the job.
    demo, cfg = built_ui
    names = {getattr(bf.fn, "__name__", None): d for d, bf in zip(cfg["dependencies"], demo.fns.values())}
    for start, poll in (("start_generation", "poll_job"), ("start_voice_conversion", "poll_vc_job")):
        polls = [d for d, bf in zip(cfg["dependencies"], demo.fns.values()) if getattr(bf.fn, "__name__", None) == poll]
        assert names[start]["queue"] is False
        assert len(polls) == 2  # timer tick and page load
        assert all(d["queue"] is False for d in polls)
        assert {t[1] for d in polls for t in d["targets"]} == {"tick", "load"}
