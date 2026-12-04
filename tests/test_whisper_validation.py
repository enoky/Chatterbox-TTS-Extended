"""Tests for Whisper validation, retries and candidate selection in the pipeline."""
import os
import re

import pytest
import torch

from test_candidate_generation import _import_app

SR = 16000
TEXT = "First sentence here. Second sentence follows. Third one ends it."


class SeededModel:
    """Fake TTS model whose output length depends on the generator's seed."""
    sr = SR
    device = "cpu"

    def generate(self, text, audio_prompt_path=None, exaggeration=0.5, cfg_weight=0.5,
                 temperature=0.8, apply_watermark=False, generator=None):
        seed = generator.initial_seed()
        return torch.rand((1, int(SR * (0.3 + (seed % 7) * 0.05))), generator=generator) * 0.2 + 0.1


class EventLog(list):
    """Model swaps and Whisper checks, in order. policy(chunk, try) gives each check's score."""
    policy = staticmethod(lambda chunk, tr: 1.0)


@pytest.fixture
def app(tmp_path, monkeypatch):
    app = _import_app()
    monkeypatch.chdir(tmp_path)
    app.progress._stop_event.clear()
    p = app.pipeline
    monkeypatch.setattr(p, "get_or_load_model", lambda *a, **k: SeededModel())
    # Punkt data may not be downloaded in the test environment.
    monkeypatch.setattr(p, "split_into_sentences",
                        lambda t: [s for s in re.split(r"(?<=[.!?])\s+", t.strip()) if s])
    return app


@pytest.fixture
def events(app, monkeypatch):
    p = app.pipeline
    log = EventLog()

    def check(path, text, model, use_faster_whisper=False):
        m = re.search(r"chunk_(\d+)_cand_(\d+)_try(\d+)", path)
        chunk, tr = int(m.group(1)), int(m.group(3))
        log.append(("check", chunk, tr))
        return path, log.policy(chunk, tr), "x" * (chunk + tr)

    def load(*args):
        log.append(("load_whisper",))
        return object()

    monkeypatch.setattr(p, "whisper_check_mp", check)
    monkeypatch.setattr(p, "load_whisper_backend", load)
    monkeypatch.setattr(p, "offload_tts_model", lambda: log.append(("offload_tts",)))
    monkeypatch.setattr(p, "restore_tts_model", lambda: log.append(("restore_tts",)))
    monkeypatch.setattr(p, "_free_vram", lambda: None)
    return log


def _run(app, **overrides):
    kwargs = dict(
        audio_prompt_path_input=None,
        exaggeration_input=0.5, temperature_input=0.8, seed_num_input=7, cfgw_input=0.5,
        use_pyrnnoise=False, use_auto_editor=False, ae_threshold=0.06, ae_margin=0.2,
        export_formats=["wav"], enable_batching=False, to_lowercase=False,
        normalize_spacing=True, fix_dot_letters=False, remove_reference_numbers=False,
        keep_original_wav=False, smart_batch_short_sentences=False, disable_watermark=True,
        num_generations=1, normalize_audio=False, normalize_method="ebu", normalize_level=-24,
        normalize_tp=-2, normalize_lra=7, num_candidates_per_chunk=2, max_attempts_per_candidate=3,
        bypass_whisper_checking=False, whisper_model_name="tiny", enable_parallel=False,
        num_parallel_workers=1, use_longest_transcript_on_fail=True, sound_words_field="",
    )
    kwargs.update(overrides)
    return app.pipeline.process_text_for_tts(TEXT, "t_", app.pipeline.TTSOptions(**kwargs))


def _checks(events):
    return [e[1:] for e in events if e[0] == "check"]


def test_all_pass_checks_each_candidate_once_and_swaps_models_back(app, events):
    outputs = _run(app)
    assert len(outputs) == 1 and os.path.exists(outputs[0])
    # 3 chunks x 2 candidates, all in the first round
    assert sorted(_checks(events)) == [(c, 1) for c in range(3) for _ in range(2)]
    # TTS parked while Whisper loads, restored once validation finishes
    swaps = [e[0] for e in events if e[0] != "check"]
    assert swaps == ["offload_tts", "load_whisper", "restore_tts"]


def test_only_failing_chunk_is_regenerated_until_it_passes(app, events):
    events.policy = lambda chunk, tr: 0.2 if chunk == 1 and tr < 3 else 0.95
    outputs = _run(app)
    assert len(outputs) == 1
    retried = [(c, tr) for c, tr in _checks(events) if tr > 1]
    # chunk 1 alone gets a 2nd and 3rd round, 2 candidates each
    assert retried == [(1, 2), (1, 2), (1, 3), (1, 3)]
    # each retry round swaps Whisper out for generation and back in for checking
    swaps = [e[0] for e in events if e[0] != "check"]
    assert swaps == ["offload_tts", "load_whisper",
                     "restore_tts", "offload_tts", "load_whisper",
                     "restore_tts", "offload_tts", "load_whisper",
                     "restore_tts"]


def test_retries_stop_at_max_attempts(app, events):
    events.policy = lambda chunk, tr: 0.1 if chunk == 0 else 0.95
    outputs = _run(app, max_attempts_per_candidate=2)
    assert len(outputs) == 1  # the best failed candidate is still used
    assert max(tr for c, tr in _checks(events) if c == 0) == 2


def test_tts_model_is_restored_when_whisper_fails_to_load(app, events, monkeypatch):
    def broken(*args):
        raise RuntimeError("no whisper")
    monkeypatch.setattr(app.pipeline, "load_whisper_backend", broken)
    with pytest.raises(RuntimeError, match="no whisper"):
        _run(app)
    assert events[-1] == ("restore_tts",)


def test_pick_validated_prefers_shortest_passing_candidate(app):
    picked = app.pipeline._pick_validated(
        {0: ["c"]}, {0: [(2.0, "long.wav"), (1.5, "short.wav")]}, {0: [(0.5, "failed.wav", "abc")]},
        ["text"], use_longest_transcript_on_fail=True)
    assert picked == [(0, "short.wav")]


@pytest.mark.parametrize("use_longest, expected", [(True, "long_transcript.wav"), (False, "high_score.wav")])
def test_pick_validated_fallback_when_nothing_passes(app, use_longest, expected):
    failed = {0: [(0.8, "high_score.wav", "ab"), (0.3, "long_transcript.wav", "abcdef")]}
    picked = app.pipeline._pick_validated({0: ["c"]}, {0: []}, failed, ["text"], use_longest)
    assert picked == [(0, expected)]


def test_pick_validated_skips_chunk_with_no_candidates(app):
    picked = app.pipeline._pick_validated({0: [], 1: ["c"]}, {0: [], 1: [(1.0, "b.wav")]}, {0: [], 1: []},
                                          ["text", "more"], use_longest_transcript_on_fail=True)
    assert picked == [(1, "b.wav")]


def test_select_first_usable_takes_earliest_candidate_with_audio(app, tmp_path):
    big, tiny = tmp_path / "big.wav", tmp_path / "tiny.wav"
    big.write_bytes(b"\0" * 2048)
    tiny.write_bytes(b"\0" * 10)
    cands = {
        0: [{"path": str(big), "cand_idx": 1, "attempt": 0}, {"path": str(big), "cand_idx": 0, "attempt": 1}],
        1: [{"path": str(tiny), "cand_idx": 0, "attempt": 0}],  # too small to be audio
    }
    picked = app.pipeline.select_first_usable(cands, ["a", "b"])
    assert picked == [(0, str(big))]
