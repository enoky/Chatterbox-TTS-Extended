"""Tests for the sentence and paragraph pause settings."""
import re

import numpy as np
import pytest
import soundfile as sf
import torch

from test_candidate_generation import _import_app

SR = 24000


def _tone(seconds, lead=0.0, trail=0.0, sr=SR):
    t = np.arange(int(seconds * sr)) / sr
    return np.concatenate([
        np.zeros(int(lead * sr)),
        0.3 * np.sin(2 * np.pi * 220 * t),
        np.zeros(int(trail * sr)),
    ]).astype(np.float32)


@pytest.fixture
def app():
    return _import_app()


def test_split_into_paragraphs_uses_blank_lines(app):
    text = "One. Two!\r\n\r\nThree,\nstill three.\n \n\nFour."
    assert app.text_processing.split_into_paragraphs(text) == ["One. Two!", "Three,\nstill three.", "Four."]
    assert app.text_processing.split_into_paragraphs("  \n\n ") == []


def test_boundary_gaps_picks_paragraph_pause_across_missing_chunks(app):
    ends = [False, True, False, True, False]
    assert app.audio.boundary_gaps([0, 1, 2, 3, 4], ends, 0.3, 1.0) == [0.3, 1.0, 0.3, 1.0]
    # Chunk 1 (a paragraph end) produced no audio: 0 -> 2 still crosses a paragraph.
    assert app.audio.boundary_gaps([0, 2, 3], ends, 0.3, 1.0) == [1.0, 0.3]
    assert app.audio.boundary_gaps([4], ends, 0.3, 1.0) == []


def test_join_with_gaps_inserts_exact_silence(app):
    pad = app.audio.GAP_TRIM_PAD_SECONDS
    a, b = _tone(1.0, lead=0.2, trail=0.4), _tone(0.5, lead=0.3, trail=0.25)
    out = app.audio.join_with_gaps([a, b], [0.5], SR)
    # a keeps its leading silence, b keeps its trailing silence; the boundary is
    # trimmed to the audible part plus a short pad on each side of the 0.5 s pause.
    expected = 0.2 + 1.0 + pad + 0.5 + pad + 0.5 + 0.25
    assert len(out) == pytest.approx(expected * SR, abs=2)
    gap = out[int((1.2 + 0.005) * SR):int((1.2 + 2 * pad + 0.5 - 0.005) * SR)]
    assert np.abs(gap).max() < 0.05  # only the fade tails, then silence
    assert np.abs(out[int((1.2 + pad + 0.01) * SR):int((1.2 + pad + 0.49) * SR)]).max() == 0.0


def test_join_with_zero_gap_is_plain_concatenation(app):
    a, b = _tone(1.0, trail=0.4), _tone(0.5, lead=0.3)
    np.testing.assert_array_equal(app.audio.join_with_gaps([a, b], [0.0], SR), np.concatenate([a, b]))


def test_trim_leaves_silent_chunk_alone(app):
    silent = np.zeros(SR, dtype=np.float32)
    assert len(app.audio.trim_chunk_edges(silent, SR, True, True)) == SR


class ToneModel:
    """Fake TTS model: every chunk is a tone with silence at both ends."""
    sr = SR
    device = "cpu"

    def generate(self, text, audio_prompt_path=None, exaggeration=0.5,
                 cfg_weight=0.5, temperature=0.8, apply_watermark=False, generator=None):
        return torch.from_numpy(_tone(0.5, lead=0.1, trail=0.1)).unsqueeze(0)


def _generate(app, monkeypatch, text, sentence_gap, paragraph_gap):
    monkeypatch.setattr(app.pipeline, "get_or_load_model", lambda *a, **k: ToneModel())
    # Punkt data may not be downloaded in the test environment.
    monkeypatch.setattr(app.pipeline, "split_into_sentences",
                        lambda t: [s for s in re.split(r"(?<=[.!?])\s+", t.strip()) if s])
    options = app.pipeline.TTSOptions(
        audio_prompt_path_input=None, exaggeration_input=0.5, temperature_input=0.8,
        seed_num_input=1, cfgw_input=0.5,
        use_pyrnnoise=False, use_auto_editor=False, ae_threshold=0.06, ae_margin=0.2,
        export_formats=["wav"], enable_batching=False, to_lowercase=False,
        normalize_spacing=True, fix_dot_letters=False, remove_reference_numbers=False,
        keep_original_wav=False, smart_batch_short_sentences=False, disable_watermark=True,
        num_generations=1, normalize_audio=False, normalize_method="ebu", normalize_level=-24,
        normalize_tp=-2, normalize_lra=7, num_candidates_per_chunk=1, max_attempts_per_candidate=1,
        bypass_whisper_checking=True, whisper_model_name="tiny", enable_parallel=False,
        num_parallel_workers=1, use_longest_transcript_on_fail=True, sound_words_field="",
        sentence_gap=sentence_gap, paragraph_gap=paragraph_gap,
    )
    outputs = app.pipeline.process_text_for_tts(text, "t_", options)
    wav = [p for p in outputs if p.endswith(".wav")][0]
    return sf.info(wav).duration


def test_process_text_applies_sentence_and_paragraph_pauses(app, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    app.progress._stop_event.clear()
    text = "First sentence here. Second sentence here.\n\nThird sentence here."
    pad = app.audio.GAP_TRIM_PAD_SECONDS

    natural = _generate(app, monkeypatch, text, 0.0, 0.0)
    assert natural == pytest.approx(3 * 0.7, abs=0.01)  # chunks joined as generated

    paused = _generate(app, monkeypatch, text, 0.25, 1.5)
    # Outer edges keep their 0.1 s of silence; each inner boundary is
    # pad + pause + pad around 0.5 s tones.
    expected = 0.1 + 3 * 0.5 + 0.1 + 2 * 2 * pad + 0.25 + 1.5
    assert paused == pytest.approx(expected, abs=0.01)
