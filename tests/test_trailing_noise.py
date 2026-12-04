"""Tests for finding the last word and measuring / cutting the noise after it."""
import numpy as np
import pytest

from test_candidate_generation import _import_app

SR = 16000


@pytest.fixture(scope="module")
def app():
    app = _import_app()
    import tts_extended.whisper_check  # noqa: F401
    return app


def _speech_then_noise(gap=0.15, noise=0.6):
    """1 s of 'speech' (tone), a silent gap, then noise. Returns the wav."""
    t = np.arange(SR) / SR
    speech = 0.3 * np.sin(2 * np.pi * 220 * t)
    rng = np.random.default_rng(0)
    return np.concatenate([speech, np.zeros(int(SR * gap)),
                           0.2 * rng.standard_normal(int(SR * noise))]).astype(np.float32)


@pytest.mark.parametrize("words, expected", [
    ([(" Hello", 0.4), (" world.", 1.0)], 1.0),
    ([(" Hello", 0.4), (" world.", 1.0), (" you", 1.6)], 1.0),       # made-up word from the noise
    ([(" Hello", 0.4), (" world", 1.0), (" world", 1.5)], 1.5),      # repeat: the later one counts
    ([(" Hello", 0.4), (" there", 1.0)], None),                      # last word not heard
    ([], None),
])
def test_find_speech_end(app, words, expected):
    assert app.whisper_check.find_speech_end(words, "Hello, world!") == expected


def test_find_speech_end_handles_hyphenated_last_word(app):
    assert app.whisper_check.find_speech_end([(" well-known", 0.8)], "It is well-known.") == 0.8


def test_trailing_audio_seconds(app):
    wav = _speech_then_noise()
    assert app.audio.trailing_audio_seconds(wav, SR, 1.0) == pytest.approx(0.75, abs=0.02)
    clean = wav[:SR + 100]
    assert app.audio.trailing_audio_seconds(clean, SR, 1.0) < 0.05
    assert app.audio.trailing_audio_seconds(np.zeros(SR, np.float32), SR, 0.5) == 0.0


@pytest.mark.parametrize("speech_end", [0.85, 1.0])  # Whisper often ends the word early
def test_cut_trailing_noise_cuts_in_the_gap(app, speech_end):
    out = app.audio.cut_trailing_noise(_speech_then_noise(), SR, speech_end)
    assert SR <= len(out) <= int(SR * 1.15)
    assert out[-1] == 0.0  # faded out
    assert app.audio.trailing_audio_seconds(out, SR, 1.0) < 0.05
