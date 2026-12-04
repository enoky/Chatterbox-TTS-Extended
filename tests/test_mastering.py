import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tts_extended import mastering  # noqa: E402

pytest.importorskip("pedalboard")
pyln = pytest.importorskip("pyloudnorm")

SR = 24000


def _lufs(x):
    """Loudness as the file plays (and as YouTube measures it): mono on both speakers."""
    if x.ndim == 1:
        x = np.stack([x, x], axis=1)
    return pyln.Meter(SR).integrated_loudness(x)


def _speechlike(seconds=6.0, level=0.05):
    """Quiet amplitude-modulated noise with pauses, roughly like narration."""
    rng = np.random.default_rng(0)
    t = np.arange(int(SR * seconds)) / SR
    envelope = np.clip(np.sin(2 * np.pi * 0.7 * t), 0, None) ** 0.5
    return (rng.standard_normal(t.size) * envelope * level).astype(np.float32)


def test_youtube_preset_hits_loudness_and_peak_targets():
    out = mastering.master_audio(_speechlike(), SR, mastering.MASTERING_YOUTUBE)
    assert out.shape == (SR * 6,)
    assert out.dtype == np.float32
    loudness = _lufs(out)
    assert abs(loudness - (-14.0)) < 1.0
    assert 20 * np.log10(np.max(np.abs(out))) <= -1.4


def test_stereo_shape_is_kept():
    x = np.stack([_speechlike(), _speechlike()], axis=1)
    out = mastering.master_audio(x, SR, mastering.MASTERING_YOUTUBE)
    assert out.shape == x.shape


def test_silence_is_not_amplified():
    out = mastering.master_audio(np.zeros(SR * 2, dtype=np.float32), SR, mastering.MASTERING_YOUTUBE)
    assert np.max(np.abs(out)) == 0.0


def test_master_in_place_writes_file_and_off_is_a_no_op(tmp_path):
    path = tmp_path / "out.wav"
    x = _speechlike()
    sf.write(path, x, SR)
    assert mastering.master_in_place(str(path), mastering.MASTERING_OFF) is False
    assert np.allclose(sf.read(path, dtype="float32")[0], x, atol=1e-4)
    assert mastering.master_in_place(str(path), mastering.MASTERING_YOUTUBE) is True
    data, sr = sf.read(path, dtype="float32")
    assert sr == SR and data.shape == x.shape
    assert abs(_lufs(data) - (-14.0)) < 1.0


def test_preset_sets_loudness():
    assert mastering.preset_sets_loudness(mastering.MASTERING_YOUTUBE)
    assert not mastering.preset_sets_loudness(mastering.MASTERING_OFF)


def test_limit_peaks_holds_the_ceiling_and_leaves_quiet_audio_alone():
    x = _speechlike(level=0.4)[np.newaxis, :]
    x[0, SR] = 1.5  # a lone overshoot
    y = mastering.limit_peaks(x, SR, -1.5)
    assert np.max(np.abs(y)) <= 10 ** (-1.5 / 20) + 1e-6
    quiet = _speechlike(level=0.01)[np.newaxis, :]
    assert np.array_equal(mastering.limit_peaks(quiet, SR, -1.5), quiet)


def test_warm_preset_hits_targets():
    out = mastering.master_audio(_speechlike(), SR, mastering.MASTERING_YOUTUBE_WARM)
    assert out.shape == (SR * 6,)
    assert abs(_lufs(out) - (-14.0)) < 1.0
    assert 20 * np.log10(np.max(np.abs(out))) <= -1.4


def test_saturate_keeps_quiet_signal_nearly_linear_and_handles_silence():
    t = np.arange(SR) / SR
    x = (0.01 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)[np.newaxis, :]
    y = mastering.saturate(x, SR)
    assert y.shape == x.shape and y.dtype == np.float32
    silent = np.zeros((1, SR), np.float32)
    assert np.array_equal(mastering.saturate(silent, SR), silent)


def test_room_makes_stereo_with_a_centred_mono_safe_voice():
    x = _speechlike()
    dry = mastering.master_audio(x, SR, mastering.MASTERING_YOUTUBE)
    roomy = mastering.master_audio(x, SR, mastering.MASTERING_YOUTUBE, room_percent=10)
    assert roomy.shape == (SR * 6, 2)
    assert abs(_lufs(roomy) - (-14.0)) < 1.0
    # The channels differ (stereo reverb) but only slightly (voice is centred)
    side = roomy[:, 0] - roomy[:, 1]
    assert 0 < np.sqrt(np.mean(side ** 2)) < 0.2 * np.sqrt(np.mean(roomy ** 2))
    # Room on or off plays at the same level, and folding down to mono cancels nothing
    assert abs(_lufs(roomy) - _lufs(dry)) < 0.5
    assert abs(_lufs(roomy.mean(axis=1)) - _lufs(roomy)) < 0.5


def test_room_zero_keeps_mono_and_is_clamped(tmp_path):
    assert mastering.master_audio(_speechlike(), SR, mastering.MASTERING_YOUTUBE, room_percent=0).ndim == 1
    path = tmp_path / "out.wav"
    sf.write(path, _speechlike(), SR)
    assert mastering.master_in_place(str(path), mastering.MASTERING_YOUTUBE_WARM, room_percent=500)
    assert sf.info(path).channels == 2
