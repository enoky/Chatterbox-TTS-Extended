"""Mastering the final output: EQ, saturation, compression, room ambience and a loudness target.

Uses Pedalboard for the filters and compressor. Optional: if pedalboard
(or pyloudnorm, for the loudness target) is not installed, mastering is skipped
with a warning, like pyloudnorm in models.py.

Each preset is a list of stages plus a loudness target. Mastering runs after
denoising and Auto-Editor; a preset with a loudness target replaces the ffmpeg
normalization step (see pipeline.post_process_output).

Order: preset stages -> room ambience (optional) -> loudness gain + peak limiter.
"""
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import soundfile as sf
from scipy.ndimage import minimum_filter1d, uniform_filter1d
from scipy.signal import butter, oaconvolve, resample_poly, sosfiltfilt

MASTERING_OFF = "Off"
MASTERING_YOUTUBE = "YouTube Narration"
MASTERING_YOUTUBE_WARM = "YouTube Narration (Warm)"


@dataclass(frozen=True)
class MasteringPreset:
    # (pedalboard module) -> list of stages. A stage is a Pedalboard plugin or any
    # callable taking and returning ((channels, samples) float32 array, sample rate).
    build_stages: Callable
    target_lufs: Optional[float]    # integrated loudness target, or None to leave the level alone
    ceiling_db: float               # limiter ceiling (sample peak, dBFS) after the loudness gain


# ---- Saturation ----

_SATURATION_OVERSAMPLE = 4
_SATURATION_HARMONICS_CUTOFF_HZ = 4000


def saturate(chans, sr, drive=1.6, mix=0.09):
    """
    Gentle tanh saturation for density. The signal is scaled so its loud parts
    (99.9th percentile) reach the curve's knee whatever the input level. Only the
    harmonics the curve adds are blended in, low-passed so they thicken the body
    of the voice without fizz on top, and the curve runs oversampled so
    harmonics above Nyquist don't alias back as grit (Chatterbox outputs 24 kHz).
    """
    level = np.percentile(np.abs(chans), 99.9)
    if level <= 1e-6:
        return chans
    n = chans.shape[1]
    up = resample_poly(chans / level, _SATURATION_OVERSAMPLE, 1, axis=1)
    added = np.tanh(drive * up) / np.tanh(drive) - up
    added = resample_poly(added, 1, _SATURATION_OVERSAMPLE, axis=1)[:, :n]
    cutoff = min(_SATURATION_HARMONICS_CUTOFF_HZ, 0.45 * sr)
    # Zero-phase, so the harmonics stay aligned with the voice
    added = sosfiltfilt(butter(4, cutoff, fs=sr, output="sos"), added, axis=1)
    return (chans + np.float32(mix * level) * added).astype(np.float32)


# ---- Presets ----

def _youtube_stages(pb):
    return [
        pb.HighpassFilter(cutoff_frequency_hz=80),                    # rumble, plosive thumps
        pb.PeakFilter(cutoff_frequency_hz=250, gain_db=-2.0, q=1.0),  # boxiness / mud
        pb.PeakFilter(cutoff_frequency_hz=3500, gain_db=2.0, q=0.8),  # presence, intelligibility
        # The shelf stays well below Nyquist: Chatterbox outputs 24 kHz audio
        pb.HighShelfFilter(cutoff_frequency_hz=7000, gain_db=1.5),    # "air"
        pb.Compressor(threshold_db=-20, ratio=3.0, attack_ms=5, release_ms=80),
    ]


def _youtube_warm_stages(pb):
    return [
        pb.HighpassFilter(cutoff_frequency_hz=80),
        pb.PeakFilter(cutoff_frequency_hz=160, gain_db=2.0, q=0.8),   # chest / warmth
        pb.PeakFilter(cutoff_frequency_hz=320, gain_db=-1.5, q=1.2),  # mud, just above the warmth
        saturate,                                                     # density
        pb.PeakFilter(cutoff_frequency_hz=3500, gain_db=1.5, q=0.8),
        pb.HighShelfFilter(cutoff_frequency_hz=7000, gain_db=1.0),
        # Firmer and slower than the plain preset, so quiet words sit as forward as loud ones
        pb.Compressor(threshold_db=-22, ratio=4.0, attack_ms=8, release_ms=120),
    ]


MASTERING_PRESETS = {
    # YouTube plays everything back at about -14 LUFS; -1.5 dBFS sample peak
    # leaves headroom for true-peak overs and lossy re-encoding.
    MASTERING_YOUTUBE: MasteringPreset(_youtube_stages, target_lufs=-14.0, ceiling_db=-1.5),
    MASTERING_YOUTUBE_WARM: MasteringPreset(_youtube_warm_stages, target_lufs=-14.0, ceiling_db=-1.5),
}

MASTERING_CHOICES = [MASTERING_OFF, *MASTERING_PRESETS]


# ---- Room ambience ----

ROOM_MAX_PERCENT = 30
_ROOM_PREDELAY_SECONDS = 0.012
_ROOM_RT60_LOW = 0.28     # seconds for the reverb to decay 60 dB below ~2 kHz
_ROOM_RT60_HIGH = 0.14    # ... and above it: highs die first, so the room sounds soft, not splashy
_ROOM_SPLIT_HZ = 2000
_ROOM_ONSET_SECONDS = 0.004


def room_impulse_response(sr, seed=0):
    """
    A synthetic small-room impulse response, (2, samples): exponentially
    decaying noise, different in each channel so the reverb is stereo, decaying
    faster above _ROOM_SPLIT_HZ. Short and smooth on purpose: it should read as
    "a room" under the voice, not as an echo. (Pedalboard's Reverb can't decay
    faster than about 0.45 s.) Deterministic for a given seed.
    """
    n = int(sr * _ROOM_RT60_LOW * 1.2)
    t = np.arange(n) / sr
    noise = np.random.default_rng(seed).standard_normal((2, n))
    sos = butter(2, _ROOM_SPLIT_HZ, fs=sr, output="sos")
    low = sosfiltfilt(sos, noise, axis=1)
    high = noise - low
    # 60 dB of decay over RT60 seconds: amplitude falls by 10**(-3) in that time
    ir = low * 10 ** (-3 * t / _ROOM_RT60_LOW) + high * 10 ** (-3 * t / _ROOM_RT60_HIGH)
    onset = min(n, max(1, int(sr * _ROOM_ONSET_SECONDS)))
    ir[:, :onset] *= np.linspace(0.0, 1.0, onset)
    return ir.astype(np.float32)


def add_room(chans, sr, percent, pb):
    """
    Add small-room ambience at `percent` of the voice's level (10 = the reverb is
    20 dB below the voice). Returns stereo (2, samples): the dry voice stays
    identical in both channels, centred; only the reverb is stereo. Its two
    channels are decorrelated, not inverted, so a mono fold-down keeps the voice
    intact. The reverb is band-limited so it adds space without mud or hiss.
    """
    dry = chans.mean(axis=0, keepdims=True) if chans.shape[0] > 1 else chans
    send = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=300),
        pb.LowpassFilter(cutoff_frequency_hz=5000),
    ])(dry, sr)
    delay = int(sr * _ROOM_PREDELAY_SECONDS)
    send = np.concatenate([np.zeros((1, delay), np.float32), send[:, :send.shape[1] - delay]], axis=1)
    ir = room_impulse_response(sr)
    wet = oaconvolve(np.repeat(send, 2, axis=0), ir, mode="full", axes=1)[:, :send.shape[1]]
    dry_rms = np.sqrt(np.mean(dry.astype(np.float64) ** 2))
    wet_rms = np.sqrt(np.mean(wet.astype(np.float64) ** 2))
    if dry_rms <= 1e-9 or wet_rms <= 1e-9:
        return np.repeat(dry, 2, axis=0)
    wet = wet * (dry_rms / wet_rms * percent / 100.0)
    return (np.repeat(dry, 2, axis=0) + wet).astype(np.float32)


# ---- Limiter ----

# Quieter than this (LUFS) is treated as silence: no loudness gain is applied
_SILENCE_LUFS = -70.0

# Brickwall limiter: how far ahead of a peak the gain starts to drop, and how
# long it is held after it before recovering.
_LIMITER_LOOKAHEAD_SECONDS = 0.005
_LIMITER_HOLD_SECONDS = 0.02


def limit_peaks(chans, sr, ceiling_db):
    """
    Lookahead brickwall limiter for (channels, samples) float audio: no sample
    ends up above ceiling_db (dBFS). The gain ramps down before each peak and
    back up after it, linked across channels. (Pedalboard's Limiter adds makeup
    gain and does not hold a fixed ceiling, so it is not used here.)
    """
    ceiling = np.float32(10 ** (ceiling_db / 20))
    peak = np.max(np.abs(chans), axis=0)
    if peak.size == 0 or peak.max() <= ceiling:
        return chans
    needed = np.minimum(1.0, ceiling / np.maximum(peak, 1e-12)).astype(np.float32)
    ramp = max(1, int(sr * _LIMITER_LOOKAHEAD_SECONDS))
    hold = max(1, int(sr * _LIMITER_HOLD_SECONDS))
    # Hold each sample's gain over its neighbourhood, then smooth with a window no
    # wider than the hold: every smoothed value averages gains that are each at
    # most the gain needed at that sample, so the ceiling is never exceeded.
    held = minimum_filter1d(needed, size=2 * (ramp + hold) + 1, mode="nearest")
    gain = uniform_filter1d(held, size=2 * ramp + 1, mode="nearest")
    gain = np.minimum(gain, needed)  # guards against float rounding in the average
    return (chans * gain).astype(np.float32)


# ---- Entry points ----

def _as_played(chans):
    """
    (samples, channels) to measure loudness on: a mono signal as it plays, on
    both speakers. BS.1770 sums the channels' power, so a mono file measured on
    its own reads 3 dB quieter than it plays. YouTube stores and measures audio
    as stereo, so a mono file mastered that way would be turned down 3 dB, and
    a stereo (room ambience) master would play 3 dB quieter than a dry one.
    """
    return np.repeat(chans, 2, axis=0).T if chans.shape[0] == 1 else chans.T


def preset_sets_loudness(name):
    """True when the preset sets its own loudness, so ffmpeg normalization should be skipped."""
    preset = MASTERING_PRESETS.get(name)
    return preset is not None and preset.target_lufs is not None


def master_audio(wav, sr, name, room_percent=0.0):
    """
    Master a float32 array shaped (samples,) or (samples, channels) with preset
    `name`, adding room ambience if room_percent > 0. Returns the same shape, or
    (samples, 2) when room ambience was added. Raises ImportError if pedalboard,
    or pyloudnorm for a preset with a loudness target, is not installed.
    """
    preset = MASTERING_PRESETS[name]
    import pedalboard as pb

    x = np.asarray(wav, dtype=np.float32)
    mono = x.ndim == 1
    # Pedalboard wants (channels, samples)
    y = np.ascontiguousarray(x[np.newaxis, :] if mono else x.T)

    for stage in preset.build_stages(pb):
        y = np.asarray(stage(y, sr), dtype=np.float32)

    room_percent = min(max(float(room_percent or 0.0), 0.0), ROOM_MAX_PERCENT)
    if room_percent > 0:
        y = add_room(y, sr, room_percent, pb)
        mono = False

    if preset.target_lufs is not None:
        import pyloudnorm as pyln
        meter = pyln.Meter(sr)
        # Gain to the target, then limit. The limiter lowers the loudness a little,
        # so measure and correct once more.
        for _ in range(2):
            loudness = meter.integrated_loudness(_as_played(y))
            if not np.isfinite(loudness) or loudness < _SILENCE_LUFS:
                break
            y = y * np.float32(10 ** ((preset.target_lufs - loudness) / 20))
            y = limit_peaks(y, sr, preset.ceiling_db)
    else:
        y = limit_peaks(y, sr, preset.ceiling_db)

    y = y.astype(np.float32)
    return y[0] if mono else y.T


def master_in_place(path, name, room_percent=0.0):
    """
    Master the WAV file at `path` with preset `name` (and room ambience, which
    makes the file stereo). Returns True if it was mastered, False if the preset
    is Off or a required library is missing.
    """
    if name not in MASTERING_PRESETS:
        return False
    data, sr = sf.read(path, dtype="float32")
    try:
        mastered = master_audio(data, sr, name, room_percent)
    except ImportError as e:
        print(f"\033[33m[WARNING] Mastering skipped: {e}. Install it with: pip install pedalboard pyloudnorm\033[0m")
        return False
    sf.write(path, mastered, sr, subtype=sf.info(path).subtype)
    return True
