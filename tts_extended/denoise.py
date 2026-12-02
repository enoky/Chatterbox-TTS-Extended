"""Denoising backends: RNNoise (ffmpeg arnndn, pyrnnoise fallback) and DeepFilterNet3."""
import os
import subprocess
import tempfile

import numpy as np
import soundfile as sf
import librosa

from deepfilter_bin import find_or_fetch_deep_filter as _find_or_fetch_deep_filter


try:
    import pyrnnoise
    _PYRNNOISE_AVAILABLE = True
except Exception:
    _PYRNNOISE_AVAILABLE = False


# RNNoise model for ffmpeg's arnndn filter ("somnolent-hogwash" from
# GregorR/rnnoise-models: speech signal, recording noise).
_RNNOISE_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "rnnoise_models", "sh.rnnn"
)
_ARNNDN_SUPPORTED = None  # cached result of _ffmpeg_has_arnndn()


def _ffmpeg_has_arnndn():
    """Return True if the ffmpeg on PATH was built with the arnndn filter (cached)."""
    global _ARNNDN_SUPPORTED
    if _ARNNDN_SUPPORTED is None:
        try:
            out = subprocess.run(
                ["ffmpeg", "-hide_banner", "-filters"],
                capture_output=True, text=True, check=True,
            ).stdout
            # Lines look like: " TSC arnndn  A->A  Reduce noise from speech ..."
            _ARNNDN_SUPPORTED = any(line.split()[1:2] == ["arnndn"] for line in out.splitlines())
        except Exception:
            _ARNNDN_SUPPORTED = False
    return _ARNNDN_SUPPORTED


def _apply_arnndn_in_place(wav_output_path):
    """
    Denoise wav_output_path with RNNoise via ffmpeg's built-in arnndn filter,
    preserving the original path and sample rate. Much faster than pyrnnoise:
    one ffmpeg call does the downmix, 48 kHz resample, denoise and resample back.
    Returns False (without raising) if ffmpeg lacks arnndn or the model is missing.
    """
    if not os.path.isfile(_RNNOISE_MODEL_PATH):
        print(f"[DENOISE] RNNoise model not found at {_RNNOISE_MODEL_PATH}; skipping arnndn.")
        return False
    if not _ffmpeg_has_arnndn():
        print("[DENOISE] ffmpeg has no arnndn filter; skipping arnndn.")
        return False

    try:
        original_sr = sf.info(wav_output_path).samplerate
    except Exception:
        original_sr = None

    src = os.path.abspath(wav_output_path)
    tmp = os.path.splitext(src)[0] + "_arnndn.wav"
    model_dir, model_name = os.path.split(_RNNOISE_MODEL_PATH)
    # ffmpeg runs from the model directory so the filter gets a bare filename;
    # that avoids escaping drive colons/backslashes in a filtergraph on Windows.
    af = f"aformat=channel_layouts=mono,aresample=48000,arnndn=m={model_name}"
    if original_sr:
        af += f",aresample={original_sr}"

    print("[DENOISE] Running RNNoise (ffmpeg arnndn)…")
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-af", af, tmp],
            check=True, cwd=model_dir,
        )
        os.replace(tmp, src)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except Exception:
                pass
    print(f"[DENOISE] Denoised in-place: {wav_output_path}")
    return True


# --- DeepFilterNet3 (optional, higher-quality denoise backend) ---
# Runs the official standalone `deep-filter` binary (DFN3 model built in); see
# deepfilter_bin.py for how it is located or downloaded.
DENOISE_BACKEND_RNNOISE = "RNNoise (fast)"
DENOISE_BACKEND_DFN3 = "DeepFilterNet3 (higher quality, slower)"
DENOISE_BACKENDS = [DENOISE_BACKEND_RNNOISE, DENOISE_BACKEND_DFN3]

_DFN_PAD_SECONDS = 0.1  # > model delay (30 ms) + one hop, so no speech is cut off at the end


def _apply_deepfilternet_in_place(wav_output_path):
    """
    Denoise wav_output_path with DeepFilterNet3, preserving path, sample rate
    and exact length. Returns False if the binary is unavailable; raises on
    processing errors.
    """
    exe = _find_or_fetch_deep_filter()
    if not exe:
        return False

    info = sf.info(wav_output_path)
    original_sr, original_frames = info.samplerate, info.frames
    src = os.path.abspath(wav_output_path)
    tmp_back = os.path.splitext(src)[0] + "_dfn.wav"

    print("[DENOISE] Running DeepFilterNet3…")
    with tempfile.TemporaryDirectory(prefix="dfn_") as td:
        dfn_in = os.path.join(td, "in.wav")
        out_dir = os.path.join(td, "out")
        # 48 kHz mono s16 (the model's native rate), padded so the delay-compensated
        # output still covers the whole input.
        subprocess.run([
            "ffmpeg", "-y", "-loglevel", "error", "-i", src,
            "-af", f"aformat=channel_layouts=mono,aresample=48000,apad=pad_dur={_DFN_PAD_SECONDS}",
            "-c:a", "pcm_s16le", dfn_in,
        ], check=True)
        # -D trims the model's STFT + lookahead delay so the output lines up with the input.
        res = subprocess.run([exe, "-D", "-o", out_dir, dfn_in], capture_output=True, text=True)
        dfn_out = os.path.join(out_dir, "in.wav")
        if res.returncode != 0 or not os.path.isfile(dfn_out):
            raise RuntimeError(f"deep-filter exited {res.returncode}: {(res.stderr or res.stdout).strip()[-500:]}")
        try:
            subprocess.run([
                "ffmpeg", "-y", "-loglevel", "error", "-i", dfn_out,
                "-af", f"aresample={original_sr},atrim=end_sample={original_frames}",
                "-ac", "1", tmp_back,
            ], check=True)
            os.replace(tmp_back, src)
        finally:
            if os.path.exists(tmp_back):
                try:
                    os.remove(tmp_back)
                except Exception:
                    pass
    print(f"[DENOISE] Denoised in-place: {wav_output_path}")
    return True


def _denoise_rnnoise_in_place(wav_output_path):
    """
    Denoise wav_output_path with RNNoise. Tries ffmpeg arnndn first and falls
    back to pyrnnoise. Returns the name of the backend used, or None on failure.
    """
    try:
        if _apply_arnndn_in_place(wav_output_path):
            return "ffmpeg arnndn"
    except Exception as e:
        print(f"[DENOISE] ffmpeg arnndn failed: {e}")

    if not _PYRNNOISE_AVAILABLE:
        print("[DENOISE] pyrnnoise not installed; no fallback available.")
        return None
    print("[DENOISE] Falling back to pyrnnoise.")
    if _apply_pyrnnoise_in_place(wav_output_path):
        return "pyrnnoise"
    return None


def _denoise_in_place(wav_output_path, backend=DENOISE_BACKEND_RNNOISE):
    """
    Denoise wav_output_path with the chosen backend. DeepFilterNet3 falls back
    to RNNoise if its binary is unavailable or fails. Returns the name of the
    backend actually used, or None if denoising failed.
    """
    if backend == DENOISE_BACKEND_DFN3:
        try:
            if _apply_deepfilternet_in_place(wav_output_path):
                return "DeepFilterNet3"
        except Exception as e:
            print(f"[DENOISE] DeepFilterNet3 failed: {e}")
        print("[DENOISE] Falling back to RNNoise.")
    return _denoise_rnnoise_in_place(wav_output_path)


def _convert_to_pcm48k_mono(input_wav, output_wav, sr=48000):
    """
    Convert to 48kHz, mono, s16 PCM for RNNoise (pyrnnoise) best compatibility.
    """
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error", "-i", input_wav,
        "-ac", "1", "-ar", str(sr), "-sample_fmt", "s16", output_wav
    ], check=True)


def _run_pyrnnoise(input_wav, output_wav):
    """
    Denoise input_wav with the pyrnnoise Python API.
    (The bundled 'denoise' CLI is broken in pyrnnoise 0.4.x, so it isn't used.)
    """
    if not _PYRNNOISE_AVAILABLE:
        print("[DENOISE] pyrnnoise not available; skipping.")
        return False

    print("[DENOISE] Running pyrnnoise (RNNoise)…")
    data, rate = sf.read(input_wav, dtype="int16", always_2d=True)
    denoiser = pyrnnoise.RNNoise(rate)
    # denoise_chunk expects (channels, samples) and yields (speech_prob, frame) pairs
    frames = [frame for _, frame in denoiser.denoise_chunk(data.T, partial=True)]
    denoised = np.concatenate(frames, axis=-1)
    sf.write(output_wav, denoised.T, rate)
    print(f"[DENOISE] Saved: {output_wav}")
    return True


def _apply_pyrnnoise_in_place(wav_output_path):
    """
    Denoise wav_output_path with RNNoise, preserving the original path.
    Converts to 48k mono s16 for processing, then converts back to the original sample rate.
    """
    try:
        original_sr = librosa.get_samplerate(wav_output_path)
    except Exception:
        # Fallback if librosa can't read it
        original_sr = None

    tmp_48kmono = wav_output_path.replace(".wav", "_48kmono.wav")
    tmp_dn = wav_output_path.replace(".wav", "_dn.wav")
    tmp_back = wav_output_path.replace(".wav", "_dn_resamp.wav")

    try:
        _convert_to_pcm48k_mono(wav_output_path, tmp_48kmono)
        ok = _run_pyrnnoise(tmp_48kmono, tmp_dn)
        if not ok:
            return False

        # Convert back to original sample rate (if known), keep mono
        if original_sr:
            subprocess.run([
                "ffmpeg", "-y", "-loglevel", "error", "-i", tmp_dn, "-ar", str(original_sr), "-ac", "1", tmp_back
            ], check=True)
            os.replace(tmp_back, wav_output_path)
        else:
            # If we don't know SR, just adopt the denoised file
            os.replace(tmp_dn, wav_output_path)

        print(f"[DENOISE] Denoised in-place: {wav_output_path}")
        return True
    except Exception as e:
        print(f"[DENOISE] RNNoise failed: {e}")
        return False
    finally:
        for p in [tmp_48kmono, tmp_dn, tmp_back]:
            try:
                if os.path.exists(p):
                    os.remove(p)
            except Exception:
                pass
