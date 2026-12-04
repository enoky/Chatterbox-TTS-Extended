"""WAV I/O, pauses between chunks, loudness normalization and Auto-Editor."""
import os
import shutil
import subprocess

import numpy as np
import torch
import soundfile as sf
import ffmpeg

from .runtime import CONSOLE_PROGRESS
from .denoise import _denoise_in_place


# ---- Pauses between chunks and paragraphs ----
GAP_TRIM_THRESHOLD_DB = -45.0   # frames quieter than this (dBFS RMS) count as silence at chunk edges
GAP_TRIM_PAD_SECONDS = 0.03     # audio kept past the last/first audible frame, so word endings aren't clipped
GAP_TRIM_FRAME_SECONDS = 0.01

def boundary_gaps(chunk_indices, paragraph_ends, sentence_gap, paragraph_gap):
    """
    Pause (seconds) to put between each pair of consecutive chunks in chunk_indices
    (the chunks that produced audio, in order). A boundary gets the paragraph pause
    if any chunk from the earlier one up to (not including) the later one ends a
    paragraph, so a paragraph break isn't lost when a chunk produced no audio.
    0 means "leave the natural pause".
    """
    gaps = []
    for a, b in zip(chunk_indices, chunk_indices[1:]):
        crosses_paragraph = any(paragraph_ends[i] for i in range(a, b))
        gaps.append(paragraph_gap if crosses_paragraph else sentence_gap)
    return gaps

def _audible_bounds(wav, sr, threshold_db=GAP_TRIM_THRESHOLD_DB):
    """Return (first, last) sample bounds of the audible part of a 1-D wav, or None if silent."""
    frame = max(1, int(sr * GAP_TRIM_FRAME_SECONDS))
    n_frames = len(wav) // frame
    if n_frames == 0:
        return None
    frames = wav[:n_frames * frame].reshape(n_frames, frame)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    loud = np.nonzero(rms > 10 ** (threshold_db / 20))[0]
    if loud.size == 0:
        return None
    return loud[0] * frame, min(len(wav), (loud[-1] + 1) * frame)

def trim_chunk_edges(wav, sr, trim_start, trim_end):
    """
    Remove leading and/or trailing silence from a 1-D wav, keeping a short pad
    and a fade so the cut is inaudible. A silent wav is returned unchanged.
    """
    if not (trim_start or trim_end):
        return wav
    bounds = _audible_bounds(wav, sr)
    if bounds is None:
        return wav
    pad = int(sr * GAP_TRIM_PAD_SECONDS)
    start = max(0, bounds[0] - pad) if trim_start else 0
    end = min(len(wav), bounds[1] + pad) if trim_end else len(wav)
    out = np.array(wav[start:end], dtype=np.float32, copy=True)
    fade = min(pad, len(out) // 2)
    if fade > 0:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        if trim_start and start > 0:
            out[:fade] *= ramp
        if trim_end and end < len(wav):
            out[-fade:] *= ramp[::-1]
    return out

# ---- Trailing noise after the last spoken word ----
# Audible audio lasting longer than this past the end of the last word Whisper
# heard counts as trailing noise. On clean Chatterbox chunks that tail measured
# 0.1-0.4 s (median 0.2 s): Whisper ends words early and the word decays.
TAIL_MAX_SECONDS = 0.5
TAIL_CUT_FADE_SECONDS = 0.015

def trailing_audio_seconds(wav, sr, speech_end):
    """Seconds of audible audio in a 1-D wav after speech_end (seconds); 0 if none."""
    bounds = _audible_bounds(np.asarray(wav), sr)
    if bounds is None:
        return 0.0
    return max(0.0, bounds[1] / sr - speech_end)

def cut_trailing_noise(wav, sr, speech_end, window=TAIL_MAX_SECONDS):
    """
    Cut a 1-D wav at the quietest point within `window` seconds after speech_end,
    with a short fade-out, dropping the noise that follows the last word. The
    window covers Whisper ending a word early; the quietest point there is
    usually the pause between the word and the noise.
    """
    wav = np.asarray(wav, dtype=np.float32)
    frame = max(1, int(sr * GAP_TRIM_FRAME_SECONDS))
    start = min(len(wav), max(0, int(speech_end * sr)))
    stop = min(len(wav), start + int(window * sr))
    n_frames = (stop - start) // frame
    if n_frames == 0:
        cut = start
    else:
        frames = wav[start:start + n_frames * frame].reshape(n_frames, frame)
        rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
        smoothed = np.convolve(rms, np.ones(3) / 3, mode="same")  # ignore single-frame dips
        cut = start + int(np.argmin(smoothed)) * frame + frame // 2
    out = np.array(wav[:cut], copy=True)
    fade = min(int(sr * TAIL_CUT_FADE_SECONDS), len(out))
    if fade > 0:
        out[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return out

def join_with_gaps(wavs, gaps, sr):
    """
    Concatenate 1-D wavs. gaps[i] is the pause in seconds between wavs[i] and
    wavs[i+1]: > 0 trims the silence at both sides of that boundary and inserts
    exactly that much silence; 0 joins the chunks as they are.
    """
    assert len(gaps) == max(0, len(wavs) - 1)
    pieces = []
    for i, wav in enumerate(wavs):
        trim_start = i > 0 and gaps[i - 1] > 0
        trim_end = i < len(gaps) and gaps[i] > 0
        pieces.append(trim_chunk_edges(np.asarray(wav, dtype=np.float32), sr, trim_start, trim_end))
        if i < len(gaps) and gaps[i] > 0:
            pieces.append(np.zeros(int(round(gaps[i] * sr)), dtype=np.float32))
    if not pieces:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(pieces)

def normalize_with_ffmpeg(input_wav, output_wav, method="ebu", i=-24, tp=-2, lra=7):
    if method == "ebu":
        loudnorm = f"loudnorm=I={i}:TP={tp}:LRA={lra}"
        # loudnorm upsamples to 192 kHz internally; write back at the original rate
        (
            ffmpeg
            .input(input_wav)
            .output(output_wav, af=loudnorm, ar=sf.info(input_wav).samplerate)
            .overwrite_output()
            .run(quiet=True)
        )
    elif method == "peak":
        (
            ffmpeg
            .input(input_wav)
            .output(output_wav, af="alimiter=limit=-2dB")
            .overwrite_output()
            .run(quiet=True)
        )

    else:
        raise ValueError("Unknown normalization method.")
    os.replace(output_wav, input_wav)


def _auto_editor_file(src, dst, threshold, margin):
    """
    Trim silences in src with auto-editor and write the mono result to dst
    (dst may be src). Raises on failure.
    """
    base = os.path.splitext(os.path.abspath(dst))[0]
    stereo_input = base + "_ae_stereo.wav"
    cleaned_output = base + "_cleaned.wav"
    try:
        # auto-editor 29.x renders mono WAVs at double speed padded with silence,
        # so feed it a stereo copy and downmix the result back to mono.
        subprocess.run([
            "ffmpeg", "-y", "-loglevel", "error", "-i", src, "-ac", "2", stereo_input
        ], check=True)
        subprocess.run([
            "auto-editor",
            "--edit", f"audio:threshold={threshold}",
            "--margin", f"{margin}s",
            "--no-open",  # don't launch the default media player
            *([] if CONSOLE_PROGRESS else ["--progress", "none"]),
            stereo_input,
            "-o", cleaned_output
        ], check=True)
        if not os.path.exists(cleaned_output):
            raise RuntimeError("auto-editor produced no output file")
        subprocess.run([
            "ffmpeg", "-y", "-loglevel", "error", "-i", cleaned_output, "-ac", "1", dst
        ], check=True)
    finally:
        for p in [stereo_input, cleaned_output]:
            try:
                if os.path.exists(p):
                    os.remove(p)
            except Exception:
                pass


def postprocess_chunk_for_gaps(chunk_path, work_path, use_denoise, denoise_backend,
                               use_auto_editor, ae_threshold, ae_margin, keep_pre_ae=False):
    """
    Denoise and Auto-Editor one chunk on its own, for when pauses are inserted
    between chunks afterwards (run on the joined file, Auto-Editor would cut the
    inserted pauses back down to its margin). Returns (pre_ae, final) as 1-D
    float32 arrays; pre_ae is None unless keep_pre_ae and Auto-Editor ran.
    A failing step is logged and skipped.
    """
    shutil.copyfile(chunk_path, work_path)
    try:
        if use_denoise:
            try:
                if not _denoise_in_place(work_path, denoise_backend):
                    print(f"\033[33m[WARNING] Denoise unavailable or failed for {chunk_path}; continuing without it.\033[0m")
            except Exception as e:
                print(f"[ERROR] Denoise failed for {chunk_path}: {e}")
        pre_ae = None
        if use_auto_editor:
            if keep_pre_ae:
                pre_ae = load_wav(work_path)[0][0].numpy()
            try:
                _auto_editor_file(work_path, work_path, ae_threshold, ae_margin)
            except Exception as e:
                print(f"[ERROR] Auto-editor failed for {chunk_path}: {e}")
        return pre_ae, load_wav(work_path)[0][0].numpy()
    finally:
        try:
            if os.path.exists(work_path):
                os.remove(work_path)
        except Exception:
            pass


def get_wav_duration(path):
    try:
        return sf.info(path).duration
    except Exception as e:
        print(f"[ERROR] Reading WAV duration failed: {e}")
        return float('inf')

# torchaudio>=2.9 routes save/load through TorchCodec, which needs FFmpeg shared DLLs.
# Use soundfile instead so WAV I/O works without them.
def save_wav(path, wav, sr):
    """Save a (channels, samples) tensor to a WAV file."""
    sf.write(path, wav.detach().cpu().float().numpy().T, sr)

def load_wav(path):
    """Load a WAV file as a (channels, samples) float32 tensor and its sample rate."""
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    return torch.from_numpy(data.T.copy()), sr
