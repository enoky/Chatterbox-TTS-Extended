import os
import sys

# Console progress output ([PROGRESS] lines, tqdm bars, model-download bars, auto-editor's bar)
# redraws in place in a terminal, but a Jupyter cell prints every refresh as a new line and floods.
# The notebook launchers pass --no-console-progress; running inside a Jupyter kernel turns it off
# too. The web UI's progress bar is unaffected. The env vars must be set before tqdm and
# huggingface_hub are imported, since both read them at import time.
CONSOLE_PROGRESS = not (
    "--no-console-progress" in sys.argv[1:]
    or os.environ.get("CHATTERBOX_CONSOLE_PROGRESS", "").strip().lower() in ("0", "false", "no", "off")
    or "ipykernel" in sys.modules
)
if not CONSOLE_PROGRESS:
    os.environ.setdefault("TQDM_DISABLE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import random
import numpy as np
import torch
import re
import datetime
import torchaudio
import gradio as gr
from starlette.middleware import Middleware
import spaces
import subprocess
from pydub import AudioSegment
import ffmpeg
import librosa
import string
import difflib
import time
import gc
from chatterbox.src.chatterbox.tts import ChatterboxTTS
from concurrent.futures import ThreadPoolExecutor, as_completed
import whisper
import nltk
from nltk.tokenize import sent_tokenize


def _add_cuda12_runtime_paths():
    """Make pip-installed CUDA 12 libs (nvidia-cublas-cu12) visible to CTranslate2.

    faster-whisper's CTranslate2 needs cuBLAS 12, while torch may ship a different
    CUDA major (e.g. cu132 wheels bundle cublas64_13 only).
    """
    import glob, site, sys
    roots = [os.path.join(sp, "nvidia") for sp in site.getsitepackages() + [site.getusersitepackages()]]
    if sys.platform == "win32":
        for root in roots:
            for d in glob.glob(os.path.join(root, "*", "bin")):
                try:
                    os.add_dll_directory(d)
                except OSError:
                    continue
                os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
    elif sys.platform.startswith("linux"):
        import ctypes
        for root in roots:
            for lib in ("libcublasLt.so.12", "libcublas.so.12"):
                for f in glob.glob(os.path.join(root, "cublas", "lib", lib)):
                    try:
                        ctypes.CDLL(f, mode=ctypes.RTLD_GLOBAL)
                    except OSError:
                        pass


_add_cuda12_runtime_paths()
try:
    from faster_whisper import WhisperModel as FasterWhisperModel
    _FASTER_WHISPER_AVAILABLE = True
except Exception as _fw_err:
    print(f"[WARN] faster-whisper unavailable ({_fw_err}); OpenAI Whisper will be used instead.")
    FasterWhisperModel = None
    _FASTER_WHISPER_AVAILABLE = False
import json
import csv
import argparse
import soundfile as sf
import inspect, traceback
from chatterbox.src.chatterbox.vc import ChatterboxVC
import tempfile
import shutil
from deepfilter_bin import find_or_fetch_deep_filter as _find_or_fetch_deep_filter
try:
    import pyrnnoise
    _PYRNNOISE_AVAILABLE = True
except Exception:
    _PYRNNOISE_AVAILABLE = False


SETTINGS_PATH = "settings.json"
#THIS IS THE START
def load_settings():
    if os.path.exists(SETTINGS_PATH):
        with open(SETTINGS_PATH, "r", encoding="utf-8") as f:
            try:
                data = json.load(f)
                d = default_settings()
                d.update(data)
                return d
            except Exception:
                return default_settings()
    else:
        return default_settings()

def save_settings(mapping):
    # Ensure "whisper_model_dropdown" is always saved as the label, not code
    whisper_model_map = {
        "tiny (~1 GB VRAM OpenAI / ~0.5 GB faster-whisper)": "tiny",
        "base (~1.2–2 GB OpenAI / ~0.7–1 GB faster-whisper)": "base",
        "small (~2–3 GB OpenAI / ~1.2–1.7 GB faster-whisper)": "small",
        "medium (~5–8 GB OpenAI / ~2.5–4.5 GB faster-whisper)": "medium",
        "large (~10–13 GB OpenAI / ~4.5–6.5 GB faster-whisper)": "large"
    }
    v = mapping.get("whisper_model_dropdown", "")
    if v not in whisper_model_map:
        label = next((k for k, code in whisper_model_map.items() if code == v), v)
        mapping["whisper_model_dropdown"] = label

    # --- Add the extra "per-generation" fields for full compatibility ---
    if "input_basename" not in mapping:
        mapping["input_basename"] = "text_input_"
    if "audio_prompt_path_input" not in mapping:
        mapping["audio_prompt_path_input"] = None
    if "generation_time" not in mapping:
        import datetime
        mapping["generation_time"] = datetime.datetime.now().isoformat()
    if "output_audio_files" not in mapping:
        mapping["output_audio_files"] = []

    with open(SETTINGS_PATH, "w", encoding="utf-8") as f:
        json.dump(mapping, f, indent=2, ensure_ascii=False)
        
def save_settings_csv(settings_dict, output_audio_files, csv_path):
    """
    Save a dict of settings and a list of output audio files to a one-row CSV.
    """
    # Prepare a flattened settings dict for CSV
    flat_settings = {}
    for k, v in settings_dict.items():
        if isinstance(v, (list, tuple)):
            flat_settings[k] = '|'.join(map(str, v))
        else:
            flat_settings[k] = v
    flat_settings['output_audio_files'] = '|'.join(output_audio_files)
    with open(csv_path, "w", newline='', encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(flat_settings.keys()))
        writer.writeheader()
        writer.writerow(flat_settings)

def save_settings_json(settings_dict, json_path):
    """
    Save the settings dict as a JSON file.
    """
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(settings_dict, f, indent=2, ensure_ascii=False)
        
        
# === VC TAB (NEW) ===

VC_MODEL = None  # Reuse the global DEVICE defined earlier

def get_or_load_vc_model():
    global VC_MODEL
    if VC_MODEL is None:
        VC_MODEL = ChatterboxVC.from_pretrained(DEVICE)
    return VC_MODEL



def voice_conversion(input_audio_path, target_voice_audio_path, chunk_sec=60, overlap_sec=0.1, disable_watermark=True, pitch_shift=0):
    vc_model = get_or_load_vc_model()
    model_sr = vc_model.sr

    wav, sr = sf.read(input_audio_path)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != model_sr:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=model_sr)
        sr = model_sr

    total_sec = len(wav) / model_sr

    if total_sec <= chunk_sec:
        wav_out = vc_model.generate(
            input_audio_path,
            target_voice_path=target_voice_audio_path,
            apply_watermark=not disable_watermark,
            pitch_shift=pitch_shift
        )
        out_wav = wav_out.squeeze(0).numpy()
        return model_sr, out_wav

    # chunking logic for long files
    chunk_samples = int(chunk_sec * model_sr)
    overlap_samples = int(overlap_sec * model_sr)
    step_samples = chunk_samples - overlap_samples

    out_chunks = []
    with tempfile.TemporaryDirectory(prefix="vc_chunk_") as tmpdir:
        for start in range(0, len(wav), step_samples):
            end = min(start + chunk_samples, len(wav))
            chunk = wav[start:end]
            temp_chunk_path = os.path.join(tmpdir, f"chunk_{start}_{end}.wav")
            sf.write(temp_chunk_path, chunk, model_sr)
            out_chunk = vc_model.generate(
                temp_chunk_path,
                target_voice_path=target_voice_audio_path,
                apply_watermark=not disable_watermark,
                pitch_shift=pitch_shift
            )
            out_chunk_np = out_chunk.squeeze(0).numpy()
            out_chunks.append(out_chunk_np)

    # Crossfade join as before...
    result = out_chunks[0]
    for i in range(1, len(out_chunks)):
        overlap = min(overlap_samples, len(out_chunks[i]), len(result))
        if overlap > 0:
            fade_out = np.linspace(1, 0, overlap)
            fade_in = np.linspace(0, 1, overlap)
            result[-overlap:] = result[-overlap:] * fade_out + out_chunks[i][:overlap] * fade_in
            result = np.concatenate([result, out_chunks[i][overlap:]])
        else:
            result = np.concatenate([result, out_chunks[i]])
    return model_sr, result

def default_settings():
    return {
        "text_input": """Three Rings for the Elven-kings under the sky,

Seven for the Dwarf-lords in their halls of stone,

Nine for Mortal Men doomed to die,

One for the Dark Lord on his dark throne

In the Land of Mordor where the Shadows lie.

One Ring to rule them all, One Ring to find them,

One Ring to bring them all and in the darkness bind them

In the Land of Mordor where the Shadows lie.""",
        "separate_files_checkbox": False,
        "export_format_checkboxes": ["flac", "mp3"],
        "disable_watermark_checkbox": True,
        "num_generations_input": 1,
        "num_candidates_slider": 3,
        "max_attempts_slider": 3,
        "bypass_whisper_checkbox": False,
        "whisper_model_dropdown": "medium (~5–8 GB OpenAI / ~2.5–4.5 GB faster-whisper)",
        "use_faster_whisper_checkbox": True,
        "enable_parallel_checkbox": True,
        "use_longest_transcript_on_fail_checkbox": True,
        "num_parallel_workers_slider": 4,
        "exaggeration_slider": 0.5,
        "cfg_weight_slider": 1.0,
        "temp_slider": 0.75,
        "seed_input": 0,
        "enable_batching_checkbox": False,
        "smart_batch_short_sentences_checkbox": True,
        "to_lowercase_checkbox": True,
        "normalize_spacing_checkbox": True,
        "fix_dot_letters_checkbox": True,
        "remove_reference_numbers_checkbox": True,
        "use_auto_editor_checkbox": False,
        "keep_original_checkbox": False,
        "threshold_slider": 0.06,
        "margin_slider": 0.2,
        "sentence_gap_slider": 0.0,
        "paragraph_gap_slider": 0.0,
        "normalize_audio_checkbox": False,
        "normalize_method_dropdown": "ebu",
        "normalize_level_slider": -24,
        "normalize_tp_slider": -2,
        "normalize_lra_slider": 7,
        "sound_words_field": "",
        "use_pyrnnoise_checkbox": False,
        "denoise_backend_dropdown": "RNNoise (fast)",
    }
        
settings = load_settings()        
# Download both punkt and punkt_tab if missing
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
#try:
#    nltk.data.find('tokenizers/punkt_tab')
#except LookupError:
#    nltk.download('punkt_tab')

os.environ["CUDA_LAUNCH_BLOCKING"] = "0"

# Select device: Apple Silicon GPU (MPS) if available, else fallback to CPU
if torch.cuda.is_available():
    DEVICE = "cuda"
elif torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"

print(f"🚀 Running on device: {DEVICE}")
# ---- Determinism (CUDA / PyTorch) ----
import os as _os, torch as _torch
_torch.backends.cudnn.benchmark = False
if hasattr(_torch.backends.cudnn, "deterministic"):
    _torch.backends.cudnn.deterministic = True
try:
    _torch.use_deterministic_algorithms(True, warn_only=True)
except Exception:
    pass
_os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":16:8")
if DEVICE == "cuda":
    _torch.backends.cuda.matmul.allow_tf32 = False
    _torch.backends.cudnn.allow_tf32 = False
# --------------------------------------

MODEL = None

def _free_vram():
    """
    Best-effort VRAM/RAM cleanup before (re)initializing heavy models.
    Safe to call on CPU-only systems.
    """
    # Collect first so tensors freed by GC are returned to the driver by empty_cache
    try:
        gc.collect()
    except Exception:
        pass
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass


def load_whisper_backend(model_name, use_faster_whisper, device):
    """
    Load Whisper with VRAM-friendly fallbacks:
      CUDA: try float16 -> int8_float16 -> int8 -> CPU int8
      non-CUDA: try int8 -> float32
    Falls back to OpenAI Whisper if faster-whisper can't be imported or loaded.
    """
    if use_faster_whisper and not _FASTER_WHISPER_AVAILABLE:
        print("[WARN] faster-whisper is not installed or failed to import; using OpenAI Whisper instead.")
        use_faster_whisper = False
    if use_faster_whisper:
        _free_vram()  # free memory before constructing Faster-Whisper
        if device == "cuda":
            candidates = [("cuda", "float16"), ("cuda", "int8_float16"), ("cuda", "int8")]
        else:
            candidates = [(device, "int8"), (device, "float32")]
        if device != "cpu":
            # Last resort when CTranslate2 can't use the GPU (e.g. cuBLAS 12 missing)
            candidates.append(("cpu", "int8"))

        last_err = None
        for dev, ct in candidates:
            try:
                if dev != device:
                    print(f"[WARN] faster-whisper can't run on {device} ({last_err}); falling back to CPU int8 (slower).")
                print(f"[DEBUG] Loading faster-whisper model: {model_name} (device={dev}, compute_type={ct})")
                model = FasterWhisperModel(model_name, device=dev, compute_type=ct)
                # CUDA libs (cuBLAS/cuDNN) load lazily, so run a tiny transcription to surface errors now
                list(model.transcribe(np.zeros(16000, dtype=np.float32))[0])
                return model
            except Exception as e:
                last_err = e
                print(f"[WARN] Failed loading faster-whisper ({dev}, {ct}): {e}")

        print(f"[WARN] Failed to load faster-whisper '{model_name}' (last error: {last_err}); using OpenAI Whisper instead.")
        use_faster_whisper = False
    if not use_faster_whisper:
        print(f"[DEBUG] Loading openai-whisper model: {model_name}")
        _free_vram()  # also free before OpenAI-whisper to reduce fragmentation
        return whisper.load_model(model_name, device=device)


def get_or_load_model():
    global MODEL
    if MODEL is None:
        print("Model not loaded, initializing...")
        MODEL = ChatterboxTTS.from_pretrained(DEVICE)
        if hasattr(MODEL, 'to') and str(MODEL.device) != DEVICE:
            MODEL.to(DEVICE)
        if hasattr(MODEL, "eval"):
            MODEL.eval()
        print(f"Model loaded on device: {getattr(MODEL, 'device', 'unknown')}")
    elif DEVICE != "cpu" and str(MODEL.device) != DEVICE:
        # Was parked in system RAM (e.g. during Whisper validation); bring it back
        restore_tts_model()
    return MODEL


def offload_tts_model():
    """Move the TTS model to system RAM to free VRAM (e.g. for Whisper)."""
    if MODEL is None or DEVICE == "cpu" or str(MODEL.device) == "cpu":
        return
    t0 = time.time()
    MODEL.to("cpu")
    _free_vram()
    print(f"\033[32m[DEBUG] TTS model offloaded to CPU RAM ({time.time() - t0:.1f}s).\033[0m")


def restore_tts_model():
    """Move the TTS model back to DEVICE after offload_tts_model()."""
    if MODEL is None or str(MODEL.device) == DEVICE:
        return
    t0 = time.time()
    MODEL.to(DEVICE)
    print(f"\033[32m[DEBUG] TTS model restored to {DEVICE} ({time.time() - t0:.1f}s).\033[0m")

try:
    get_or_load_model()
except Exception as e:
    print(f"CRITICAL: Failed to load model. Error: {e}")

def set_seed(seed: int):
    torch.manual_seed(seed)
    if DEVICE == "cuda":
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)

# Minimum Whisper fuzzy-match score for a candidate to pass validation. Used by
# both the first validation pass and the retry rounds.
WHISPER_PASS_THRESHOLD = 0.85


def derive_seed(base_seed: int, chunk_idx: int, cand_idx: int, attempt_idx: int,
                retry_round: int = 0) -> int:
    """
    Deterministically derive a 32-bit seed for each (chunk, candidate, attempt,
    retry round) from the user-supplied base seed. This avoids any use of global
    random().

    retry_round is 0 for the initial generation pass and 1, 2, ... for each
    Whisper retry round, so retries sample new audio instead of reproducing a
    candidate that already failed. Round 0 yields the same seeds as before this
    parameter existed, so first-pass output for a given seed is unchanged.
    """
    # use 64-bit mixing then clamp to 32-bit
    mix = (np.uint64(base_seed) * np.uint64(1000003)
           + np.uint64(chunk_idx) * np.uint64(10007)
           + np.uint64(cand_idx) * np.uint64(10009)
           + np.uint64(attempt_idx) * np.uint64(101)
           + np.uint64(retry_round) * np.uint64(7919))
    s = int(mix & np.uint64(0xFFFFFFFF))
    return s if s != 0 else 1


def normalize_whitespace(text: str) -> str:
    return re.sub(r'\s{2,}', ' ', text.strip())

def replace_letter_period_sequences(text: str) -> str:
    def replacer(match):
        cleaned = match.group(0).rstrip('.')
        letters = cleaned.split('.')
        return ' '.join(letters)
    return re.sub(r'\b(?:[A-Za-z]\.){2,}', replacer, text)
    
def remove_inline_reference_numbers(text):
    # Remove reference numbers after sentence-ending punctuation, but keep the punctuation
    pattern = r'([.!?,\"\'”’)\]])(\d+)(?=\s|$)'
    return re.sub(pattern, r'\1', text)


def split_into_sentences(text):
    # NLTK's Punkt tokenizer handles abbreviations and common English quirks
    return sent_tokenize(text)

def split_into_paragraphs(text):
    """Split text into paragraphs at blank lines (two or more line breaks)."""
    return [p for p in (part.strip() for part in re.split(r'\n\s*\n', text)) if p]

def split_long_sentence(sentence, max_len=300, seps=None):
    """
    Recursively split a sentence into chunks of <= max_len using a sequence of separators.
    Tries each separator in order, splitting further as needed.
    """
    if seps is None:
        seps = [';', ':', '-', ',', ' ']

    sentence = sentence.strip()
    if len(sentence) <= max_len:
        return [sentence]

    if not seps:
        # Fallback: force split every max_len chars
        return [sentence[i:i+max_len].strip() for i in range(0, len(sentence), max_len)]

    sep = seps[0]
    parts = sentence.split(sep)

    if len(parts) == 1:
        # Separator not found, try next separator
        return split_long_sentence(sentence, max_len, seps=seps[1:])

    # Now recursively process each part, joining separator back except for the first
    chunks = []
    current = parts[0].strip()
    for part in parts[1:]:
        candidate = (current + sep + part).strip()
        if len(candidate) > max_len:
            # Split current chunk further with the next separator
            chunks.extend(split_long_sentence(current.strip(), max_len, seps=seps[1:]))
            current = part.strip()
        else:
            current = candidate
    # Process the last current
    if current:
        if len(current) > max_len:
            chunks.extend(split_long_sentence(current.strip(), max_len, seps=seps[1:]))
        else:
            chunks.append(current.strip())

    return chunks

    # Fallback: force split every max_len chars
    #return [sentence[i:i+max_len].strip() for i in range(0, len(sentence), max_len)]

def group_sentences(sentences, max_chars=300):
    chunks = []
    current_chunk = []
    current_length = 0

    for sentence in sentences:
        if not sentence:
            print(f"\033[32m[DEBUG] Skipping empty sentence\033[0m")
            continue
        sentence = sentence.strip()
        sentence_len = len(sentence)

        print(f"\033[32m[DEBUG] Processing sentence: len={sentence_len}, content='\033[33m{sentence}...'\033[0m")

        if sentence_len > 300:
            print(f"\033[32m[DEBUG] Splitting overlong sentence of {sentence_len} chars\033[0m")
            for chunk in split_long_sentence(sentence, 300):
                if len(chunk) > max_chars:
                    # For extremely long non-breakable segments, just chunk them
                    for i in range(0, len(chunk), max_chars):
                        chunks.append(chunk[i:i+max_chars])
                else:
                    chunks.append(chunk)
            current_chunk = []
            current_length = 0
            continue  # Skip the rest of the loop for this sentence

        if sentence_len > max_chars:
            if current_chunk:
                chunks.append(" ".join(current_chunk))
                print(f"\033[32m[DEBUG] Finalized chunk: {' '.join(current_chunk)}...\033[0m")
            chunks.append(sentence)
            print(f"\033[32m[DEBUG] Added long sentence as chunk: {sentence}...\033[0m")
            current_chunk = []
            current_length = 0
        elif current_length + sentence_len + (1 if current_chunk else 0) <= max_chars:
            current_chunk.append(sentence)
            current_length += sentence_len + (1 if current_chunk else 0)
            print(f"\033[32m[DEBUG] Adding sentence to chunk: {sentence}...\033[0m")
        else:
            if current_chunk:
                chunks.append(" ".join(current_chunk))
                print(f"\033[32m[DEBUG] Finalized chunk: {' '.join(current_chunk)}...\033[0m")
            current_chunk = [sentence]
            current_length = sentence_len
            print(f"\033[32m[DEBUG] Starting new chunk with: {sentence}...\033[0m")

    if current_chunk:
        chunks.append(" ".join(current_chunk))
        print(f"\033[32m[DEBUG] Finalized final chunk: {' '.join(current_chunk)}...\033[0m")

    print(f"\033[32m[DEBUG] Total chunks created: {len(chunks)}\033[0m")
    for i, chunk in enumerate(chunks):
        print(f"\033[32m[DEBUG] Chunk {i}: len={len(chunk)}, content='\033[33m{chunk}...'\033[0m")

    return chunks

def smart_append_short_sentences(sentences, max_chars=300):
    new_groups = []
    i = 0
    while i < len(sentences):
        current = sentences[i].strip()
        if len(current) >= 20:
            new_groups.append(current)
            i += 1
        else:
            appended = False
            if i + 1 < len(sentences):
                next_sentence = sentences[i + 1].strip()
                if len(current + " " + next_sentence) <= max_chars:
                    new_groups.append(current + " " + next_sentence)
                    i += 2
                    appended = True
            if not appended and new_groups:
                if len(new_groups[-1] + " " + current) <= max_chars:
                    new_groups[-1] += " " + current
                    i += 1
                    appended = True
            if not appended:
                new_groups.append(current)
                i += 1
    return new_groups

def enforce_min_chunk_length(chunks, min_len=20, max_len=300):
    out = []
    i = 0
    while i < len(chunks):
        current = chunks[i].strip()
        if len(current) >= min_len or i == len(chunks) - 1:
            out.append(current)
            i += 1
        else:
            # Try to merge with the next chunk if possible
            if i + 1 < len(chunks):
                merged = current + " " + chunks[i + 1]
                if len(merged) <= max_len:
                    out.append(merged)
                    i += 2
                else:
                    out.append(current)
                    i += 1
            else:
                out.append(current)
                i += 1
    return out

def group_into_chunks(sentences, enable_batching, smart_batch_short_sentences):
    """Turn a list of sentences into the text chunks that are generated one by one."""
    if enable_batching:
        groups = group_sentences(sentences, max_chars=300)
        if smart_batch_short_sentences:
            groups = enforce_min_chunk_length(groups)
        return groups
    if smart_batch_short_sentences:
        return enforce_min_chunk_length(smart_append_short_sentences(sentences))
    return sentences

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

# RNNoise model for ffmpeg's arnndn filter ("somnolent-hogwash" from
# GregorR/rnnoise-models: speech signal, recording noise).
_RNNOISE_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "rnnoise_models", "sh.rnnn"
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

def normalize_for_compare_all_punct(text):
    text = re.sub(r'[–—-]', ' ', text)
    text = re.sub(rf"[{re.escape(string.punctuation)}]", '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.lower().strip()

def fuzzy_match(text1, text2, threshold=0.85):
    t1 = normalize_for_compare_all_punct(text1)
    t2 = normalize_for_compare_all_punct(text2)
    seq = difflib.SequenceMatcher(None, t1, t2)
    return seq.ratio() >= threshold

def parse_sound_word_field(user_input):
    # Accepts comma or newline separated, allows 'sound=>replacement'
    lines = [l.strip() for l in user_input.split('\n') if l.strip()]
    result = []
    for line in lines:
        if '=>' in line:
            pattern, replacement = line.split('=>', 1)
            result.append((pattern.strip(), replacement.strip()))
        else:
            result.append((line, ''))  # Remove (replace with empty string)
    return result

def smart_remove_sound_words(text, sound_words):
    for pattern, replacement in sound_words:
        if replacement:
            # 1. Handle possessive: "Baggins’" or "Baggins'" (optionally with s or S after apostrophe)
            text = re.sub(
                r'(?i)(%s)([’\']s?)' % re.escape(pattern),
                lambda m: replacement + "'s" if m.group(2) else replacement,
                text
            )
            # 2. Replace word in quotes
            text = re.sub(
                r'(["\'])%s(["\'])' % re.escape(pattern),
                lambda m: f"{m.group(1)}{replacement}{m.group(2)}",
                text,
                flags=re.IGNORECASE
            )
            # If pattern is a punctuation character (like dash), replace all
            if all(char in "-–—" for char in pattern.strip()):
                text = re.sub(re.escape(pattern), replacement, text)
            else:
                # 3. Replace as whole word (not in quotes)
                text = re.sub(
                    r'\b%s\b' % re.escape(pattern),
                    replacement,
                    text,
                    flags=re.IGNORECASE
                )
        else:
            # Remove only the pattern itself, not adjacent spaces
            text = re.sub(
                r'%s' % re.escape(pattern),
                '',
                text,
                flags=re.IGNORECASE
            )

    # --- Fix accidental joining of words caused by quote removal ---
    # Add a space if a letter is next to a letter and was separated by removed quote
    #text = re.sub(r'(\w)([’\'"“”‘’])(\w)', r'\1 \3', text)
    # Add a space between lowercase and uppercase, likely joined words (e.g., rainbowPride)
    text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)

    # --- Clean up doubled-up commas and extra spaces ---
    text = re.sub(r'([,\s]+,)+', ',', text)
    text = re.sub(r',\s*,+', ',', text)
    text = re.sub(r'\s{2,}', ' ', text)
    text = re.sub(r'(\s+,|,\s+)', ', ', text)
    text = re.sub(r'(^|[\.!\?]\s*),+', r'\1', text)
    text = re.sub(r',+\s*([\.!\?])', r'\1', text)
    return text.strip()


def whisper_check_mp(candidate_path, target_text, whisper_model, use_faster_whisper=False):
    import difflib
    import re
    import string
    import os

    try:
        print(f"\033[32m[DEBUG] Whisper checking: {candidate_path}\033[0m")
        # load_whisper_backend may have fallen back to OpenAI Whisper
        use_faster_whisper = _FASTER_WHISPER_AVAILABLE and isinstance(whisper_model, FasterWhisperModel)
        if use_faster_whisper:
            # Decode ourselves: faster-whisper's PyAV loader breaks with newer `av` releases
            audio, _ = librosa.load(candidate_path, sr=16000, mono=True)
            segments, info = whisper_model.transcribe(audio)
            transcribed = "".join([seg.text for seg in segments]).strip().lower()
        else:
            result = whisper_model.transcribe(candidate_path)
            transcribed = result['text'].strip().lower()
        print(f"\033[32m[DEBUG] Whisper transcription: '\033[33m{transcribed}' for candidate '{os.path.basename(candidate_path)}'\033[0m")
        score = difflib.SequenceMatcher(
            None,
            normalize_for_compare_all_punct(transcribed),
            normalize_for_compare_all_punct(target_text.strip().lower())
        ).ratio()
        print(f"\033[32m[DEBUG] Score: {score:.3f} (target: '\033[33m{target_text}')\033[0m")
        return (candidate_path, score, transcribed)
    except Exception as e:
        print(f"[ERROR] Whisper transcription failed for {candidate_path}: {e}")
        return (candidate_path, 0.0, f"ERROR: {e}")
        
        
# ----- STOP & PROGRESS -----
import threading
from chatterbox.src.chatterbox.models.t3 import t3 as t3_module
from chatterbox.src.chatterbox.models.t3.t3 import GenerationInterrupted

_stop_event = threading.Event()
# Let the model's sampling loop abort mid-chunk when Stop is pressed.
t3_module.stop_check = _stop_event.is_set


class GenerationStopped(BaseException):
    """Raised in the main generation flow when the user presses Stop.

    Derives from BaseException so the many `except Exception` blocks don't swallow it.
    """


def check_stop():
    if _stop_event.is_set():
        raise GenerationStopped()


def request_stop():
    _stop_event.set()
    print("\033[33m[STOP] Stop requested; interrupting generation...\033[0m")
    return "⏹ Stopping… interrupting the current step."


def _fmt_secs(secs):
    secs = int(max(0, secs))
    m, s = divmod(secs, 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h}h{m:02d}m{s:02d}s"
    return f"{m}m{s:02d}s" if m else f"{s}s"


class ProgressTracker:
    """Maps per-stage progress onto one overall Gradio progress bar (with ETA) and the console.

    Overall = (job + (generation + stage fraction) / generations) / jobs, where a job is one
    text file in "separate files" mode, or the whole input otherwise.
    """

    def __init__(self, progress=None, num_jobs=1):
        self.progress = progress
        self.num_jobs = max(1, num_jobs)
        self.job_index = 0
        self.job_label = ""
        self.num_generations = 1
        self.start_time = time.time()
        self.overall = 0.0

    def start_job(self, job_index, num_generations, label=""):
        self.job_index = job_index
        self.num_generations = max(1, int(num_generations))
        self.job_label = label

    def update(self, gen_index, stage_start, stage_end, done, total, desc):
        stage_frac = stage_start + (stage_end - stage_start) * (done / total if total else 1.0)
        overall = (self.job_index + (gen_index + stage_frac) / self.num_generations) / self.num_jobs
        self.overall = min(max(overall, 0.0), 1.0)
        parts = []
        if self.num_jobs > 1:
            parts.append(f"File {self.job_index + 1}/{self.num_jobs}" + (f" ({self.job_label})" if self.job_label else ""))
        if self.num_generations > 1:
            parts.append(f"Gen {gen_index + 1}/{self.num_generations}")
        parts.append(desc)
        self._emit(" · ".join(parts))

    def message(self, desc):
        """Change the description without moving the bar (e.g. while loading a model)."""
        self._emit(desc)

    def _emit(self, desc):
        elapsed = time.time() - self.start_time
        timing = f"elapsed {_fmt_secs(elapsed)}"
        if self.overall > 0.02:
            timing += f", ~{_fmt_secs(elapsed / self.overall - elapsed)} left"
        if self.progress is not None:
            self.progress(self.overall, desc=f"{desc} ({timing})")
        if CONSOLE_PROGRESS:
            print(f"\033[36m[PROGRESS] {self.overall * 100:5.1f}% {desc} ({timing})\033[0m")


def process_one_chunk(
    model, sentence_group, idx, gen_index, this_seed,
    audio_prompt_path_input, exaggeration_input, temperature_input, cfgw_input,
    disable_watermark, num_candidates_per_chunk, max_attempts_per_candidate,
    bypass_whisper_checking,
    retry_attempt_number=1
):
    candidates = []
    try:
        if not sentence_group.strip():
            print(f"\033[32m[DEBUG] Skipping empty sentence group at index {idx}\033[0m")
            return (idx, candidates)
        if len(sentence_group) > 300:
            print(f"\033[33m[WARNING] Very long sentence group at index {idx} (len={len(sentence_group)}); proceeding anyway.\033[0m")

        print(f"\033[32m[DEBUG] Processing group {idx}: len={len(sentence_group)}:\033[33m {sentence_group}\033[0m")

        for cand_idx in range(num_candidates_per_chunk):
            for attempt in range(max_attempts_per_candidate):
                candidate_seed = derive_seed(this_seed, idx, cand_idx, attempt)
                set_seed(candidate_seed)
                try:
                    print(f"\033[32m[DEBUG] Generating candidate {cand_idx+1} attempt {attempt+1} for chunk {idx}...\033[0m")
#                    print(f"[TTS DEBUG] audio_prompt_path passed: {audio_prompt_path_input!r}")
                    wav = model.generate(
                        sentence_group,
                        audio_prompt_path=audio_prompt_path_input,
                        exaggeration=min(exaggeration_input, 1.0),
                        temperature=temperature_input,
                        cfg_weight=cfgw_input,
                        apply_watermark=not disable_watermark
                    )
                    

                    candidate_path = f"temp/gen{gen_index+1}_chunk_{idx:03d}_cand_{cand_idx+1}_try{retry_attempt_number}_seed{candidate_seed}.wav"
                    save_wav(candidate_path, wav, model.sr)
                    for _ in range(10):
                        if os.path.exists(candidate_path) and os.path.getsize(candidate_path) > 1024:
                            break
                        time.sleep(0.05)
                    duration = get_wav_duration(candidate_path)
                    print(f"\033[32m[DEBUG] Saved candidate {cand_idx+1}, attempt {attempt+1}, duration={duration:.3f}s: {candidate_path}\033[0m")
                    candidates.append({
                        'path': candidate_path,
                        'duration': duration,
                        'sentence_group': sentence_group,
                        'cand_idx': cand_idx,
                        'attempt': attempt,
                        'seed': candidate_seed,
                    })
                    break
                except Exception as e:
                    print(f"[ERROR] Candidate {cand_idx+1} generation attempt {attempt+1} failed: {e}")
    except Exception as exc:
        print(f"[ERROR] Exception in chunk {idx}: {exc}")
    return (idx, candidates)

def process_one_chunk_deterministic(
    model, sentence_group, idx, gen_index, this_seed,
    audio_prompt_path_input, exaggeration_input, temperature_input, cfgw_input,
    disable_watermark, num_candidates_per_chunk, max_attempts_per_candidate,
    bypass_whisper_checking,
    retry_attempt_number=1
):
    """
    Deterministic per-chunk generation that does NOT mutate global RNG.
    - If model.generate supports `generator`, use a per-call torch.Generator.
    - Else, fallback to a forked RNG scope + manual seeds (still thread-local).
    Also logs full tracebacks on failure so we can see the exact cause.
    """
    import inspect, traceback

    candidates = []
    try:
        if not sentence_group.strip():
            print(f"\033[32m[DEBUG] Skipping empty sentence group at index {idx}\033[0m")
            return (idx, candidates)
        if len(sentence_group) > 300:
            print(f"\033[33m[WARNING] Very long sentence group at index {idx} (len={len(sentence_group)}); proceeding anyway.\033[0m")

        print(f"\033[32m[DEBUG] [DET] Processing group {idx}: len={len(sentence_group)}:\033[33m {sentence_group}\033[0m")

        # Detect whether model.generate accepts a `generator` argument
        supports_generator = False
        try:
            sig = inspect.signature(model.generate)
            supports_generator = ("generator" in sig.parameters)
        except Exception:
            supports_generator = False

        model_device = str(getattr(model, "device", "cpu"))
        on_cuda = torch.cuda.is_available() and (model_device == "cuda")
        devices = [torch.cuda.current_device()] if on_cuda else []

        for cand_idx in range(num_candidates_per_chunk):
            for attempt in range(max_attempts_per_candidate):
                if _stop_event.is_set():
                    return (idx, candidates)
                candidate_seed = derive_seed(this_seed, idx, cand_idx, attempt,
                                             retry_round=retry_attempt_number - 1)
                print(f"\033[32m[DEBUG] [DET] Generating cand {cand_idx+1} attempt {attempt+1} for chunk {idx} (seed={candidate_seed}).\033[0m")

                try:
                    if supports_generator and (model_device != "mps"):
                        # Use a per-call generator on the matching device (CUDA→cuda, otherwise CPU)
                        gen_device = "cuda" if on_cuda else "cpu"
                        gen = torch.Generator(device=gen_device)
                        gen.manual_seed(int(candidate_seed) & 0xFFFFFFFFFFFFFFFF)

                        wav = model.generate(
                            sentence_group,
                            audio_prompt_path=audio_prompt_path_input,
                            exaggeration=min(exaggeration_input, 1.0),
                            temperature=temperature_input,
                            cfg_weight=cfgw_input,
                            apply_watermark=not disable_watermark,
                            generator=gen,  # isolated RNG
                        )
                    else:
                        # Fallback: fork RNG state locally and seed inside the scope
                        with torch.random.fork_rng(devices=devices, enabled=True):
                            torch.manual_seed(int(candidate_seed))
                            if on_cuda:
                                torch.cuda.manual_seed_all(int(candidate_seed))
                            wav = model.generate(
                                sentence_group,
                                audio_prompt_path=audio_prompt_path_input,
                                exaggeration=min(exaggeration_input, 1.0),
                                temperature=temperature_input,
                                cfg_weight=cfgw_input,
                                apply_watermark=not disable_watermark,
                            )

                    candidate_path = f"temp/gen{gen_index+1}_chunk_{idx:03d}_cand_{cand_idx+1}_try{retry_attempt_number}_seed{candidate_seed}.wav"
                    save_wav(candidate_path, wav, model.sr)

                    # Wait briefly for filesystem consistency
                    for _ in range(10):
                        if os.path.exists(candidate_path) and os.path.getsize(candidate_path) > 1024:
                            break
                        time.sleep(0.05)

                    duration = get_wav_duration(candidate_path)
                    print(f"\033[32m[DEBUG] [DET] Saved cand {cand_idx+1}, attempt {attempt+1}, duration={duration:.3f}s: {candidate_path}\033[0m")
                    candidates.append({
                        'path': candidate_path,
                        'duration': duration,
                        'sentence_group': sentence_group,
                        'cand_idx': cand_idx,
                        'attempt': attempt,
                        'seed': candidate_seed,
                    })

                    # Bypass mode only ever uses one candidate per chunk, so stop
                    # after the first successful one.
                    if bypass_whisper_checking and os.path.getsize(candidate_path) > 1024:
                        return (idx, candidates)
                    # Attempts only retry generation errors; this candidate
                    # succeeded, so move on to the next one.
                    break

                except GenerationInterrupted:
                    print(f"\033[33m[STOP] Chunk {idx} interrupted mid-generation.\033[0m")
                    return (idx, candidates)
                except Exception as e:
                    tb = traceback.format_exc()
                    print(f"[ERROR] Deterministic generation failed for chunk {idx}, cand {cand_idx+1}, attempt {attempt+1}: {e}\n{tb}")
                    # Continue to next attempt/candidate

    except Exception as e:
        tb = traceback.format_exc()
        print(f"[ERROR] process_one_chunk_deterministic failed for index {idx}: {e}\n{tb}")

    return (idx, candidates)





def generate_and_preview(*args, progress=None):
    _stop_event.clear()
    tracker = ProgressTracker(progress)
    start = time.time()
    try:
        output_paths = generate_batch_tts(*args, tracker=tracker)
    except Exception as e:
        traceback.print_exc()
        gr.Warning(f"Generation failed: {e}")
        return [], gr.update(choices=[], value=None), None, f"❌ Failed after {_fmt_secs(time.time() - start)}: {e}"
    audio_files = [p for p in output_paths if os.path.splitext(p)[1].lower() in [".wav", ".mp3", ".flac"]]
    dropdown_value = audio_files[0] if audio_files else None
    elapsed = _fmt_secs(time.time() - start)
    if _stop_event.is_set():
        status = f"⏹ Stopped after {elapsed}. {len(audio_files)} audio file(s) finished before stopping."
    elif not audio_files:
        status = f"⚠ Finished in {elapsed}, but no audio was produced. Check the console log."
    else:
        status = f"✅ Done in {elapsed}: {len(audio_files)} audio file(s)."
    return output_paths, gr.update(choices=audio_files, value=dropdown_value), dropdown_value, status
    

def update_audio_preview(selected_path):
    return selected_path

@spaces.GPU
def generate_batch_tts(
    text: str,
    text_file,
    audio_prompt_path_input,
    exaggeration_input: float,
    temperature_input: float,
    seed_num_input: int,
    cfgw_input: float,
    use_pyrnnoise: bool,
    use_auto_editor: bool,
    ae_threshold: float,
    ae_margin: float,
    export_formats: list,
    enable_batching: bool,
    to_lowercase: bool,
    normalize_spacing: bool,
    fix_dot_letters: bool,
    remove_reference_numbers: bool,
    keep_original_wav: bool,
    smart_batch_short_sentences: bool,
    disable_watermark: bool,
    num_generations: int,
    normalize_audio: bool,
    normalize_method: str,
    normalize_level: float,
    normalize_tp: float,
    normalize_lra: float,
    num_candidates_per_chunk: int,
    max_attempts_per_candidate: int,
    bypass_whisper_checking: bool,
    whisper_model_name: str,
    enable_parallel: bool = True,
    num_parallel_workers: int = 4,
    use_longest_transcript_on_fail: bool = False,
    sound_words_field: str = "",
    use_faster_whisper: bool = False,
    generate_separate_audio_files: bool = False,
    denoise_backend: str = DENOISE_BACKEND_RNNOISE,
    sentence_gap: float = 0.0,
    paragraph_gap: float = 0.0,
    tracker=None,
) -> list[str]:
    print(f"[DEBUG] Received audio_prompt_path_input: {audio_prompt_path_input!r}")
    tracker = tracker or ProgressTracker()

    if not audio_prompt_path_input or (isinstance(audio_prompt_path_input, str) and not os.path.isfile(audio_prompt_path_input)):
        audio_prompt_path_input = None
    tracker.message("Loading TTS model…")
    model = get_or_load_model()

    # Outputs accumulate here so files finished before a Stop are still returned.
    collected_outputs = []

    def run_job(job_text, job_basename, job_index=0):
        tracker.start_job(job_index, num_generations, job_basename.rstrip("_"))
        process_text_for_tts(
            job_text, job_basename, audio_prompt_path_input,
            exaggeration_input, temperature_input, seed_num_input, cfgw_input,
            use_pyrnnoise,
            use_auto_editor, ae_threshold, ae_margin, export_formats, enable_batching,
            to_lowercase, normalize_spacing, fix_dot_letters, remove_reference_numbers, keep_original_wav,
            smart_batch_short_sentences, disable_watermark, num_generations,
            normalize_audio, normalize_method, normalize_level, normalize_tp,
            normalize_lra, num_candidates_per_chunk, max_attempts_per_candidate,
            bypass_whisper_checking, whisper_model_name, enable_parallel,
            num_parallel_workers, use_longest_transcript_on_fail, sound_words_field, use_faster_whisper,
            denoise_backend=denoise_backend,
            sentence_gap=sentence_gap, paragraph_gap=paragraph_gap,
            tracker=tracker, output_paths=collected_outputs,
        )

    # PATCH: Get file basename (to prepend) if a text file was uploaded
    # Support for multiple file uploads
    # PATCH: Get file basename (to prepend) if a text file was uploaded
    # Support for multiple file uploads
    input_basename = ""

    # Robust handling for Gradio's file input (can be None, False, or list containing such)
    files = []
    if text_file:
        files = text_file if isinstance(text_file, list) else [text_file]
        # Remove any entry that's not a file-like object with a .name attribute (filters out None, False, bool)
        files = [f for f in files if hasattr(f, "name") and isinstance(getattr(f, "name", None), str)]

    if files:
        # If generating separate audio files per text file:
        if generate_separate_audio_files:
            all_jobs = []
            for fobj in files:
                try:
                    fname = os.path.basename(fobj.name)
                    base = os.path.splitext(fname)[0]
                    base = re.sub(r'[^a-zA-Z0-9_\-]', '_', base + "_")
                    with open(fobj.name, "r", encoding="utf-8") as f:
                        file_text = f.read()
                    all_jobs.append((file_text, base))
                except Exception as e:
                    print(f"[ERROR] Failed to read file: {getattr(fobj, 'name', repr(fobj))} | {e}")
            # Now process each file separately and collect outputs
            tracker.num_jobs = max(1, len(all_jobs))
            try:
                for job_index, (job_text, base) in enumerate(all_jobs):
                    run_job(job_text, base, job_index)
            except GenerationStopped:
                print("\033[33m[STOP] Generation stopped by user.\033[0m")
            return collected_outputs  # Return list of output files

        # ELSE (default: join all text files as one, as before)
        all_text = []
        basenames = []
        for fobj in files:
            try:
                fname = os.path.basename(fobj.name)
                base = os.path.splitext(fname)[0]
                base = re.sub(r'[^a-zA-Z0-9_\-]', '_', base)
                basenames.append(base)
                with open(fobj.name, "r", encoding="utf-8") as f:
                    all_text.append(f.read())
            except Exception as e:
                print(f"[ERROR] Failed to read file: {getattr(fobj, 'name', repr(fobj))} | {e}")
        text = "\n\n".join(all_text)
        input_basename = "_".join(basenames) + "_"
    else:
        # No text file: just process the Text Input box as one job
        input_basename = "text_input_"

    try:
        run_job(text, input_basename)
    except GenerationStopped:
        print("\033[33m[STOP] Generation stopped by user.\033[0m")
    return collected_outputs

def process_text_for_tts(
    text,
    input_basename,
    audio_prompt_path_input,
    exaggeration_input,
    temperature_input,
    seed_num_input,
    cfgw_input,
    use_pyrnnoise,
    use_auto_editor,
    ae_threshold,
    ae_margin,
    export_formats,
    enable_batching,
    to_lowercase,
    normalize_spacing,
    fix_dot_letters,
    remove_reference_numbers,
    keep_original_wav,
    smart_batch_short_sentences,
    disable_watermark,
    num_generations,
    normalize_audio,
    normalize_method,
    normalize_level,
    normalize_tp,
    normalize_lra,
    num_candidates_per_chunk,
    max_attempts_per_candidate,
    bypass_whisper_checking,
    whisper_model_name,
    enable_parallel,
    num_parallel_workers,
    use_longest_transcript_on_fail,
    sound_words_field,
    use_faster_whisper=False,
    denoise_backend=DENOISE_BACKEND_RNNOISE,
    sentence_gap=0.0,
    paragraph_gap=0.0,
    tracker=None,
    output_paths=None,
):



    model = get_or_load_model()
    whisper_model = None
    if not text or len(text.strip()) == 0:
        raise ValueError("No text provided.")

    sentence_gap = max(0.0, float(sentence_gap or 0))
    paragraph_gap = max(0.0, float(paragraph_gap or 0))
    use_gaps = sentence_gap > 0 or paragraph_gap > 0

    sound_words = []
    if sound_words_field and sound_words_field.strip():
        sound_words = parse_sound_word_field(sound_words_field)

    def clean_text(t):
        if sound_words:
            t = smart_remove_sound_words(t, sound_words)
        if to_lowercase:
            t = t.lower()
        if normalize_spacing:
            t = normalize_whitespace(t)
        if fix_dot_letters:
            t = replace_letter_period_sequences(t)
        if remove_reference_numbers:
            t = remove_inline_reference_numbers(t)
        return t

    os.makedirs("temp", exist_ok=True)
    os.makedirs("output", exist_ok=True)
    for f in os.listdir("temp"):
        os.remove(os.path.join("temp", f))

    # A paragraph pause needs to know where paragraphs end, so the text is split at
    # blank lines first and chunks never span two paragraphs. Without one, the text
    # is chunked as a whole, as before.
    paragraphs = split_into_paragraphs(text) if paragraph_gap > 0 else [text]
    sentence_groups = []
    paragraph_ends = []  # paragraph_ends[i]: chunk i is the last chunk of its paragraph
    for paragraph in paragraphs:
        paragraph = clean_text(paragraph)
        print("[DEBUG] After text cleanup:", repr(paragraph))
        sentences = split_into_sentences(paragraph)
        print(f"\033[32m[DEBUG] Split text into {len(sentences)} sentences.\033[0m")
        groups = group_into_chunks(sentences, enable_batching, smart_batch_short_sentences)
        if not groups:
            continue
        sentence_groups.extend(groups)
        paragraph_ends.extend([False] * (len(groups) - 1) + [True])
    if paragraph_gap > 0:
        print(f"\033[32m[DEBUG] {len(paragraphs)} paragraph(s), {len(sentence_groups)} chunk(s).\033[0m")

    tracker = tracker or ProgressTracker()
    # Share of each generation's progress bar spent generating chunks; the rest is
    # Whisper validation (when enabled) and post-processing.
    gen_end = 0.9 if bypass_whisper_checking else 0.7
    validate_end = 0.9

    output_paths = [] if output_paths is None else output_paths
    for gen_index in range(num_generations):
        check_stop()
        if seed_num_input == 0:
            this_seed = random.randint(1, 2**32 - 1)
        else:
            this_seed = int(seed_num_input) + gen_index
        set_seed(this_seed)

        print(f"\033[43m[DEBUG] Starting generation {gen_index+1}/{num_generations} with seed {this_seed}\033[0m")

        chunk_candidate_map = {}
        selected_chunks = []  # (chunk_idx, wav path) of the audio chosen for each chunk, in order

        # -------- CHUNK GENERATION --------
        if enable_parallel:
            total_chunks = len(sentence_groups)
            completed = 0
            tracker.update(gen_index, 0.0, gen_end, 0, total_chunks, f"Generating chunks 0/{total_chunks}")
            with ThreadPoolExecutor(max_workers=num_parallel_workers) as executor:
                futures = [
                    executor.submit(
                        process_one_chunk_deterministic,
                        model, group, idx, gen_index, this_seed,
                        audio_prompt_path_input, exaggeration_input, temperature_input, cfgw_input,
                        disable_watermark, num_candidates_per_chunk, max_attempts_per_candidate, bypass_whisper_checking
                    )
                    for idx, group in enumerate(sentence_groups)
                ]
                for future in as_completed(futures):
                    idx, candidates = future.result()
                    chunk_candidate_map[idx] = candidates
                    completed += 1
                    if _stop_event.is_set():
                        for f in futures:
                            f.cancel()
                        raise GenerationStopped()
                    tracker.update(gen_index, 0.0, gen_end, completed, total_chunks, f"Generating chunks {completed}/{total_chunks}")
        else:
            # Sequential mode: Process chunks one by one
            total_chunks = len(sentence_groups)
            for idx, group in enumerate(sentence_groups):
                check_stop()
                tracker.update(gen_index, 0.0, gen_end, idx, total_chunks, f"Generating chunk {idx + 1}/{total_chunks}")
                idx, candidates = process_one_chunk_deterministic(
                    model, group, idx, gen_index, this_seed,
                    audio_prompt_path_input, exaggeration_input, temperature_input, cfgw_input,
                    disable_watermark, num_candidates_per_chunk, max_attempts_per_candidate, bypass_whisper_checking
                )
                chunk_candidate_map[idx] = candidates
        check_stop()

        # -------- WHISPER VALIDATION --------
        if not bypass_whisper_checking:
            print(f"\033[32m[DEBUG] Validating all candidates with Whisper for all chunks (sequentially)...\033[0m")

            model_key = whisper_model_map.get(whisper_model_name, "medium")

            def swap_to_whisper():
                # Park the TTS model in system RAM so Whisper has the VRAM to itself
                offload_tts_model()
                tracker.message(f"Loading Whisper ({model_key})…")
                return load_whisper_backend(model_key, use_faster_whisper, DEVICE)

            try:
                whisper_model = swap_to_whisper()
                all_candidates = []
                for chunk_idx, candidates in chunk_candidate_map.items():
                    for cand in candidates:
                        all_candidates.append((chunk_idx, cand))

                chunk_validations = {chunk_idx: [] for chunk_idx in chunk_candidate_map}
                chunk_failed_candidates = {chunk_idx: [] for chunk_idx in chunk_candidate_map}

                # Initial sequential Whisper validation
                for cand_num, (chunk_idx, cand) in enumerate(all_candidates):
                    check_stop()
                    tracker.update(gen_index, gen_end, validate_end, cand_num, len(all_candidates),
                                   f"Whisper check {cand_num + 1}/{len(all_candidates)}")
                    candidate_path = cand['path']
                    sentence_group = cand['sentence_group']
                    try:
                        if not os.path.exists(candidate_path) or os.path.getsize(candidate_path) < 1024:
                            print(f"[ERROR] Candidate file missing or too small: {candidate_path}")
                            chunk_failed_candidates[chunk_idx].append((0.0, candidate_path, ""))
                            continue
                        path, score, transcribed = whisper_check_mp(candidate_path, sentence_group, whisper_model, use_faster_whisper)
                        print(f"\033[32m[DEBUG] [Chunk {chunk_idx}] {os.path.basename(candidate_path)}: score={score:.3f}, transcript=\033[33m'{transcribed}'\033[0m")
                        if score >= WHISPER_PASS_THRESHOLD:
                            chunk_validations[chunk_idx].append((cand['duration'], cand['path']))
                        else:
                            chunk_failed_candidates[chunk_idx].append((score, cand['path'], transcribed))
                    except Exception as e:
                        print(f"[ERROR] Whisper transcription failed for {candidate_path}: {e}")
                        chunk_failed_candidates[chunk_idx].append((0.0, candidate_path, ""))

                # Retry block for failed chunks. Empty chunks produce no audio by
                # design, so there is nothing to retry for them.
                retry_queue = [
                    chunk_idx for chunk_idx in sorted(chunk_candidate_map.keys())
                    if not chunk_validations[chunk_idx] and sentence_groups[chunk_idx].strip()
                ]
                chunk_attempts = {chunk_idx: 1 for chunk_idx in retry_queue}

                while retry_queue:
                    still_need_retry = [
                        chunk_idx for chunk_idx in retry_queue
                        if chunk_attempts[chunk_idx] < max_attempts_per_candidate
                    ]
                    if not still_need_retry:
                        break

                    check_stop()
                    print(f"\033[33m[RETRY] Retrying {len(still_need_retry)} chunks, attempt {chunk_attempts[still_need_retry[0]]+1} of {max_attempts_per_candidate}\033[0m")
                    tracker.message(f"Retry attempt {chunk_attempts[still_need_retry[0]]+1}/{max_attempts_per_candidate}: "
                                    f"regenerating {len(still_need_retry)} chunk(s) that failed Whisper")

                    # Swap Whisper out and the TTS model back in for regeneration
                    whisper_model = None
                    _free_vram()
                    restore_tts_model()

                    retry_candidate_map = {}
                    # Honour the parallel setting: one worker runs retries sequentially.
                    retry_workers = num_parallel_workers if enable_parallel else 1
                    with ThreadPoolExecutor(max_workers=retry_workers) as executor:
                        futures = [
                            executor.submit(
                                process_one_chunk_deterministic,
                                model,
                                chunk_candidate_map[chunk_idx][0]['sentence_group'] if chunk_candidate_map[chunk_idx] else sentence_groups[chunk_idx],
                                chunk_idx,
                                gen_index,
                                this_seed,  # base; per-candidate attempts derive inside deterministic function
                                audio_prompt_path_input, exaggeration_input, temperature_input, cfgw_input,
                                disable_watermark, num_candidates_per_chunk, 1,
                                bypass_whisper_checking,
                                chunk_attempts[chunk_idx] + 1
                            )
                            for chunk_idx in still_need_retry
                        ]
                        for future in as_completed(futures):
                            idx, candidates = future.result()
                            retry_candidate_map[idx] = candidates
                            if _stop_event.is_set():
                                for f in futures:
                                    f.cancel()
                                raise GenerationStopped()

                    whisper_model = swap_to_whisper()
                    for chunk_idx, candidates in retry_candidate_map.items():
                        for cand in candidates:
                            check_stop()
                            candidate_path = cand['path']
                            sentence_group = cand['sentence_group']
                            try:
                                if not os.path.exists(candidate_path) or os.path.getsize(candidate_path) < 1024:
                                    print(f"[ERROR] Retry candidate file missing or too small: {candidate_path}")
                                    chunk_failed_candidates[chunk_idx].append((0.0, candidate_path, ""))
                                    continue
                                path, score, transcribed = whisper_check_mp(candidate_path, sentence_group, whisper_model, use_faster_whisper)
                                print(f"\033[32m[DEBUG] [Chunk {chunk_idx}] RETRY {os.path.basename(candidate_path)}: score={score:.3f}, transcript=\033[33m'{transcribed}'\033[0m")
                                if score >= WHISPER_PASS_THRESHOLD:
                                    chunk_validations[chunk_idx].append((cand['duration'], cand['path']))
                                else:
                                    chunk_failed_candidates[chunk_idx].append((score, cand['path'], transcribed))
                            except Exception as e:
                                print(f"[ERROR] Whisper transcription failed for retry {candidate_path}: {e}")
                                chunk_failed_candidates[chunk_idx].append((0.0, candidate_path, ""))

                    retry_queue = [chunk_idx for chunk_idx in still_need_retry if not chunk_validations[chunk_idx]]
                    for chunk_idx in still_need_retry:
                        chunk_attempts[chunk_idx] += 1

                # Assemble waveform list
                for chunk_idx in sorted(chunk_candidate_map.keys()):
                    if chunk_validations[chunk_idx]:
                        best_path = sorted(chunk_validations[chunk_idx], key=lambda x: x[0])[0][1]
                        print(f"\033[32m[DEBUG] Selected {best_path} as best candidate for chunk {chunk_idx} \033[1;33m(PASSED Whisper check)\033[0m")
                        selected_chunks.append((chunk_idx, best_path))
                    elif chunk_failed_candidates[chunk_idx]:
                        if use_longest_transcript_on_fail:
                            best_failed = max(chunk_failed_candidates[chunk_idx], key=lambda x: len(x[2]))
                            print(f"\033[33m[WARNING] No candidate passed for chunk {chunk_idx}. Using failed candidate with longest transcript: {best_failed[1]} (len={len(best_failed[2])})\033[0m")
                        else:
                            best_failed = max(chunk_failed_candidates[chunk_idx], key=lambda x: x[0])
                            print(f"\033[33m[WARNING] No candidate passed for chunk {chunk_idx}. Using failed candidate with highest score: {best_failed[1]} (score={best_failed[0]:.3f})\033[0m")
                        selected_chunks.append((chunk_idx, best_failed[1]))
                    elif sentence_groups[chunk_idx].strip():
                        print(f"[ERROR] No candidates were generated for chunk {chunk_idx}.")
            finally:
                # Clean up Whisper model, then bring the TTS model back
                whisper_model = None
                _free_vram()
                print("\033[32m[DEBUG] Whisper model deleted and VRAM cache cleared.\033[0m")
                restore_tts_model()
        else:
            # Bypass Whisper: use the first usable candidate per chunk (generation
            # stops after the first successful candidate in bypass mode).
            for chunk_idx in sorted(chunk_candidate_map.keys()):
                candidates = chunk_candidate_map[chunk_idx]
                # Only consider candidates whose files exist and are > 1024 bytes
                valid_candidates = [
                    c for c in candidates
                    if os.path.exists(c['path']) and os.path.getsize(c['path']) > 1024
                ]
                if valid_candidates:
                    best = min(valid_candidates, key=lambda c: (c['cand_idx'], c['attempt']))
                    print(f"\033[32m[DEBUG] [Bypass Whisper] Selected {best['path']} (first usable candidate) for chunk {chunk_idx}\033[0m")
                    selected_chunks.append((chunk_idx, best['path']))
                elif sentence_groups[chunk_idx].strip():
                    print(f"\033[33m[WARNING] No valid candidates found for chunk {chunk_idx} (all generations failed)\033[0m")


        if not selected_chunks:
            print(f"\033[33m[WARNING] No audio generated in generation {gen_index+1}\033[0m")
            continue

        timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S_%f")[:-3]
        filename_suffix = f"{timestamp}_gen{gen_index+1}_seed{this_seed}"
        wav_output = f"output/{input_basename}audio_{filename_suffix}.wav"

        if use_gaps:
            # Denoise and Auto-Editor each chunk first, then join the chunks with the
            # requested pauses (see postprocess_chunk_for_gaps).
            check_stop()
            keep_pre_ae = use_auto_editor and keep_original_wav
            if use_pyrnnoise or use_auto_editor:
                if use_pyrnnoise and denoise_backend == DENOISE_BACKEND_DFN3:
                    _find_or_fetch_deep_filter()  # download once, not from every worker
                total = len(selected_chunks)
                post_end = validate_end + (1.0 - validate_end) / 2
                tracker.update(gen_index, validate_end, post_end, 0, total, f"Post-processing chunks 0/{total}")
                results = [None] * total
                workers = num_parallel_workers if enable_parallel else 1
                with ThreadPoolExecutor(max_workers=max(1, int(workers))) as executor:
                    futures = {
                        executor.submit(
                            postprocess_chunk_for_gaps,
                            path, os.path.join("temp", f"post_gen{gen_index+1}_chunk_{chunk_idx:03d}.wav"),
                            use_pyrnnoise, denoise_backend, use_auto_editor, ae_threshold, ae_margin, keep_pre_ae,
                        ): pos
                        for pos, (chunk_idx, path) in enumerate(selected_chunks)
                    }
                    for done, future in enumerate(as_completed(futures), start=1):
                        results[futures[future]] = future.result()
                        if _stop_event.is_set():
                            for f in futures:
                                f.cancel()
                            raise GenerationStopped()
                        tracker.update(gen_index, validate_end, post_end, done, total, f"Post-processing chunks {done}/{total}")
                final_wavs = [final for _, final in results]
                pre_ae_wavs = [pre for pre, _ in results]
            else:
                final_wavs = [load_wav(path)[0][0].numpy() for _, path in selected_chunks]
                pre_ae_wavs = []

            gaps = boundary_gaps([chunk_idx for chunk_idx, _ in selected_chunks], paragraph_ends, sentence_gap, paragraph_gap)
            if keep_pre_ae:
                original = join_with_gaps(pre_ae_wavs, gaps, model.sr)
                save_wav(wav_output.replace(".wav", "_original.wav"), torch.from_numpy(original).unsqueeze(0), model.sr)
            full_audio = torch.from_numpy(join_with_gaps(final_wavs, gaps, model.sr)).unsqueeze(0)
            save_wav(wav_output, full_audio, model.sr)
            print(f"\33[104m[DEBUG] \33[5mFinal audio joined with pauses (sentence {sentence_gap}s, paragraph {paragraph_gap}s), output file: {wav_output}\033[0m")
        else:
            full_audio = torch.cat([load_wav(path)[0] for _, path in selected_chunks], dim=1)
            save_wav(wav_output, full_audio, model.sr)
            print(f"\33[104m[DEBUG] \33[5mFinal audio concatenated, output file: {wav_output}\033[0m")

        # --- DENOISE (optional, before Auto-Editor) ---
        check_stop()
        if use_pyrnnoise and not use_gaps:
            tracker.update(gen_index, validate_end, 1.0, 0, 4, "Post-processing: denoising")
            try:
                backend = _denoise_in_place(wav_output, denoise_backend)
                if backend:
                    print(f"\033[32m[DEBUG] Denoised with RNNoise ({backend}) before Auto-Editor: {wav_output}\033[0m")
                else:
                    print(f"\033[33m[WARNING] RNNoise denoise unavailable or failed; continuing without denoise.\033[0m")
            except Exception as e:
                print(f"[ERROR] RNNoise failed: {e}")
                
        check_stop()
        if use_auto_editor and not use_gaps:
            tracker.update(gen_index, validate_end, 1.0, 1, 4, "Post-processing: auto-editor")
            backup_path = wav_output.replace(".wav", "_original.wav")
            try:
                if keep_original_wav:
                    os.rename(wav_output, backup_path)
                    auto_editor_input = backup_path
                else:
                    auto_editor_input = wav_output
                _auto_editor_file(auto_editor_input, wav_output, ae_threshold, ae_margin)
                print(f"\033[32m[DEBUG] Post-processed with auto-editor: {wav_output}\033[0m")
            except Exception as e:
                print(f"[ERROR] Auto-editor post-processing failed: {e}")
                # Restore the original if it was moved aside, so later steps still find wav_output
                if keep_original_wav and not os.path.exists(wav_output) and os.path.exists(backup_path):
                    shutil.copyfile(backup_path, wav_output)

        check_stop()
        if normalize_audio:
            tracker.update(gen_index, validate_end, 1.0, 2, 4, "Post-processing: normalizing")
            try:
                norm_temp = wav_output.replace(".wav", "_norm.wav")
                normalize_with_ffmpeg(
                    wav_output,
                    norm_temp,
                    method=normalize_method,
                    i=normalize_level,
                    tp=normalize_tp,
                    lra=normalize_lra,
                )
                print(f"\033[32m[DEBUG] Post-processed with ffmpeg normalization: {wav_output}\033[0m")
            except Exception as e:
                print(f"[ERROR] ffmpeg normalization failed: {e}")

        if not export_formats:
            print("\033[33m[WARNING] No export format selected; defaulting to WAV.\033[0m")
            export_formats = ["wav"]

        tracker.update(gen_index, validate_end, 1.0, 3, 4, "Exporting")
        gen_outputs = []
        for export_format in export_formats:
            if export_format.lower() == "wav":
                gen_outputs.append(wav_output)
            else:
                audio = AudioSegment.from_wav(wav_output)
                final_output = wav_output.replace(".wav", f".{export_format}")
                export_kwargs = {}
                if export_format.lower() == "mp3":
                    export_kwargs["bitrate"] = "320k"
                audio.export(final_output, format=export_format, **export_kwargs)
                gen_outputs.append(final_output)

        output_paths.extend(gen_outputs)

        if "wav" not in [fmt.lower() for fmt in export_formats]:
            try:
                os.remove(wav_output)
            except Exception as e:
                print(f"[ERROR] Could not remove temp wav file: {e}")
                
            # === Save settings CSV and JSON for this generation ===
        # Only include relevant fields and NOT the raw text_input
        settings_to_save = {
            "text_input": "",  # Intentionally blank for privacy
            "exaggeration_slider": exaggeration_input,
            "temp_slider": temperature_input,
            "seed_input": this_seed,
            "cfg_weight_slider": cfgw_input,
            "use_pyrnnoise_checkbox": use_pyrnnoise,
            "denoise_backend_dropdown": denoise_backend,
            "use_auto_editor_checkbox": use_auto_editor,
            "threshold_slider": ae_threshold,
            "margin_slider": ae_margin,
            "sentence_gap_slider": sentence_gap,
            "paragraph_gap_slider": paragraph_gap,
            "export_format_checkboxes": export_formats,
            "enable_batching_checkbox": enable_batching,
            "to_lowercase_checkbox": to_lowercase,
            "normalize_spacing_checkbox": normalize_spacing,
            "fix_dot_letters_checkbox": fix_dot_letters,
            "remove_reference_numbers_checkbox": remove_reference_numbers,
            "keep_original_checkbox": keep_original_wav,
            "smart_batch_short_sentences_checkbox": smart_batch_short_sentences,
            "disable_watermark_checkbox": disable_watermark,
            "num_generations_input": num_generations,
            "normalize_audio_checkbox": normalize_audio,
            "normalize_method_dropdown": normalize_method,
            "normalize_level_slider": normalize_level,
            "normalize_tp_slider": normalize_tp,
            "normalize_lra_slider": normalize_lra,
            "num_candidates_slider": num_candidates_per_chunk,
            "max_attempts_slider": max_attempts_per_candidate,
            "bypass_whisper_checkbox": bypass_whisper_checking,
            "whisper_model_dropdown": next((k for k, v in whisper_model_map.items() if v == whisper_model_name), whisper_model_name),
            "enable_parallel_checkbox": enable_parallel,
            "num_parallel_workers_slider": num_parallel_workers,
            "use_longest_transcript_on_fail_checkbox": use_longest_transcript_on_fail,
            "sound_words_field": sound_words_field,
            "use_faster_whisper_checkbox": use_faster_whisper,
            "separate_files_checkbox": False,  # Or True, if that option was used for this job
            "input_basename": input_basename,  # Additional info, optional
            "audio_prompt_path_input": audio_prompt_path_input,  # Additional info, optional
            "generation_time": datetime.datetime.now().isoformat(),
            #"output_audio_files": gen_outputs,  # Add this so each settings.json also points to its outputs!
        }

        # Name settings file after the first output audio file (base)
        base_out = gen_outputs[0].rsplit('.', 1)[0]  # E.g., output/audiofile_gen1_seedXXXXX
        csv_path = base_out + ".settings.csv"
        json_path = base_out + ".settings.json"

        # Save CSV (no output_audio_files in dict)
        save_settings_csv(settings_to_save, gen_outputs, csv_path)

        # Save JSON (add output_audio_files to dict)
        settings_for_json = settings_to_save.copy()
        settings_for_json["output_audio_files"] = gen_outputs
        save_settings_json(settings_for_json, json_path)
        tracker.update(gen_index, 1.0, 1.0, 1, 1, f"Generation {gen_index + 1} saved")

    print(f"\033[1;36m[DEBUG] \33[6;4;3;34;102mALL GENERATIONS COMPLETE. Outputs:\033[0m\n" + "\n".join(output_paths))
    return output_paths

# ----- UI SECTION -----
whisper_model_choices = [
    "tiny (~1 GB VRAM OpenAI / ~0.5 GB faster-whisper)",
    "base (~1.2–2 GB OpenAI / ~0.7–1 GB faster-whisper)",
    "small (~2–3 GB OpenAI / ~1.2–1.7 GB faster-whisper)",
    "medium (~5–8 GB OpenAI / ~2.5–4.5 GB faster-whisper)",
    "large (~10–13 GB OpenAI / ~4.5–6.5 GB faster-whisper)",
]

whisper_model_map = {
    "tiny (~1 GB VRAM OpenAI / ~0.5 GB faster-whisper)": "tiny",
    "base (~1.2–2 GB OpenAI / ~0.7–1 GB faster-whisper)": "base",
    "small (~2–3 GB OpenAI / ~1.2–1.7 GB faster-whisper)": "small",
    "medium (~5–8 GB OpenAI / ~2.5–4.5 GB faster-whisper)": "medium",
    "large (~10–13 GB OpenAI / ~4.5–6.5 GB faster-whisper)": "large"
}


def apply_settings_json(settings_json):
    import json
    if not settings_json:
        return [gr.update() for _ in range(39)]
    try:
        with open(settings_json.name, "r", encoding="utf-8") as f:
            loaded = json.load(f)

        # --- helpers for coercion/back-compat ---
        def _float(x, default):
            try:
                return float(x)
            except Exception:
                return default

        def _int(x, default):
            try:
                return int(x)
            except Exception:
                return default

        def _bool(x, default):
            if isinstance(x, bool):
                return x
            if isinstance(x, (int, float)):
                return bool(x)
            if isinstance(x, str):
                return x.strip().lower() in {"1", "true", "yes", "on"}
            return default

        # Map whisper model code -> label if needed
        wm = loaded.get(
            "whisper_model_dropdown",
            "medium (~5–8 GB OpenAI / ~2.5–4.5 GB faster-whisper)"
        )
        if wm not in whisper_model_map:  # if a code like "medium" was saved
            inv = {v: k for k, v in whisper_model_map.items()}
            wm = inv.get(wm, "medium (~5–8 GB OpenAI / ~2.5–4.5 GB faster-whisper)")

        # Guard normalize method against legacy/bad numeric values
        nm = loaded.get("normalize_method_dropdown", "ebu")
        if isinstance(nm, (int, float)) or nm not in {"ebu", "peak"}:
            nm = "ebu"

        db = loaded.get("denoise_backend_dropdown", DENOISE_BACKEND_RNNOISE)
        if db not in DENOISE_BACKENDS:
            db = DENOISE_BACKEND_RNNOISE

        # --- CRITICAL: return values in EXACT outputs order (39) ---
        return [
            loaded.get("text_input", ""),                              # 0
            None,                                                      # 1 text_file_input (cannot load)
            _bool(loaded.get("separate_files_checkbox", False), False),# 2
            loaded.get("audio_prompt_path_input", ""),                 # 3 ref_audio_input (filepath string)
            loaded.get("export_format_checkboxes", ["wav"]),           # 4
            _bool(loaded.get("disable_watermark_checkbox", False), False), # 5
            _int(loaded.get("num_generations_input", 1), 1),           # 6
            _int(loaded.get("num_candidates_slider", 3), 3),           # 7
            _int(loaded.get("max_attempts_slider", 3), 3),             # 8
            _bool(loaded.get("bypass_whisper_checkbox", False), False),# 9
            wm,                                                        # 10 whisper_model_dropdown (label)
            _bool(loaded.get("use_faster_whisper_checkbox", True), True), # 11
            _bool(loaded.get("enable_parallel_checkbox", True), True), # 12
            _bool(loaded.get("use_longest_transcript_on_fail_checkbox", True), True), # 13
            _int(loaded.get("num_parallel_workers_slider", 4), 4),     # 14
            _float(loaded.get("exaggeration_slider", 0.5), 0.5),       # 15
            _float(loaded.get("cfg_weight_slider", 1.0), 1.0),         # 16
            _float(loaded.get("temp_slider", 0.75), 0.75),             # 17
            _int(loaded.get("seed_input", 0), 0),                      # 18
            _bool(loaded.get("enable_batching_checkbox", False), False), # 19
            _bool(loaded.get("smart_batch_short_sentences_checkbox", True), True), # 20
            _bool(loaded.get("to_lowercase_checkbox", True), True),    # 21
            _bool(loaded.get("normalize_spacing_checkbox", True), True),# 22
            _bool(loaded.get("fix_dot_letters_checkbox", True), True), # 23
            _bool(loaded.get("remove_reference_numbers_checkbox", True), True), # 24
            _bool(loaded.get("use_pyrnnoise_checkbox", False), False), # 25  ✅ position fixed
            _bool(loaded.get("use_auto_editor_checkbox", False), False),# 26
            _bool(loaded.get("keep_original_checkbox", False), False), # 27
            _float(loaded.get("threshold_slider", 0.06), 0.06),        # 28
            _float(loaded.get("margin_slider", 0.2), 0.2),             # 29
            _bool(loaded.get("normalize_audio_checkbox", False), False),# 30
            nm,                                                        # 31 normalize_method_dropdown  ✅
            _float(loaded.get("normalize_level_slider", -24), -24),    # 32
            _float(loaded.get("normalize_tp_slider", -2), -2),         # 33
            _float(loaded.get("normalize_lra_slider", 7), 7),          # 34
            loaded.get("sound_words_field", ""),                       # 35
            db,                                                        # 36 denoise_backend_dropdown
            _float(loaded.get("sentence_gap_slider", 0.0), 0.0),       # 37
            _float(loaded.get("paragraph_gap_slider", 0.0), 0.0),      # 38
        ]
    except Exception as e:
        print(f"[ERROR] Failed to load settings JSON: {e}")
        return [gr.update() for _ in range(39)]





class NoBufferEventStreams:
    """ASGI middleware: ask reverse proxies not to buffer Gradio's server-sent events.

    Gradio streams progress updates over text/event-stream. Proxies in front of the
    app (RunPod's port proxy, nginx, Cloudflare tunnels) may hold that stream until
    it ends, so the progress bar stays empty until the job finishes. These headers
    tell them to pass each event through as it is sent.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                names = {k.lower() for k, _ in headers}
                is_event_stream = any(
                    k.lower() == b"content-type" and v.startswith(b"text/event-stream") for k, v in headers
                )
                if is_event_stream:
                    if b"cache-control" not in names:
                        headers.append((b"cache-control", b"no-cache, no-transform"))
                    if b"x-accel-buffering" not in names:
                        headers.append((b"x-accel-buffering", b"no"))
                    message = {**message, "headers": headers}
            await send(message)

        return await self.app(scope, receive, send_with_headers)


def main(server_name=None, server_port=None, share=False):
    with gr.Blocks() as demo:
        gr.Markdown("# 🎧 Chatterbox TTS Extended")
        with gr.Tabs():
            # TTS Tab (your original interface)
            with gr.Tab("TTS & Multi-Gen"):
                with gr.Row():
                    with gr.Column():
                        text_input = gr.Textbox(label="Text Input", lines=6, value=settings["text_input"])
                        text_file_input = gr.File(label="Text File(s) (.txt)", file_types=[".txt"], file_count="multiple")
                        separate_files_checkbox = gr.Checkbox(label="Generate separate audio files per text file", value=settings["separate_files_checkbox"])
                        ref_audio_input = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Reference Audio (Optional)")
                        export_format_checkboxes = gr.CheckboxGroup(
                            choices=["wav", "mp3", "flac"],
                            value=settings["export_format_checkboxes"],  # default selection
                            label="Export Format(s): Select one or more"
                        )
                        disable_watermark_checkbox = gr.Checkbox(label="Disable Perth Watermark", value=settings["disable_watermark_checkbox"], visible=False)
                        num_generations_input = gr.Number(value=settings["num_generations_input"], precision=0, label="Number of Generations")
                        num_candidates_slider = gr.Slider(1, 10, value=settings["num_candidates_slider"], step=1, label="Number of Candidates Per Chunk (after batching) - [reduces the chance of artifacts and hallucinations]")
                        max_attempts_slider = gr.Slider(1, 10, value=settings["max_attempts_slider"], step=1, label="Max Attempts Per Chunk (1 = no Whisper retries; also retries generation errors)")
                        bypass_whisper_checkbox = gr.Checkbox(label="Bypass Whisper Checking (use the first generated candidate; skips transcription checks and extra candidates)", value=settings["bypass_whisper_checkbox"])
                        whisper_model_dropdown = gr.Dropdown(
                            choices=whisper_model_choices,
                            value=settings["whisper_model_dropdown"],
                            label="Whisper Sync Model (with VRAM requirements)",
                            info="Select a Whisper model for sync/transcription; smaller models use less VRAM but are less accurate."
                        )
                        use_faster_whisper_checkbox = gr.Checkbox(
                            label="Use faster-whisper (SYSTRAN) backend for Whisper validation (much faster, less VRAM, almost as accurate)",
                            value=settings["use_faster_whisper_checkbox"]
                        )
                        enable_parallel_checkbox = gr.Checkbox(label="Enable Parallel Chunk Processing", value=settings["enable_parallel_checkbox"], visible=False)
                        use_longest_transcript_on_fail_checkbox = gr.Checkbox(
                        label="When all candidates fail Whisper check, pick candidate with longest transcript (not highest fuzzy match score)",
                        value=settings["use_longest_transcript_on_fail_checkbox"]
                        )
                        num_parallel_workers_slider = gr.Slider(1, 8, value=settings["num_parallel_workers_slider"], step=1, label="Parallel Workers - set to 1 for sequential processing")
                        load_settings_file = gr.File(label="Load Settings (.json)", file_types=[".json"])

                        with gr.Row():
                            run_button = gr.Button("Generate", variant="primary")
                            stop_button = gr.Button("Stop", variant="stop", interactive=False)
                        status_box = gr.Textbox(label="Status", value="Idle", interactive=False, lines=1)
                    with gr.Column():
                        exaggeration_slider = gr.Slider(0.0, 2.0, value=settings["exaggeration_slider"], step=0.1, label="Emotion Exaggeration")
                        cfg_weight_slider = gr.Slider(0.1, 1.0, value=settings["cfg_weight_slider"], step=0.01, label="CFG Weight/Pace")
                        temp_slider = gr.Slider(0.01, 5.0, value=settings["temp_slider"], step=0.05, label="Temperature")
                        seed_input = gr.Number(value=settings["seed_input"], label="Random Seed (0 for random)")
                        enable_batching_checkbox = gr.Checkbox(label="Enable Sentence Batching (Max 300 chars)", value=settings["enable_batching_checkbox"])
                        smart_batch_short_sentences_checkbox = gr.Checkbox(label="Smart-append short sentences (if batching is off)", value=settings["smart_batch_short_sentences_checkbox"])
                        to_lowercase_checkbox = gr.Checkbox(label="Convert input text to lowercase", value=settings["to_lowercase_checkbox"])
                        normalize_spacing_checkbox = gr.Checkbox(label="Normalize spacing (remove extra newlines and spaces)", value=settings["normalize_spacing_checkbox"])
                        fix_dot_letters_checkbox = gr.Checkbox(label="Convert 'J.R.R.' style input to 'J R R'", value=settings["fix_dot_letters_checkbox"])
                        remove_reference_numbers_checkbox = gr.Checkbox(
                            label="Remove inline reference numbers after sentences (e.g., '.188', '.”3')",
                            value=settings.get("remove_reference_numbers_checkbox", True)
                        )
                        
                        use_pyrnnoise_checkbox = gr.Checkbox(
                            label="Denoise before Auto-Editor",
                            value=settings["use_pyrnnoise_checkbox"]
                        )
                        denoise_backend_dropdown = gr.Dropdown(
                            choices=DENOISE_BACKENDS,
                            value=settings["denoise_backend_dropdown"] if settings["denoise_backend_dropdown"] in DENOISE_BACKENDS else DENOISE_BACKEND_RNNOISE,
                            label="Denoise backend",
                            info="DeepFilterNet3 downloads a ~30 MB binary on first use and falls back to RNNoise if unavailable.",
                        )

                        use_auto_editor_checkbox = gr.Checkbox(label="Post-process with Auto-Editor", value=settings["use_auto_editor_checkbox"])
                        keep_original_checkbox = gr.Checkbox(label="Keep original WAV (before Auto-Editor)", value=settings["keep_original_checkbox"])
                        threshold_slider = gr.Slider(0.01, 0.5, value=settings["threshold_slider"], step=0.01, label="Auto-Editor Volume Threshold")
                        margin_slider = gr.Slider(0.0, 2.0, value=settings["margin_slider"], step=0.1, label="Auto-Editor Margin (seconds)")

                        sentence_gap_slider = gr.Slider(
                            0.0, 5.0, value=settings["sentence_gap_slider"], step=0.05,
                            label="Pause Between Sentences (seconds, 0 = natural)",
                            info="Silence between generated chunks. Sentences batched into one chunk keep their natural pause.",
                        )
                        paragraph_gap_slider = gr.Slider(
                            0.0, 5.0, value=settings["paragraph_gap_slider"], step=0.05,
                            label="Pause Between Paragraphs (seconds, 0 = natural)",
                            info="Paragraphs are separated by a blank line. Chunks never span two paragraphs when this is set.",
                        )

                        normalize_audio_checkbox = gr.Checkbox(label="Normalize with ffmpeg (loudness/peak)", value=settings["normalize_audio_checkbox"])
                        normalize_method_dropdown = gr.Dropdown(
                            choices=["ebu", "peak"], value=settings["normalize_method_dropdown"], label="Normalization Method"
                        )
                        normalize_level_slider = gr.Slider(
                            -70, -5, value=settings["normalize_level_slider"], step=1, label="EBU Target Integrated Loudness (I, dB, ebu only)"
                        )
                        normalize_tp_slider = gr.Slider(
                            -9, 0, value=settings["normalize_tp_slider"], step=1, label="EBU True Peak (TP, dB, ebu only)"
                        )
                        normalize_lra_slider = gr.Slider(
                            1, 50, value=settings["normalize_lra_slider"], step=1, label="EBU Loudness Range (LRA, ebu only)"
                        )


                        sound_words_field = gr.Textbox(
                            label="Remove/Replace Words/Sounds (newline separated or 'sound=>replacement')",
                            lines=2,
                            info="Examples: sss, ss, ahh=>um, hmm (removes/replace as standalone or quoted; not in words)",
                            value=settings["sound_words_field"]
                        )
                        # === LOAD SETTINGS FROM JSON FEATURE ===
                        load_settings_file.change(
                            fn=apply_settings_json,
                            inputs=[load_settings_file],
                            outputs=[
                                text_input,                          # 0
                                text_file_input,                     # 1
                                separate_files_checkbox,             # 2
                                ref_audio_input,                     # 3
                                export_format_checkboxes,            # 4
                                disable_watermark_checkbox,          # 5
                                num_generations_input,               # 6
                                num_candidates_slider,               # 7
                                max_attempts_slider,                 # 8
                                bypass_whisper_checkbox,             # 9
                                whisper_model_dropdown,              # 10
                                use_faster_whisper_checkbox,         # 11
                                enable_parallel_checkbox,            # 12
                                use_longest_transcript_on_fail_checkbox, # 13
                                num_parallel_workers_slider,         # 14
                                exaggeration_slider,                 # 15
                                cfg_weight_slider,                   # 16
                                temp_slider,                         # 17
                                seed_input,                          # 18
                                enable_batching_checkbox,            # 19
                                smart_batch_short_sentences_checkbox,# 20
                                to_lowercase_checkbox,               # 21
                                normalize_spacing_checkbox,          # 22
                                fix_dot_letters_checkbox,            # 23
                                remove_reference_numbers_checkbox,   # 24
                                use_pyrnnoise_checkbox,              # 25  <-- added
                                use_auto_editor_checkbox,            # 26
                                keep_original_checkbox,              # 27
                                threshold_slider,                    # 28
                                margin_slider,                       # 29
                                normalize_audio_checkbox,            # 30
                                normalize_method_dropdown,           # 31
                                normalize_level_slider,              # 32
                                normalize_tp_slider,                 # 33
                                normalize_lra_slider,                # 34
                                sound_words_field,                   # 35
                                denoise_backend_dropdown,            # 36
                                sentence_gap_slider,                 # 37
                                paragraph_gap_slider,                # 38
                            ]
                        )

                        
                        

                        output_audio = gr.Files(label="Download Final Audio File(s)")
                        audio_dropdown = gr.Dropdown(label="Click to Preview Any Generated File")
                        audio_preview = gr.Audio(label="Audio Preview", interactive=True)
                        audio_dropdown.change(fn=update_audio_preview, inputs=audio_dropdown, outputs=audio_preview)

            def collect_ui_settings(*vals):
                keys = [
                    "text_input",
                    "exaggeration_slider",
                    "temp_slider",
                    "seed_input",
                    "cfg_weight_slider",
                    "use_pyrnnoise_checkbox",
                    "use_auto_editor_checkbox",
                    "threshold_slider",
                    "margin_slider",
                    "export_format_checkboxes",
                    "enable_batching_checkbox",
                    "to_lowercase_checkbox",
                    "normalize_spacing_checkbox",
                    "fix_dot_letters_checkbox",
                    "remove_reference_numbers_checkbox",
                    "keep_original_checkbox",
                    "smart_batch_short_sentences_checkbox",
                    "disable_watermark_checkbox",
                    "num_generations_input",
                    "normalize_audio_checkbox",
                    "normalize_method_dropdown",
                    "normalize_level_slider",
                    "normalize_tp_slider",
                    "normalize_lra_slider",
                    "num_candidates_slider",
                    "max_attempts_slider",
                    "bypass_whisper_checkbox",
                    "whisper_model_dropdown",
                    "enable_parallel_checkbox",
                    "num_parallel_workers_slider",
                    "use_longest_transcript_on_fail_checkbox",
                    "sound_words_field",
                    "use_faster_whisper_checkbox",
                    "separate_files_checkbox",
                    "denoise_backend_dropdown",
                    "sentence_gap_slider",
                    "paragraph_gap_slider",
                ]
                if len(keys) != len(vals):
                    raise ValueError(f"[SETTINGS ERROR] collect_ui_settings: Number of values ({len(vals)}) does not match keys ({len(keys)})!")
                mapping = dict(zip(keys, vals))
                save_settings(mapping)
                return
             
            

            # Gradio injects the progress tracker into the first parameter.
            def run_generation(progress=gr.Progress(), *args):
                collect_ui_settings(*([args[0]] + list(args[3:])))  # text_input + rest of option fields (skipping file/audio)
                return generate_and_preview(*args, progress=progress)

            run_event = run_button.click(
                fn=lambda: (gr.update(interactive=False), gr.update(interactive=True), "⏳ Starting…"),
                outputs=[run_button, stop_button, status_box],
                queue=False,
            ).then(
                fn=run_generation,
                inputs=[
                    text_input,                   # 0
                    text_file_input,              # 1
                    ref_audio_input,              # 2
                    exaggeration_slider,          # 3
                    temp_slider,                  # 4
                    seed_input,                   # 5
                    cfg_weight_slider,            # 6
                    use_pyrnnoise_checkbox,       # 7  (NEW)
                    use_auto_editor_checkbox,     # 8
                    threshold_slider,             # 9
                    margin_slider,                #10
                    export_format_checkboxes,     #11
                    enable_batching_checkbox,     #12
                    to_lowercase_checkbox,        #13
                    normalize_spacing_checkbox,   #14
                    fix_dot_letters_checkbox,     #15
                    remove_reference_numbers_checkbox,   #16
                    keep_original_checkbox,       #17
                    smart_batch_short_sentences_checkbox,#18
                    disable_watermark_checkbox,   #19
                    num_generations_input,        #20
                    normalize_audio_checkbox,     #21
                    normalize_method_dropdown,    #22
                    normalize_level_slider,       #23
                    normalize_tp_slider,          #24
                    normalize_lra_slider,         #25
                    num_candidates_slider,        #26
                    max_attempts_slider,          #27
                    bypass_whisper_checkbox,      #28
                    whisper_model_dropdown,       #29
                    enable_parallel_checkbox,     #30
                    num_parallel_workers_slider,  #31
                    use_longest_transcript_on_fail_checkbox, #32
                    sound_words_field,            #33
                    use_faster_whisper_checkbox,  #34
                    separate_files_checkbox,      #35
                    denoise_backend_dropdown,     #36
                    sentence_gap_slider,          #37
                    paragraph_gap_slider,         #38
                ],
                outputs=[output_audio, audio_dropdown, audio_preview, status_box],
            )
            # .then runs after success or failure, so the buttons always reset.
            run_event.then(
                fn=lambda: (gr.update(interactive=True), gr.update(interactive=False)),
                outputs=[run_button, stop_button],
                queue=False,
            )
            stop_button.click(fn=request_stop, outputs=[status_box], queue=False)


            # === VC TAB: Voice Conversion Tab ===
            with gr.Tab("Voice Conversion (VC)"):
                gr.Markdown("## Voice Conversion\nConvert one speaker's voice to sound like another speaker using a target/reference voice audio.")
                with gr.Row():
                    vc_input_audio = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Input Audio (to convert)")
                    vc_target_audio = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Target Voice Audio")
                vc_pitch_shift = gr.Number(value=0, label="Pitch", step=0.5, interactive=True)
                vc_convert_btn = gr.Button("Run Voice Conversion")
                vc_output_files = gr.Files(label="Converted VC Audio File(s)")
                vc_output_audio = gr.Audio(label="VC Output Preview", interactive=True)

                def _vc_wrapper(input_audio_path, target_voice_audio_path, disable_watermark, pitch_shift):
                    # Defensive: None means Gradio didn't get file yet
                    if not input_audio_path or not os.path.exists(input_audio_path):
                        raise gr.Error("Please upload or record an input audio file.")
                    if not target_voice_audio_path or not os.path.exists(target_voice_audio_path):
                        raise gr.Error("Please upload or record a target/reference voice audio file.")

                    sr, out_wav = voice_conversion(
                        input_audio_path,
                        target_voice_audio_path,
                        disable_watermark=disable_watermark,
                        pitch_shift=pitch_shift
                    )
                    os.makedirs("output", exist_ok=True)
                    base = os.path.splitext(os.path.basename(input_audio_path))[0]
                    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S_%f")[:-3]
                    out_path = f"output/{base}_vc_{timestamp}.wav"
                    sf.write(out_path, out_wav, sr)
                    return [out_path], out_path  # Files and preview

                vc_convert_btn.click(
                    fn=_vc_wrapper,
                    inputs=[vc_input_audio, vc_target_audio, disable_watermark_checkbox, vc_pitch_shift],
                    outputs=[vc_output_files, vc_output_audio],
                )

        with gr.Accordion("Show Help / Instructions", open=False):
            gr.Markdown(
            """
            **What do all the main sliders and settings do?**
            ---

            ### **Text & Reference Input**
            - **Text Input:**  
              Enter the text you want to convert to speech. This can be any length, but for best results, keep sentences concise.  
            - **Text File(s) (.txt):**  
              Upload one or more plain text files. If files are uploaded, their contents override the text box input.  
              - *Tip: You can drag-and-drop multiple `.txt` files. If you do, you can choose to generate either one combined audio file, or separate audio files for each text file (see below).*
            - **Generate Separate Audio Files Per Text File:**  
              If checked, each uploaded text file will result in a separate audio file.  
              If unchecked, all text files are merged (in alphabetical order) and a single audio file is generated.
            - **Reference Audio:**  
              (Optional) Upload or record a sample of the target voice or style. The model will attempt to mimic this reference in generated speech.

            ---

            ### **TTS Voice/Emotion Controls**
            - **Emotion Exaggeration:**  
              Controls how dramatically emotions (like excitement, sadness, etc.) are expressed.  
              - *Low values* = more monotone/neutral  
              - *1.0* = model's default expressiveness  
              - *Above 1.0* = extra dramatic
            - **CFG Weight (Classifier-Free Guidance):**  
              Governs how strictly the output should follow the input text vs. being natural and expressive.  
              - *Higher values* = more literal, less expressive  
              - *Lower values* = more natural, possibly less faithful to the input
            - **Temperature:**  
              Adds randomness/variety to speech.  
              - *Low (0.1–0.5)* = more predictable, less expressive  
              - *High (0.7–1.2)* = more variety and unpredictability in speech patterns

            - **Random Seed (0 for random):**  
              Sets the base for the random number generator.  
              - *0* = pick a new random seed each time (unique results)  
              - *Any other number* = repeatable generations (for reproducibility/debugging)

            ---

            ### **Text Processing Options**
            - **Enable Sentence Batching (Max 300 chars):**  
              Chunks the input into groups of sentences, up to the specified maximum character length per batch.  
              - *Improves natural phrasing and makes TTS more efficient.*
            - **Smart-Append Short Sentences (if batching is off):**  
              If sentence batching is disabled, this option intelligently merges very short sentences together for smoother prosody.
            - **Convert Input Text to Lowercase:**  
              Automatically lowercases the input before synthesis.  
              - *May improve consistency in pronunciation for some models.*
            - **Normalize Spacing:**  
              Removes redundant spaces and blank lines, creating cleaner input for the model.
            - **Convert 'J.R.R.' to 'J R R':**  
              Automatically converts abbreviations written with periods to a spaced-out format (improves pronunciation of initials/names).

            ---

            ### **Audio Post-Processing**
            - **Post-process with Auto-Editor:**  
              Uses [auto-editor](https://github.com/WyattBlue/auto-editor) to automatically trim silences and clean up the audio, reducing stutters and small TTS artifacts.
            - **Auto-Editor Volume Threshold:**  
              Sets the loudness level below which audio is considered silence and removed.  
              - *Higher values = more aggressive trimming.*
            - **Auto-Editor Margin (seconds):**  
              Adds a buffer before and after detected audio to avoid cutting words or breaths.
            - **Keep Original WAV (before Auto-Editor):**  
              If enabled, the unprocessed audio is also saved, alongside the cleaned-up version.
            - **Pause Between Sentences (seconds):**
              Silence between generated chunks. `0` keeps the natural pause. Sentences batched or smart-appended into one chunk keep their natural pause; turn both off for a set pause after every sentence.
            - **Pause Between Paragraphs (seconds):**
              Silence where a paragraph ends (paragraphs are separated by a blank line). `0` keeps the natural pause. While set, chunks never span two paragraphs.
              - *While either pause is set, denoising and Auto-Editor run on each chunk before the pauses are inserted, so Auto-Editor doesn't shorten them.*
            - **Normalize with ffmpeg (loudness/peak):**
              Uses `ffmpeg` to adjust output volume.  
              - *Loudness normalization* matches the volume across different audio files.  
              - *Peak normalization* ensures audio doesn't exceed a certain volume.
            - **Normalization Method:**  
              - *ebu*: Broadcast-standard loudness normalization (good for consistent perceived loudness).  
              - *peak*: Simple normalization so the loudest part is at a fixed level.
            - **EBU Target Integrated Loudness (I, dB, ebu only):**  
              Target average loudness in decibels (usually -24 dB for TV, -16 dB for podcasts).
            - **EBU True Peak (TP, dB, ebu only):**  
              Maximum peak volume in dB (e.g., -2 dB to avoid digital clipping).
            - **EBU Loudness Range (LRA, ebu only):**  
              Controls the dynamic range of the output.  
              - *Lower values* = more compressed sound; *higher values* = more dynamic range.

            ---

            ### **Output & Export Options**
            - **Export Format:**  
              Choose one or more audio formats for export:  
              - *WAV*: Uncompressed, highest quality  
              - *MP3*: Compressed, smaller files, near-universal support  
              - *FLAC*: Lossless compression, smaller than WAV but no loss in quality  
              - *Tip: You can select multiple formats to export all at once.*
            - **Disable Perth Watermark:**  
              If enabled, disables the PerthNet audio watermarking (if the model applies it by default).  
              - *Recommended for privacy or when watermarking is not needed.*

            ---

            ### **Generation Controls**
            - **Number of Generations:**  
              Produces multiple unique audio outputs in one click (for variety or "takes").  
              - *All generations will have different random seeds (unless a fixed seed is set).*
            - **Number of Candidates Per Chunk:**  
              For each chunk, generate this many TTS variants and pick the best one (based on Whisper check or duration).  
              - *More candidates can reduce artifacts, but increases processing time and VRAM use.*
            - **Max Attempts Per Candidate (Whisper check retries):**  
              How many times to retry each candidate if the Whisper sync check fails.  
              - Will keep trying new variations up to this number per candidate when failing Whisper Sync validation.  
            - **Bypass Whisper Checking:**  
              If enabled, skips speech-to-text validation (faster but riskier—may allow more TTS mistakes).  
              - *When off, each candidate is checked using Whisper for accuracy.*

            ---

            ### **Whisper Sync Options**
            - **Whisper Sync Model (with VRAM requirements):**  
              Choose which Whisper model to use for automatic speech-to-text checking (to validate each TTS chunk and reduce artifacts). There are **two different backends** you can select:

              **1. OpenAI Whisper (official, more VRAM required):**
                - *OpenAI's original Whisper models offer high accuracy, but use more VRAM, especially at larger sizes.*
                - **VRAM usage (approximate, CUDA/float16):**
                    - tiny: ~1 GB
                    - base: ~1.2–2 GB
                    - small: ~2–3 GB
                    - medium: ~5–8 GB
                    - large: ~10–13 GB
                - *medium* (~5–8 GB VRAM) is a good compromise between speed and accuracy for most users.
                - **Use this if:**  
                  - You want the "classic" Whisper experience, or your GPU has ample VRAM.

              **2. faster-whisper (SYSTRAN, highly optimized):**
                - *This is a fast, memory-efficient reimplementation of Whisper. It is nearly as accurate as the official version, but uses far less VRAM and runs significantly faster, especially on modern NVIDIA GPUs.*
                - **VRAM usage (approximate, CUDA/float16):**
                    - tiny: ~0.5 GB
                    - base: ~0.7–1.0 GB
                    - small: ~1.2–1.7 GB
                    - medium: ~2.5–4.5 GB
                    - large: ~4.5–6.5 GB
                - *Even "large" can run comfortably on a 6 GB GPU!*
                - **Use this if:**  
                  - You want faster processing and/or have limited VRAM.

            - **Accuracy/Speed Tips:**
                - **tiny**/**base** are fastest but less accurate (good for quick checks, not critical applications).
                - **small**/**medium** are a good balance for most TTS validation use-cases.
                - **large** offers best accuracy, but is only practical on powerful GPUs.

            - **Which backend should I choose?**
                - **faster-whisper** is highly recommended for most users.  
                  It will check the "Use faster-whisper (SYSTRAN) backend" box.  
                  It is typically 2× faster and uses 30–60% less VRAM than official Whisper.
                - If you experience VRAM errors with OpenAI Whisper, switch to faster-whisper or a smaller model.
                - If you want to exactly match results from the original Whisper repo, use the OpenAI Whisper backend.

            - **Note:**  
                - Model size can affect TTS generation time and GPU memory use. If you get CUDA out-of-memory errors, try a smaller model or enable "faster-whisper".

            ---

            **Summary Table: Whisper Model VRAM Usage**

            | Model   | OpenAI Whisper VRAM | faster-whisper VRAM |
            |---------|---------------------|--------------------|
            | tiny    | ~1 GB               | ~0.5 GB            |
            | base    | ~1.2–2 GB           | ~0.7–1.0 GB        |
            | small   | ~2–3 GB             | ~1.2–1.7 GB        |
            | medium  | ~5–8 GB             | ~2.5–4.5 GB        |
            | large   | ~10–13 GB           | ~4.5–6.5 GB        |

            ---

            ### **Parallel Processing & Performance**
            - **Enable Parallel Chunk Processing:**  
              Speeds up synthesis by generating multiple audio chunks at the same time.  
              - *Uses more VRAM; can speed up batch synthesis a lot on powerful GPUs.*
            - **Parallel Workers:**  
              How many chunks to process in parallel.  
              - *Set to 1 for full sequential processing (lower VRAM, slower).*
              - *Higher = more speed, but may hit VRAM limits on consumer GPUs.*

            ---

            ### **How Candidate Selection Works**
            - For each chunk, the model creates the specified number of candidate audio variations.
            - If Whisper checking is enabled:  
              - Each candidate is transcribed; candidates that match the input text closely enough pass, and the shortest passing candidate is chosen.
              - Chunks with no passing candidate are regenerated with fresh seeds, up to *Max Attempts* rounds in total.
            - If Whisper is bypassed:  
              - Generation stops at the first successful candidate for each chunk, and that candidate is used.
            - If all candidates fail validation after retries:  
              - The candidate with the highest Whisper score is used, or the one with the most text characters, depending on user settings.

            ---

            ### **Sound Words / Replacement (Advanced)**
            - **Sound Word List:**  
              (Advanced) Supply a list of word replacements in the provided format to automatically substitute or remove problematic words during synthesis.
              - *Format: "original=>replacement, nextword=>newword"*  
              - Can be used to fix tricky pronunciations or remove unwanted sound cues from the text.

            ---

            ### **Tips & Troubleshooting**
            - If you experience **slow Whisper checking or VRAM errors**, try:
              - Reducing the number of parallel workers
              - Switching to a smaller Whisper model
              - Reducing the number of candidates per chunk
            - If audio sounds choppy or cut off, try **raising the Auto-Editor margin**, or lowering the volume threshold.

            ---

            **Still have questions?**  
            This interface aims to expose every option for maximum control, but if you’re unsure, try using defaults for most sliders and options.
            """,
            elem_classes=["gr-text-center"]

            )

        # Pass through host/port/share from CLI if provided.
        # Allow serving from output/ even when it is a symlink outside the
        # working directory (e.g. to Google Drive in the Colab notebook).
        demo.launch(
            server_name=server_name,
            server_port=server_port,
            share=share,
            allowed_paths=[os.path.abspath("output"), os.path.realpath("output")],
            app_kwargs={"middleware": [Middleware(NoBufferEventStreams)]},
        )

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Chatterbox-TTS Extended UI")
    parser.add_argument("--host", default=None, help="Host/IP to bind (e.g., 0.0.0.0 for all interfaces)")
    parser.add_argument("--port", type=int, default=None, help="Port to bind (e.g., 7860)")
    parser.add_argument("--share", action="store_true", help="Enable Gradio share link")
    parser.add_argument("--public", action="store_true",
                        help="Shortcut for --host 0.0.0.0 (bind all interfaces)")
    parser.add_argument("--no-console-progress", action="store_true",
                        help="Print no progress updates to the console (for Jupyter notebooks); "
                             "the web UI still shows progress")

    args = parser.parse_args()

    # --public is a convenience alias
    if args.public and not args.host:
        args.host = "0.0.0.0"

    main(server_name=args.host, server_port=args.port, share=args.share)
