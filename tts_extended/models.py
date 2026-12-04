"""Loading and VRAM management for the TTS, VC and Whisper models."""
import gc
import time

import numpy as np
import torch
import whisper

from chatterbox.src.chatterbox.tts import ChatterboxTTS
from chatterbox.src.chatterbox.tts_turbo import ChatterboxTurboTTS
from chatterbox.src.chatterbox.vc import ChatterboxVC

from .runtime import DEVICE
from .settings import TTS_MODEL_TURBO, TTS_MODEL_ORIGINAL, TTS_MODELS, load_settings

_TTS_CLASSES = {TTS_MODEL_TURBO: ChatterboxTurboTTS, TTS_MODEL_ORIGINAL: ChatterboxTTS}


try:
    from faster_whisper import WhisperModel as FasterWhisperModel
    _FASTER_WHISPER_AVAILABLE = True
except Exception as _fw_err:
    print(f"[WARN] faster-whisper unavailable ({_fw_err}); OpenAI Whisper will be used instead.")
    FasterWhisperModel = None
    _FASTER_WHISPER_AVAILABLE = False


# === VC TAB (NEW) ===

VC_MODEL = None  # Reuse the global DEVICE defined earlier

def get_or_load_vc_model():
    global VC_MODEL
    if VC_MODEL is None:
        VC_MODEL = ChatterboxVC.from_pretrained(DEVICE)
    return VC_MODEL


MODEL = None
MODEL_NAME = None  # which of TTS_MODELS is loaded in MODEL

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


def get_or_load_model(name=None):
    """The TTS model `name` (one of TTS_MODELS), loading it on first use. Asking for a
    different model than the loaded one unloads that first. With no name: the loaded
    model, or else the one chosen in settings.json."""
    global MODEL, MODEL_NAME
    if name is None:
        name = MODEL_NAME or load_settings().get("tts_model_dropdown", TTS_MODEL_TURBO)
    if name not in TTS_MODELS:
        print(f"[WARN] Unknown TTS model {name!r}; using {TTS_MODEL_TURBO}.")
        name = TTS_MODEL_TURBO
    if MODEL is not None and name != MODEL_NAME:
        print(f"Switching TTS model: {MODEL_NAME} -> {name}")
        MODEL = None
        MODEL_NAME = None
        _free_vram()
    if MODEL is None:
        print(f"{name} not loaded, initializing...")
        MODEL = _TTS_CLASSES[name].from_pretrained(DEVICE)
        MODEL_NAME = name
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
