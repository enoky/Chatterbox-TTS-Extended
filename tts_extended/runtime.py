"""Process-wide setup: console-progress flag, CUDA library paths, device and determinism.

Import this module before anything else (Chatter.py does): it sets environment
variables that tqdm and huggingface_hub read when they are imported."""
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


import torch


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
