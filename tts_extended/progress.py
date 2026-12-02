"""Stop button handling and the progress bar / console progress tracker."""
import time

from .runtime import CONSOLE_PROGRESS


# ----- STOP & PROGRESS -----
import threading
from chatterbox.src.chatterbox.models.t3 import t3 as t3_module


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
