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


class BackgroundJob:
    """Runs one generation at a time on a background thread and keeps its progress and result.

    The web UI polls this with short requests instead of holding a Gradio queue stream open
    for the whole job. Proxies in front of the app (Colab's iframe proxy, Cloudflare tunnels)
    may buffer or cut long-lived streams: with a stream the progress bar stayed empty and the
    page lost the job when the connection dropped. A page opened or reloaded while a job runs
    picks its progress back up, and gets the last finished result.

    An instance is also the progress callback that ProgressTracker calls: job(fraction, desc=...).
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._thread = None
        self.fraction = 0.0
        self.desc = ""
        self.result = None   # the job function's return value, set when it finishes
        self.run_id = 0      # goes up by one with every started job

    def __call__(self, fraction, desc=""):
        with self._lock:
            self.fraction = float(fraction)
            self.desc = desc

    @property
    def running(self):
        return self._thread is not None and self._thread.is_alive()

    def start(self, fn, *args, **kwargs):
        """Run fn(*args, **kwargs) on a new thread. Returns False if a job is already running."""
        with self._lock:
            if self.running:
                return False
            self.run_id += 1
            self.fraction, self.desc, self.result = 0.0, "Starting…", None
            run_id = self.run_id

            def target():
                try:
                    result = fn(*args, **kwargs)
                except BaseException as e:  # keep the error for the UI instead of losing it
                    result = e
                with self._lock:
                    if self.run_id == run_id:
                        self.result = result

            self._thread = threading.Thread(target=target, name=f"generation-{run_id}", daemon=True)
            self._thread.start()
            return True

    def wait(self, timeout=None):
        """Block until the current job finishes (for tests and scripts)."""
        thread = self._thread
        if thread is not None:
            thread.join(timeout)

    def snapshot(self):
        """(run_id, running, fraction, desc, result) read together."""
        with self._lock:
            return self.run_id, self.running, self.fraction, self.desc, self.result
