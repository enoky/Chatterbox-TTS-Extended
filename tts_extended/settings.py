"""UI settings: the settings registry, settings.json load/save, per-generation CSV/JSON export.

SETTINGS is the single list of user settings. The defaults, the Load Settings
handler, the Generate button's inputs, settings.json and the per-generation
sidecar files are all built from it. Adding a setting means adding one Setting
here, its control in ui.py (registered under the same key) and its field in
pipeline.TTSOptions; tests/test_settings_registry.py checks they agree.
"""
import copy
import os
import json
import csv
from dataclasses import dataclass
from typing import Any, Callable

from .denoise import DENOISE_BACKENDS, DENOISE_BACKEND_RNNOISE
from .mastering import MASTERING_CHOICES, MASTERING_OFF, ROOM_MAX_PERCENT


SETTINGS_PATH = "settings.json"

# TTS models offered in the UI (see models.get_or_load_model).
TTS_MODEL_TURBO = "Chatterbox-Turbo"
TTS_MODEL_ORIGINAL = "Chatterbox (original)"
TTS_MODELS = [TTS_MODEL_TURBO, TTS_MODEL_ORIGINAL]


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

_DEFAULT_WHISPER_LABEL = "medium (~5–8 GB OpenAI / ~2.5–4.5 GB faster-whisper)"

_DEFAULT_TEXT = """Three Rings for the Elven-kings under the sky,

Seven for the Dwarf-lords in their halls of stone,

Nine for Mortal Men doomed to die,

One for the Dark Lord on his dark throne

In the Land of Mordor where the Shadows lie.

One Ring to rule them all, One Ring to find them,

One Ring to bring them all and in the darkness bind them

In the Land of Mordor where the Shadows lie."""


# ---- Converting values read back from a settings file (see settings_from_file_data) ----
# Each takes the loaded value (or the setting's load_default when the key is
# missing) and the load_default, and returns the value to put in the control.

def _as_is(x, default):
    return x


def _as_float(x, default):
    try:
        return float(x)
    except Exception:
        return default


def _as_int(x, default):
    try:
        return int(x)
    except Exception:
        return default


def _as_bool(x, default):
    if isinstance(x, bool):
        return x
    if isinstance(x, (int, float)):
        return bool(x)
    if isinstance(x, str):
        return x.strip().lower() in {"1", "true", "yes", "on"}
    return default


def _as_whisper_label(x, default):
    # Older files may hold the model code ("medium") instead of the dropdown label
    if x not in whisper_model_map:
        inv = {v: k for k, v in whisper_model_map.items()}
        x = inv.get(x, default)
    return x


def _as_normalize_method(x, default):
    # Guard against legacy/bad numeric values
    if isinstance(x, (int, float)) or x not in {"ebu", "peak"}:
        return default
    return x


def _as_tts_model(x, default):
    if x not in TTS_MODELS:
        return default
    return x


def _as_denoise_backend(x, default):
    if x not in DENOISE_BACKENDS:
        return default
    return x


def _as_mastering_preset(x, default):
    if x not in MASTERING_CHOICES:
        return default
    return x


def _as_room_percent(x, default):
    return min(max(_as_float(x, default), 0.0), float(ROOM_MAX_PERCENT))


_SAME_AS_DEFAULT = object()


@dataclass(frozen=True)
class Setting:
    """One user setting."""
    key: str                  # name in settings.json, the sidecar files and the UI's controls dict
    param: str                # TTSOptions field it feeds ("text" is passed separately)
    default: Any              # value for a fresh install (default_settings)
    load: Callable = _as_is   # converts a value read back from a settings file
    # Value used when a loaded settings file lacks the key, if not `default`
    load_default: Any = _SAME_AS_DEFAULT

    @property
    def missing_value(self):
        return self.default if self.load_default is _SAME_AS_DEFAULT else self.load_default


# The order is the order of settings.json's keys.
SETTINGS = [
    Setting("text_input", "text", _DEFAULT_TEXT, load_default=""),
    # Files saved before Turbo was added were made with the original model.
    Setting("tts_model_dropdown", "tts_model", TTS_MODEL_TURBO, _as_tts_model, load_default=TTS_MODEL_ORIGINAL),
    Setting("exaggeration_slider", "exaggeration_input", 0.5, _as_float),
    Setting("temp_slider", "temperature_input", 0.75, _as_float),
    Setting("seed_input", "seed_num_input", 0, _as_int),
    Setting("cfg_weight_slider", "cfgw_input", 1.0, _as_float),
    Setting("use_pyrnnoise_checkbox", "use_pyrnnoise", False, _as_bool),
    Setting("use_auto_editor_checkbox", "use_auto_editor", False, _as_bool),
    Setting("threshold_slider", "ae_threshold", 0.06, _as_float),
    Setting("margin_slider", "ae_margin", 0.2, _as_float),
    Setting("export_format_checkboxes", "export_formats", ["flac", "mp3"], load_default=["wav"]),
    Setting("enable_batching_checkbox", "enable_batching", False, _as_bool),
    Setting("to_lowercase_checkbox", "to_lowercase", True, _as_bool),
    Setting("normalize_spacing_checkbox", "normalize_spacing", True, _as_bool),
    Setting("fix_dot_letters_checkbox", "fix_dot_letters", True, _as_bool),
    Setting("remove_reference_numbers_checkbox", "remove_reference_numbers", True, _as_bool),
    Setting("keep_original_checkbox", "keep_original_wav", False, _as_bool),
    Setting("smart_batch_short_sentences_checkbox", "smart_batch_short_sentences", True, _as_bool),
    Setting("disable_watermark_checkbox", "disable_watermark", True, _as_bool, load_default=False),
    Setting("num_generations_input", "num_generations", 1, _as_int),
    Setting("normalize_audio_checkbox", "normalize_audio", False, _as_bool),
    Setting("normalize_method_dropdown", "normalize_method", "ebu", _as_normalize_method),
    Setting("normalize_level_slider", "normalize_level", -24, _as_float),
    Setting("normalize_tp_slider", "normalize_tp", -2, _as_float),
    Setting("normalize_lra_slider", "normalize_lra", 7, _as_float),
    Setting("mastering_preset_dropdown", "mastering_preset", MASTERING_OFF, _as_mastering_preset),
    Setting("mastering_room_slider", "mastering_room", 0.0, _as_room_percent),
    Setting("num_candidates_slider", "num_candidates_per_chunk", 3, _as_int),
    Setting("max_attempts_slider", "max_attempts_per_candidate", 3, _as_int),
    Setting("bypass_whisper_checkbox", "bypass_whisper_checking", False, _as_bool),
    Setting("whisper_model_dropdown", "whisper_model_name", _DEFAULT_WHISPER_LABEL, _as_whisper_label),
    Setting("enable_parallel_checkbox", "enable_parallel", True, _as_bool),
    Setting("num_parallel_workers_slider", "num_parallel_workers", 4, _as_int),
    Setting("use_longest_transcript_on_fail_checkbox", "use_longest_transcript_on_fail", True, _as_bool),
    Setting("sound_words_field", "sound_words_field", ""),
    Setting("use_faster_whisper_checkbox", "use_faster_whisper", True, _as_bool),
    Setting("reject_trailing_noise_checkbox", "reject_trailing_noise", True, _as_bool),
    Setting("separate_files_checkbox", "generate_separate_audio_files", False, _as_bool),
    Setting("denoise_backend_dropdown", "denoise_backend", DENOISE_BACKEND_RNNOISE, _as_denoise_backend),
    Setting("sentence_gap_slider", "sentence_gap", 0.0, _as_float),
    Setting("paragraph_gap_slider", "paragraph_gap", 0.0, _as_float),
]

SETTING_KEYS = [s.key for s in SETTINGS]


def default_settings():
    return {s.key: copy.deepcopy(s.default) for s in SETTINGS}


def settings_from_file_data(loaded):
    """
    Values for every setting from a loaded settings/sidecar JSON dict, in
    SETTINGS order, converting types and older formats. Keys missing from the
    file get each setting's missing_value.
    """
    return {s.key: s.load(loaded.get(s.key, s.missing_value), s.missing_value) for s in SETTINGS}
