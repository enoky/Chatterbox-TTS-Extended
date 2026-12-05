"""Tests that the settings registry, the UI and the pipeline agree."""
import dataclasses
import json
import types

import pytest

from test_candidate_generation import _import_app


@pytest.fixture(scope="module")
def app():
    app = _import_app()
    import tts_extended.settings  # noqa: F401
    import tts_extended.ui  # noqa: F401
    return app


@pytest.fixture
def built_ui(app, monkeypatch, tmp_path):
    """Build the Gradio UI without launching it. Returns (demo, config)."""
    import gradio as gr
    monkeypatch.chdir(tmp_path)  # keep settings.json reads/writes out of the repo
    captured = {}
    monkeypatch.setattr(gr.Blocks, "launch", lambda self, *a, **k: captured.setdefault("demo", self))
    app.ui.main()
    demo = captured["demo"]
    return demo, demo.get_config_file()


def test_keys_and_params_are_unique(app):
    s = app.settings
    assert len(set(s.SETTING_KEYS)) == len(s.SETTINGS)
    assert len({x.param for x in s.SETTINGS}) == len(s.SETTINGS)


def test_settings_and_tts_options_fields_match(app):
    # Every setting but the text becomes a TTSOptions field (options_from_settings),
    # and every field but the reference audio comes from a setting.
    fields = {f.name for f in dataclasses.fields(app.pipeline.TTSOptions)}
    assert {x.param for x in app.settings.SETTINGS} - {"text"} == fields - {"audio_prompt_path_input"}


def test_defaults_survive_a_save_and_load(app):
    s = app.settings
    loaded = s.settings_from_file_data(json.loads(json.dumps(s.default_settings())))
    assert loaded == s.default_settings()


def test_default_settings_returns_fresh_lists(app):
    s = app.settings
    s.default_settings()["export_format_checkboxes"].append("wav")
    assert s.default_settings()["export_format_checkboxes"] == ["flac", "mp3"]


def test_loading_converts_older_and_bad_values(app):
    s = app.settings
    values = s.settings_from_file_data({
        "whisper_model_dropdown": "small",
        "normalize_method_dropdown": 3,
        "denoise_backend_dropdown": "bogus",
        "seed_input": "12",
        "temp_slider": "x",
        "bypass_whisper_checkbox": "Yes",
    })
    assert values["whisper_model_dropdown"] == s.whisper_model_choices[2]
    assert values["normalize_method_dropdown"] == "ebu"
    assert values["denoise_backend_dropdown"] == "RNNoise (fast)"
    assert values["seed_input"] == 12
    assert values["temp_slider"] == 0.75
    assert values["bypass_whisper_checkbox"] is True


def test_keys_missing_from_a_loaded_file_use_load_defaults(app):
    values = app.settings.settings_from_file_data({})
    assert values["text_input"] == ""
    assert values["export_format_checkboxes"] == ["wav"]
    assert values["disable_watermark_checkbox"] is False
    assert values["num_candidates_slider"] == 3


def test_ui_wires_every_setting_into_load_and_generate(built_ui, app):
    demo, cfg = built_ui
    labels = {c["id"]: c.get("props", {}).get("label") for c in cfg["components"]}
    deps = {getattr(bf.fn, "__name__", None): d for d, bf in zip(cfg["dependencies"], demo.fns.values())}
    n = len(app.settings.SETTINGS)
    load, run = deps["apply_settings_json"], deps["start_generation"]
    assert len(load["outputs"]) == n + 2 and len(run["inputs"]) == n + 2
    # Load Settings writes to the same controls Generate reads, in the same order
    assert load["outputs"] == run["inputs"]
    assert labels[run["inputs"][0]] == "Text File(s) (.txt)"
    assert labels[run["inputs"][1]] == "Reference Audio (Optional)"


def test_load_settings_values_line_up_with_outputs(built_ui, app, tmp_path):
    demo, cfg = built_ui
    data = {**app.settings.default_settings(), "audio_prompt_path_input": "ref.wav", "seed_input": 42}
    path = tmp_path / "s.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    out = app.ui.apply_settings_json(types.SimpleNamespace(name=str(path)))
    assert out[:2] == [None, "ref.wav"]
    assert dict(zip(app.settings.SETTING_KEYS, out[2:]))["seed_input"] == 42


def test_generate_passes_each_control_to_its_parameter(built_ui, app, monkeypatch):
    demo, cfg = built_ui
    run_fn = next(bf.fn for bf in demo.fns.values() if getattr(bf.fn, "__name__", None) == "start_generation")
    received = {}

    def fake_generate(text, text_file, options, tracker=None):
        received.update(dataclasses.asdict(options), text=text, text_file=text_file)
        return []
    monkeypatch.setattr(app.ui, "generate_batch_tts", fake_generate)
    values = [f"value-{i}" for i in range(len(app.settings.SETTINGS))]
    run_fn("files", "ref.wav", *values)
    app.ui.JOB.wait(10)
    assert received.pop("text_file") == "files"
    assert received.pop("audio_prompt_path_input") == "ref.wav"
    assert received == {x.param: v for x, v in zip(app.settings.SETTINGS, values)}
    saved = json.load(open("settings.json", encoding="utf-8"))
    assert [saved[k] for k in app.settings.SETTING_KEYS] == values
