"""Gradio UI: TTS and Voice Conversion tabs."""
import os
import time
import datetime
import traceback

import gradio as gr
import soundfile as sf
from starlette.middleware import Middleware

from .settings import load_settings, save_settings, whisper_model_choices, whisper_model_map
from .denoise import DENOISE_BACKENDS, DENOISE_BACKEND_RNNOISE
from .progress import _stop_event, _fmt_secs, request_stop, ProgressTracker
from .pipeline import generate_batch_tts
from .vc import voice_conversion
from .ui_help import HELP_MARKDOWN


settings = load_settings()        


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
            HELP_MARKDOWN,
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
