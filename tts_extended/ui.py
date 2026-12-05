"""Gradio UI: TTS and Voice Conversion tabs."""
import os
import time
import datetime
import traceback

import gradio as gr
import soundfile as sf
from starlette.middleware import Middleware

from .settings import (
    load_settings, save_settings, whisper_model_choices,
    SETTINGS, SETTING_KEYS, settings_from_file_data,
    TTS_MODELS, TTS_MODEL_TURBO,
)
from .denoise import DENOISE_BACKENDS, DENOISE_BACKEND_RNNOISE
from .mastering import MASTERING_CHOICES, ROOM_MAX_PERCENT
from .progress import _stop_event, _fmt_secs, request_stop, ProgressTracker, BackgroundJob
from .pipeline import generate_batch_tts, options_from_settings
from .vc import voice_conversion
from .ui_help import HELP_MARKDOWN


settings = load_settings()

# The one TTS generation and the one voice conversion the app runs at a time. They live
# here, not in a browser session, so they keep going (and keep their results) when the page
# disconnects or is reloaded.
JOB = BackgroundJob()
VC_JOB = BackgroundJob()
POLL_SECONDS = 1.0


def generate_and_preview(text, text_file, options, progress=None):
    _stop_event.clear()
    tracker = ProgressTracker(progress)
    start = time.time()
    try:
        output_paths = generate_batch_tts(text, text_file, options, tracker=tracker)
    except Exception as e:
        traceback.print_exc()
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
    

def _progress_bar_html(fraction):
    pct = min(max(fraction, 0.0), 1.0) * 100
    return (
        '<div style="height:10px;border-radius:5px;overflow:hidden;'
        'background:var(--background-fill-secondary, #e5e7eb);">'
        f'<div style="width:{pct:.1f}%;height:100%;background:var(--color-accent, #f97316);'
        'transition:width 0.5s;"></div></div>'
    )


def _poll(job, failed_result):
    """The page's view of a BackgroundJob: (running, status, progress bar, result, timer).

    While the job runs, result is None (leave the outputs alone) and the timer stays on.
    Once it has finished, result is the job's return value (failed_result(error) if it
    raised) and the timer goes off, so each page gets the result once. Before any job has
    run, status and result are None as well.
    """
    _, running, fraction, desc, result = job.snapshot()
    if running:
        bar = gr.update(value=_progress_bar_html(fraction), visible=True)
        return True, f"⏳ {fraction * 100:.1f}% · {desc}", bar, None, gr.Timer(active=True)
    if isinstance(result, BaseException):
        result = failed_result(result)
    return False, None, gr.update(visible=False), result, gr.Timer(active=False)


def poll_job():
    """Values for the TTS outputs main() wires to the poll timer: Generate, Stop, status,
    progress bar, files, preview dropdown, preview audio, timer.

    Also called on page load, so a reloaded page shows a running job's progress, or the
    last result.
    """
    running, status, bar, result, timer = _poll(
        JOB, lambda e: ([], gr.update(choices=[], value=None), None, f"❌ Failed: {e}"))
    buttons = (gr.update(interactive=not running), gr.update(interactive=running))
    if result is None:
        status_update = gr.update() if status is None else status
        return (*buttons, status_update, bar, gr.update(), gr.update(), gr.update(), timer)
    files, dropdown, preview, status = result
    return (*buttons, status, bar, files, dropdown, preview, timer)


def run_voice_conversion(input_audio_path, target_voice_audio_path, disable_watermark, pitch_shift, progress=None):
    """Convert, save to output/, and return the VC tab's (files, preview, status)."""
    start = time.time()
    try:
        sr, out_wav = voice_conversion(
            input_audio_path,
            target_voice_audio_path,
            disable_watermark=disable_watermark,
            pitch_shift=pitch_shift,
            tracker=ProgressTracker(progress),
        )
        os.makedirs("output", exist_ok=True)
        base = os.path.splitext(os.path.basename(input_audio_path))[0]
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S_%f")[:-3]
        out_path = f"output/{base}_vc_{timestamp}.wav"
        sf.write(out_path, out_wav, sr)
    except Exception as e:
        traceback.print_exc()
        return [], None, f"❌ Failed after {_fmt_secs(time.time() - start)}: {e}"
    return [out_path], out_path, f"✅ Done in {_fmt_secs(time.time() - start)}: {out_path}"


def poll_vc_job():
    """Values for the VC outputs main() wires to its poll timer: Convert, status,
    progress bar, files, preview audio, timer. Also called on page load."""
    running, status, bar, result, timer = _poll(VC_JOB, lambda e: ([], None, f"❌ Failed: {e}"))
    button = gr.update(interactive=not running)
    if result is None:
        status_update = gr.update() if status is None else status
        return (button, status_update, bar, gr.update(), gr.update(), timer)
    files, preview, status = result
    return (button, status, bar, files, preview, timer)


def update_audio_preview(selected_path):
    return selected_path


def apply_settings_json(settings_json):
    """
    Values for the Load Settings outputs from an uploaded settings or sidecar
    JSON file, in the order main() wires them: the text file input (cleared),
    the reference audio, then every setting in SETTINGS order.
    """
    import json
    n_outputs = 2 + len(SETTINGS)
    if not settings_json:
        return [gr.update() for _ in range(n_outputs)]
    try:
        with open(settings_json.name, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        values = settings_from_file_data(loaded)
        return [
            None,                                       # text_file_input (cannot load)
            loaded.get("audio_prompt_path_input", ""),  # ref_audio_input (filepath string)
            *values.values(),
        ]
    except Exception as e:
        print(f"[ERROR] Failed to load settings JSON: {e}")
        return [gr.update() for _ in range(n_outputs)]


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
    controls = {}  # setting key -> its Gradio component, one per entry in SETTINGS
    with gr.Blocks() as demo:
        gr.Markdown("# 🎧 Chatterbox TTS Extended")
        with gr.Tabs():
            # TTS Tab (your original interface)
            with gr.Tab("TTS & Multi-Gen"):
                with gr.Row():
                    with gr.Column():
                        controls["text_input"] = gr.Textbox(label="Text Input", lines=6, value=settings["text_input"])
                        text_file_input = gr.File(label="Text File(s) (.txt)", file_types=[".txt"], file_count="multiple")
                        controls["separate_files_checkbox"] = gr.Checkbox(label="Generate separate audio files per text file", value=settings["separate_files_checkbox"])
                        ref_audio_input = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Reference Audio (Optional)")
                        controls["export_format_checkboxes"] = gr.CheckboxGroup(
                            choices=["wav", "mp3", "flac"],
                            value=settings["export_format_checkboxes"],  # default selection
                            label="Export Format(s): Select one or more"
                        )
                        controls["disable_watermark_checkbox"] = gr.Checkbox(label="Disable Perth Watermark", value=settings["disable_watermark_checkbox"], visible=False)
                        controls["num_generations_input"] = gr.Number(value=settings["num_generations_input"], precision=0, label="Number of Generations")
                        controls["num_candidates_slider"] = gr.Slider(1, 10, value=settings["num_candidates_slider"], step=1, label="Number of Candidates Per Chunk (after batching) - [reduces the chance of artifacts and hallucinations]")
                        controls["max_attempts_slider"] = gr.Slider(1, 10, value=settings["max_attempts_slider"], step=1, label="Max Attempts Per Chunk (1 = no Whisper retries; also retries generation errors)")
                        controls["bypass_whisper_checkbox"] = gr.Checkbox(label="Bypass Whisper Checking (use the first generated candidate; skips transcription checks and extra candidates)", value=settings["bypass_whisper_checkbox"])
                        controls["whisper_model_dropdown"] = gr.Dropdown(
                            choices=whisper_model_choices,
                            value=settings["whisper_model_dropdown"],
                            label="Whisper Sync Model (with VRAM requirements)",
                            info="Select a Whisper model for sync/transcription; smaller models use less VRAM but are less accurate."
                        )
                        controls["use_faster_whisper_checkbox"] = gr.Checkbox(
                            label="Use faster-whisper (SYSTRAN) backend for Whisper validation (much faster, less VRAM, almost as accurate)",
                            value=settings["use_faster_whisper_checkbox"]
                        )
                        controls["reject_trailing_noise_checkbox"] = gr.Checkbox(
                            label="Reject candidates with noise after the last word (uses Whisper word timestamps; if every candidate has it, the noise is cut off)",
                            value=settings["reject_trailing_noise_checkbox"]
                        )
                        controls["enable_parallel_checkbox"] = gr.Checkbox(label="Enable Parallel Chunk Processing", value=settings["enable_parallel_checkbox"], visible=False)
                        controls["use_longest_transcript_on_fail_checkbox"] = gr.Checkbox(
                        label="When all candidates fail Whisper check, pick candidate with longest transcript (not highest fuzzy match score)",
                        value=settings["use_longest_transcript_on_fail_checkbox"]
                        )
                        controls["num_parallel_workers_slider"] = gr.Slider(1, 8, value=settings["num_parallel_workers_slider"], step=1, label="Parallel Workers - set to 1 for sequential processing")
                        load_settings_file = gr.File(label="Load Settings (.json)", file_types=[".json"])

                        with gr.Row():
                            run_button = gr.Button("Generate", variant="primary")
                            stop_button = gr.Button("Stop", variant="stop", interactive=False)
                        status_box = gr.Textbox(label="Status", value="Idle", interactive=False, lines=1)
                        progress_bar = gr.HTML(visible=False)
                        poll_timer = gr.Timer(POLL_SECONDS, active=False)
                    with gr.Column():
                        tts_model = settings["tts_model_dropdown"] if settings["tts_model_dropdown"] in TTS_MODELS else TTS_MODEL_TURBO
                        controls["tts_model_dropdown"] = gr.Dropdown(
                            choices=TTS_MODELS,
                            value=tts_model,
                            label="TTS Model",
                            info="Turbo: faster, supports tags like [laugh] [chuckle] [cough]; no exaggeration/CFG. "
                                 "Switching downloads the other model on first use.",
                        )
                        is_original = tts_model != TTS_MODEL_TURBO
                        controls["exaggeration_slider"] = gr.Slider(0.0, 2.0, value=settings["exaggeration_slider"], step=0.1, label="Emotion Exaggeration (original model only)", interactive=is_original)
                        controls["cfg_weight_slider"] = gr.Slider(0.1, 1.0, value=settings["cfg_weight_slider"], step=0.01, label="CFG Weight/Pace (original model only)", interactive=is_original)
                        controls["tts_model_dropdown"].change(
                            fn=lambda m: (gr.update(interactive=m != TTS_MODEL_TURBO),) * 2,
                            inputs=controls["tts_model_dropdown"],
                            outputs=[controls["exaggeration_slider"], controls["cfg_weight_slider"]],
                            queue=False,
                        )
                        controls["temp_slider"] = gr.Slider(0.01, 5.0, value=settings["temp_slider"], step=0.05, label="Temperature")
                        controls["seed_input"] = gr.Number(value=settings["seed_input"], label="Random Seed (0 for random)")
                        controls["enable_batching_checkbox"] = gr.Checkbox(label="Enable Sentence Batching (Max 300 chars)", value=settings["enable_batching_checkbox"])
                        controls["smart_batch_short_sentences_checkbox"] = gr.Checkbox(label="Smart-append short sentences (if batching is off)", value=settings["smart_batch_short_sentences_checkbox"])
                        controls["to_lowercase_checkbox"] = gr.Checkbox(label="Convert input text to lowercase", value=settings["to_lowercase_checkbox"])
                        controls["normalize_spacing_checkbox"] = gr.Checkbox(label="Normalize spacing (remove extra newlines and spaces)", value=settings["normalize_spacing_checkbox"])
                        controls["fix_dot_letters_checkbox"] = gr.Checkbox(label="Convert 'J.R.R.' style input to 'J R R'", value=settings["fix_dot_letters_checkbox"])
                        controls["remove_reference_numbers_checkbox"] = gr.Checkbox(
                            label="Remove inline reference numbers after sentences (e.g., '.188', '.”3')",
                            value=settings.get("remove_reference_numbers_checkbox", True)
                        )
                        
                        controls["use_pyrnnoise_checkbox"] = gr.Checkbox(
                            label="Denoise before Auto-Editor",
                            value=settings["use_pyrnnoise_checkbox"]
                        )
                        controls["denoise_backend_dropdown"] = gr.Dropdown(
                            choices=DENOISE_BACKENDS,
                            value=settings["denoise_backend_dropdown"] if settings["denoise_backend_dropdown"] in DENOISE_BACKENDS else DENOISE_BACKEND_RNNOISE,
                            label="Denoise backend",
                            info="DeepFilterNet3 downloads a ~30 MB binary on first use and falls back to RNNoise if unavailable.",
                        )

                        controls["use_auto_editor_checkbox"] = gr.Checkbox(label="Post-process with Auto-Editor", value=settings["use_auto_editor_checkbox"])
                        controls["keep_original_checkbox"] = gr.Checkbox(label="Keep original WAV (before Auto-Editor)", value=settings["keep_original_checkbox"])
                        controls["threshold_slider"] = gr.Slider(0.01, 0.5, value=settings["threshold_slider"], step=0.01, label="Auto-Editor Volume Threshold")
                        controls["margin_slider"] = gr.Slider(0.0, 2.0, value=settings["margin_slider"], step=0.1, label="Auto-Editor Margin (seconds)")

                        controls["sentence_gap_slider"] = gr.Slider(
                            0.0, 5.0, value=settings["sentence_gap_slider"], step=0.05,
                            label="Pause Between Sentences (seconds, 0 = natural)",
                            info="Silence between generated chunks. Sentences batched into one chunk keep their natural pause.",
                        )
                        controls["paragraph_gap_slider"] = gr.Slider(
                            0.0, 5.0, value=settings["paragraph_gap_slider"], step=0.05,
                            label="Pause Between Paragraphs (seconds, 0 = natural)",
                            info="Paragraphs are separated by a blank line. Chunks never span two paragraphs when this is set.",
                        )

                        controls["normalize_audio_checkbox"] = gr.Checkbox(label="Normalize with ffmpeg (loudness/peak)", value=settings["normalize_audio_checkbox"])
                        controls["normalize_method_dropdown"] = gr.Dropdown(
                            choices=["ebu", "peak"], value=settings["normalize_method_dropdown"], label="Normalization Method"
                        )
                        controls["normalize_level_slider"] = gr.Slider(
                            -70, -5, value=settings["normalize_level_slider"], step=1, label="EBU Target Integrated Loudness (I, dB, ebu only)"
                        )
                        controls["normalize_tp_slider"] = gr.Slider(
                            -9, 0, value=settings["normalize_tp_slider"], step=1, label="EBU True Peak (TP, dB, ebu only)"
                        )
                        controls["normalize_lra_slider"] = gr.Slider(
                            1, 50, value=settings["normalize_lra_slider"], step=1, label="EBU Loudness Range (LRA, ebu only)"
                        )
                        controls["mastering_preset_dropdown"] = gr.Dropdown(
                            choices=MASTERING_CHOICES,
                            value=settings["mastering_preset_dropdown"],
                            label="Mastering Preset (Pedalboard)",
                            info="EQ, compression and -14 LUFS / -1.5 dB peak; Warm adds low-mid body and gentle saturation. Replaces ffmpeg normalization when on.",
                        )
                        controls["mastering_room_slider"] = gr.Slider(
                            0, ROOM_MAX_PERCENT, value=settings["mastering_room_slider"], step=1,
                            label="Room Ambience (%, 0 = off)",
                            info="Short (0.25 s) room ambience under the voice; needs a mastering preset. 3–8 is subtle. Makes the output stereo (voice stays centred, mono-safe).",
                        )


                        controls["sound_words_field"] = gr.Textbox(
                            label="Remove/Replace Words/Sounds (newline separated or 'sound=>replacement')",
                            lines=2,
                            info="Examples: sss, ss, ahh=>um, hmm (removes/replace as standalone or quoted; not in words)",
                            value=settings["sound_words_field"]
                        )
                        missing = set(SETTING_KEYS) ^ set(controls)
                        if missing:
                            raise RuntimeError(f"Settings without a control, or controls without a setting: {sorted(missing)}")

                        # === LOAD SETTINGS FROM JSON FEATURE ===
                        load_settings_file.change(
                            fn=apply_settings_json,
                            inputs=[load_settings_file],
                            # Same order as apply_settings_json's return value
                            outputs=[text_file_input, ref_audio_input] + [controls[k] for k in SETTING_KEYS],
                        )

                        
                        

                        output_audio = gr.Files(label="Download Final Audio File(s)")
                        audio_dropdown = gr.Dropdown(label="Click to Preview Any Generated File")
                        audio_preview = gr.Audio(label="Audio Preview", interactive=True)
                        audio_dropdown.change(fn=update_audio_preview, inputs=audio_dropdown, outputs=audio_preview)

            # Generation runs on a background thread (JOB) and the page polls it with short
            # requests (queue=False), rather than holding one Gradio queue stream open for the
            # whole job: proxies such as Colab's and Cloudflare's buffer or drop long streams,
            # which left the progress bar empty and lost the job when the page disconnected.
            def start_generation(*args):
                text_file, ref_audio, *setting_values = args
                if len(setting_values) != len(SETTING_KEYS):
                    raise ValueError(f"[SETTINGS ERROR] start_generation: got {len(setting_values)} setting values for {len(SETTING_KEYS)} settings!")
                if not JOB.running:
                    values = dict(zip(SETTING_KEYS, setting_values))
                    save_settings(dict(values))
                    JOB.start(
                        generate_and_preview,
                        values["text_input"], text_file, options_from_settings(values, ref_audio),
                        progress=JOB,
                    )
                # If a job was already running (started from another tab), this page follows it.
                return poll_job()

            poll_outputs = [run_button, stop_button, status_box, progress_bar,
                            output_audio, audio_dropdown, audio_preview, poll_timer]
            run_button.click(
                fn=start_generation,
                # Same order as start_generation's arguments
                inputs=[text_file_input, ref_audio_input] + [controls[k] for k in SETTING_KEYS],
                outputs=poll_outputs,
                queue=False,
                show_progress="hidden",
            )
            poll_timer.tick(fn=poll_job, outputs=poll_outputs, queue=False, show_progress="hidden")
            demo.load(fn=poll_job, outputs=poll_outputs, queue=False, show_progress="hidden")
            stop_button.click(fn=request_stop, outputs=[status_box], queue=False)


            # === VC TAB: Voice Conversion Tab ===
            with gr.Tab("Voice Conversion (VC)"):
                gr.Markdown("## Voice Conversion\nConvert one speaker's voice to sound like another speaker using a target/reference voice audio.")
                with gr.Row():
                    vc_input_audio = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Input Audio (to convert)")
                    vc_target_audio = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Target Voice Audio")
                vc_pitch_shift = gr.Number(value=0, label="Pitch", step=0.5, interactive=True)
                vc_convert_btn = gr.Button("Run Voice Conversion")
                vc_status_box = gr.Textbox(label="Status", value="Idle", interactive=False, lines=1)
                vc_progress_bar = gr.HTML(visible=False)
                vc_poll_timer = gr.Timer(POLL_SECONDS, active=False)
                vc_output_files = gr.Files(label="Converted VC Audio File(s)")
                vc_output_audio = gr.Audio(label="VC Output Preview", interactive=True)

                # Runs on a background thread and is polled, like Generate on the TTS tab.
                def start_voice_conversion(input_audio_path, target_voice_audio_path, disable_watermark, pitch_shift):
                    if not VC_JOB.running:
                        # None means Gradio didn't get the file yet. The message goes in the
                        # status box: a gr.Error from a non-queued event shows no pop-up.
                        missing = None
                        if not input_audio_path or not os.path.exists(input_audio_path):
                            missing = "⚠ Please upload or record an input audio file."
                        elif not target_voice_audio_path or not os.path.exists(target_voice_audio_path):
                            missing = "⚠ Please upload or record a target/reference voice audio file."
                        if missing:
                            button, _, bar, files, preview, timer = poll_vc_job()
                            return button, missing, bar, gr.update(), gr.update(), timer
                        VC_JOB.start(
                            run_voice_conversion,
                            input_audio_path, target_voice_audio_path, disable_watermark, pitch_shift,
                            progress=VC_JOB,
                        )
                    # If a conversion was already running (started from another tab), this page follows it.
                    return poll_vc_job()

                vc_poll_outputs = [vc_convert_btn, vc_status_box, vc_progress_bar,
                                   vc_output_files, vc_output_audio, vc_poll_timer]
                vc_convert_btn.click(
                    fn=start_voice_conversion,
                    inputs=[vc_input_audio, vc_target_audio, controls["disable_watermark_checkbox"], vc_pitch_shift],
                    outputs=vc_poll_outputs,
                    queue=False,
                    show_progress="hidden",
                )
                vc_poll_timer.tick(fn=poll_vc_job, outputs=vc_poll_outputs, queue=False, show_progress="hidden")
                demo.load(fn=poll_vc_job, outputs=vc_poll_outputs, queue=False, show_progress="hidden")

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
