# 🚀 Chatterbox-TTS-Extended — All Features & Technical Explanations

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/enoky/Chatterbox-TTS-Extended/blob/main/Chatterbox_TTS_Extended_Colab.ipynb) [![Run on RunPod](https://img.shields.io/badge/Run_on-RunPod-673AB7)](#run-on-runpod)

Chatterbox-TTS-Extended is a *power-user TTS pipeline* for advanced single and batch speech synthesis, voice conversion, and artifact-reduced audio generation. It is based on [Chatterbox-TTS](https://github.com/resemble-ai/chatterbox) and uses [Chatterbox-Turbo](https://huggingface.co/ResembleAI/chatterbox-turbo) by default (the original Chatterbox model is still available from the **TTS Model** dropdown), and adds:

- **Multi-file input & batch output**
- **Custom candidate generation & validation**
- **Rich audio post-processing**
- **Whisper/faster-whisper validation**
- **Voice conversion (VC) tab**
- **Full-featured persistent UI with parallelism and artifact reduction**
- **Optional audio denoising - removes most artifacts** (fast RNNoise, or higher-quality DeepFilterNet3)

---

## 📋 Table of Contents

- [Feature Summary Table](#feature-summary-table)
- [Text Input & File Handling](#text-input--file-handling)
- [Reference Audio](#reference-audio)
- [Voice/Emotion/Synthesis Controls](#voiceemotionsynthesis-controls)
- [Batching, Chunking & Grouping](#batching-chunking--grouping)
- [Text Preprocessing](#text-preprocessing)
- [Audio Post-Processing](#audio-post-processing)
- [Export & Output Options](#export--output-options)
- [Generation Logic & Quality Control](#generation-logic--quality-control)
- [Whisper Sync & Validation](#whisper-sync--validation)
- [Parallel Processing & Performance](#parallel-processing--performance)
- [Persistent Settings & UI](#persistent-settings--ui)
- [🎙️ Voice Conversion (VC) Tab](#️-voice-conversion-vc-tab)
- [Tips & Troubleshooting](#tips--troubleshooting)
- [Installation](#-installation)
- [Feedback & Contributions](#-feedback--contributions)
- [Known Bugs](#known-bugs)

---

## Feature Summary Table

| Feature                                   | UI Exposed?   | Script Logic |
| ----------------------------------------- | ------------- | ------------ |
| Text input (box + multi-file upload)      | ✔             | Yes          |
| Reference audio (conditioning)            | ✔             | Yes          |
| Separate/merge file output                | ✔             | Yes          |
| TTS model: Chatterbox-Turbo / original    | ✔             | Yes          |
| Emotion, CFG, temperature, seed           | ✔             | Yes          |
| Batch/smart-append/split (sentences)      | ✔             | Yes          |
| Sound word remove/replace                 | ✔             | Yes          |
| Inline reference number removal           | ✔             | Yes          |
| Dot-letter ("J.R.R.") correction          | ✔             | Yes          |
| Lowercase & whitespace normalization      | ✔             | Yes          |
| Auto-Editor post-processing               | ✔             | Yes          |
| Sentence & paragraph pauses               | ✔             | Yes          |
| **Denoising (RNNoise / DeepFilterNet3)**  | ✔             | Yes          |
| FFmpeg normalization (EBU/peak)           | ✔             | Yes          |
| Mastering presets (YouTube, Warm, room)   | ✔             | Yes          |
| WAV/MP3/FLAC export                       | ✔             | Yes          |
| Candidates per chunk, retries, fallback   | ✔             | Yes          |
| Parallelism (workers)                     | ✔             | Yes          |
| Whisper/faster-whisper backend            | ✔             | Yes          |
| Persistent settings (JSON/CSV per output) | ✔             | Yes          |
| Settings load/save in UI                  | ✔             | Yes          |
| Audio preview & download                  | ✔             | Yes          |
| Help/Instructions                         | ✔ (Accordion) | Yes          |
| Voice Conversion (VC tab)                 | ✔             | Yes          |

---

## Text Input & File Handling

- **Text box:** For direct text entry (single or multi-line).
- **Multi-file upload:** Drag-and-drop any number of `.txt` files.
  - Choose to merge them into one audio or process **each as a separate output** (toggle in the UI).
  - Outputs are named for sorting and reproducibility.
- **Reference audio input:** Upload or record a sample to condition the generated voice.
- **Settings file support:** Load or save all UI settings as JSON for easy workflow repeatability.

---

## Reference Audio

- **Voice Prompt (Conditioning):**
  - Upload or record an audio reference.
  - The TTS engine mimics the style, timbre, or emotion from the provided sample.
  - Handles missing/invalid reference audio gracefully.

---

## Voice/Emotion/Synthesis Controls

- **TTS Model:**
  - **Chatterbox-Turbo** (default): 350M-parameter model with a distilled 2-step audio decoder, so it generates faster and uses less VRAM. Works best with a reference clip longer than 5 seconds. Write paralinguistic tags in the text, such as `[laugh]`, `[chuckle]`, `[sigh]` or `[cough]`, to have them performed. Turbo has no emotion exaggeration or CFG, so those sliders are disabled while it is selected.
  - **Chatterbox (original)**: the original 500M model, with emotion exaggeration and CFG.
  - Each model downloads from Hugging Face on first use; switching unloads the other to free VRAM. Settings files saved before Turbo was added load with the original model selected.
- **Emotion exaggeration** (original model only): Slider (0 = flat/neutral, 1 = normal, 2 = exaggerated emotion).
- **CFG Weight/Pace** (original model only): Controls strictness and speech pacing. High = literal, monotone. Low = expressive, dynamic.
- **Temperature:** Controls voice randomness/variety.
- **Random seed:** 0 = new random each run. Any number = repeatable generations.

---

## Batching, Chunking & Grouping

- **Sentence batching:** Groups sentences up to ~300 characters per chunk (adjustable in code).
- **Smart-append short sentences:** When batching is off, merges very short sentences for smoother prosody.
- **Recursive long sentence splitting:** Automatically splits long sentences at `; : - ,` or by character count.
- **Parallel chunk processing:** Multiple chunks are generated at once for speed (user control).

---

## Text Preprocessing

- **Lowercase conversion:** Makes all text lowercase (optional).
- **Whitespace normalization:** Strips extra spaces/newlines.
- **Dot-letter fix:** Converts `"J.R.R."` to `"J R R"` to improve initialisms and names.
- **Inline reference number removal:** Automatically removes numbers after sentence-ending punctuation (e.g., `.188` or `.”3`).
- **Sound word removal/replacement:** Configurable list for unwanted noises or phrases, e.g., `um`, `ahh`, or mappings like `zzz=>sigh`.
  - Handles standalone words, possessives, quoted patterns, and dash/punctuation-only removals.
  - Only whole words are replaced (`Er=>air` changes "Er's" but never "Peter's"), and an apostrophe or closing quote after the word is kept as written.
  - Doubles as a **pronunciation list**: one `Name=>respelling` per line, such as `Iamblichus=>eye-am-blih-kus`. Write respellings in lowercase with hyphens: the cleanup splits a word where a lowercase letter meets a capital (`poyMANdreez` becomes `poy MANdreez`), and a capitalised syllable may be read as letters. Save the list in a settings file to reuse it.

---

## Audio Post-Processing

- **Denoising:**
  - Optional toggle for almost 100% artifact removal.
  - Runs **before** Auto-Editor and normalization.
  - Pick a backend in the **Denoise backend** dropdown: **RNNoise (fast)** (default) or **DeepFilterNet3 (higher quality, slower)**.
- **RNNoise backend:**
  - Uses ffmpeg's built-in `arnndn` filter with the bundled model `rnnoise_models/sh.rnnn` (from [GregorR/rnnoise-models](https://github.com/GregorR/rnnoise-models)); one ffmpeg call, roughly 15x faster than pyrnnoise.
  - Falls back to the pyrnnoise Python API if your ffmpeg build lacks `arnndn` (ffmpeg 4.3+ includes it) or the model file is missing.
  - Audio is processed at **48 kHz mono**; output is restored to the original sample rate.
- **DeepFilterNet3 backend:**
  - Uses the official standalone `deep-filter` binary from [DeepFilterNet v0.5.6](https://github.com/Rikorose/DeepFilterNet/releases/tag/v0.5.6) (the `deepfilternet` Python package doesn't support numpy 2 / Python 3.12+).
  - On first use, the binary for your platform (~30 MB; Windows x64, macOS Intel/Apple Silicon, Linux x64/arm64) is downloaded into `deepfilternet/` and checked against a pinned SHA-256.
  - To use your own copy instead, put `deep-filter` on your PATH or set the `DEEP_FILTER_BIN` environment variable to its path.
  - Delay-compensated, so the output stays aligned with the input at the original length and sample rate.
  - Falls back to RNNoise if the binary can't be found, downloaded, or run.
- **Auto-Editor integration:**
  - Trims silences/stutters/artifacts after generation.
  - **Threshold** and **margin** are adjustable in UI.
  - **Option to keep original WAV** before cleanup.
- **Pauses between sentences and paragraphs:**
  - **Pause Between Sentences** sets the silence between generated chunks; **Pause Between Paragraphs** sets the silence where a paragraph ends. Paragraphs are separated by a blank line.
  - `0` (the default) leaves the natural pause, as before. For a boundary set above `0`, the silence at the ends of the two chunks is trimmed and exactly that much silence is inserted, so pauses are consistent.
  - The sentence pause applies between chunks. Sentences that batching or smart-append put in the same chunk keep the model's natural pause; turn both off for a set pause after every sentence.
  - While a paragraph pause is set, chunks never span two paragraphs, so a very short paragraph (such as a heading) is generated as its own chunk.
  - While either pause is set, denoising and Auto-Editor run on each chunk before the pauses are inserted, so Auto-Editor doesn't cut them back down to its margin.
- **FFmpeg normalization:**
  - **EBU R128:** Target loudness, true peak, dynamic range.
  - **Peak:** Quick normalization to prevent clipping.
  - All normalization parameters are user-adjustable.
- **Mastering presets (Pedalboard):**
  - **YouTube Narration:** high-pass, gentle EQ (less mud, more presence and air), 3:1 compression, then -14 LUFS integrated loudness with a -1.5 dB peak limiter.
  - **YouTube Narration (Warm):** the same, plus low-mid warmth (160 Hz), gentle low-band saturation and firmer 4:1 compression for a fuller sound.
  - **Room Ambience:** optional short small-room ambience (about 0.25 s; 0–30%, 3–8 is subtle). The output becomes stereo with the voice centred and only the reverb stereo, so it stays mono-compatible.
  - Runs after denoising and Auto-Editor, and replaces FFmpeg normalization when on.
  - Optional: needs `pedalboard` (in `requirements.txt`); skipped with a warning if it isn't installed.

---

## Export & Output Options

- **Multiple audio formats:** WAV (uncompressed), MP3 (320k), FLAC (lossless). Any/all selectable in UI.
- **Output file naming:** Each output includes base name, timestamp, generation, and seed for tracking.
- **Batch export:** If “separate files” is checked, each uploaded text file gets its own processed output.
- **Disable watermarking:** Optional toggle to disable watermarking during generation.

---

## Generation Logic & Quality Control

- **Number of generations:** Produce multiple different outputs at once (“takes”).  
- **Candidates per chunk:** For each chunk, generate multiple variants.  
- **Max attempts:** If no candidate for a chunk passes Whisper validation, regenerate that chunk with fresh seeds, up to N rounds in total (1 = no retries). Also retries a candidate whose generation errors out.  
- **Deterministic seeding:** A per-chunk/per-candidate/per-attempt/per-retry-round seed is derived from the base seed for reproducibility.  
- **Fallback strategies:** If all candidates fail validation, use the longest transcript or highest similarity score.

---

## Whisper Sync & Validation

- **Backends:** Choose **OpenAI Whisper** or **faster-whisper** (SYSTRAN), with multiple model sizes (VRAM vs. speed tradeoff).
- **Per-chunk validation:** Each audio chunk is transcribed and compared to its intended text.
- **Bypass option:** Skip Whisper entirely (faster, but may allow more TTS errors).
- **Use-longest-transcript-on-fail:** Optional fallback if no candidate passes validation.
- **faster-whisper on GPU:** CTranslate2 needs the CUDA 12 cuBLAS runtime, installed by `nvidia-cublas-cu12` in `requirements.txt` and picked up automatically at startup. If it can't use the GPU, the app falls back to faster-whisper on CPU (int8), and if faster-whisper can't load at all, to OpenAI Whisper; the console shows a `[WARN]` with the reason.

---

## Parallel Processing & Performance

- **Full parallelism:** User-configurable worker count (default 4).
- **Worker control:** Set to 1 for low-memory or debugging, higher for speed.
- **VRAM management:** Clears Whisper model and GPU cache after validation to avoid leaks.
- **Fast decoding on NVIDIA GPUs:** The speech-token model runs in fp16 and replays each decode step as a CUDA graph, about 2.5–3× faster than the plain loop and ~1 GB less VRAM. Speech tokens match the full-precision output.
  - `CHATTERBOX_T3_DTYPE=fp32|fp16|bf16` overrides the precision (default `auto`: fp16 on CUDA, fp32 on CPU).
  - `CHATTERBOX_CUDA_GRAPHS=0` turns off CUDA graphs. The app also falls back on its own if graph capture fails.

---

## Persistent Settings & UI

- **JSON settings:** UI choices are saved/restored automatically; import/export supported.
- **Per-output settings artifacts:** Each output also writes a `.settings.json` and `.settings.csv` capturing all parameters and output filenames.
- **Complete Gradio UI:** All options available as toggles, sliders, dropdowns, checkboxes, and file pickers.
- **Audio preview & download:** Listen to or download any generated output from the UI.
- **Help/Instructions:** Accordion with detailed guidance for each setting.

---

## 🎙️ Voice Conversion (VC) Tab

Convert any voice to sound like another!

**The Voice Conversion tab lets you:**
- Upload or record the **input audio** (the voice to convert).
- Upload or record the **target/reference voice** (the voice to match).
- Adjust pitch (optional)
- Click **Run Voice Conversion** — get a new audio file with the same words but the target voice!

**Technical highlights:**
- Handles long audio by splitting into overlapping chunks and recombining with crossfades.
- Output matches the model’s sample rate and fidelity.
- Automatic chunking and processing—no manual intervention needed.
- **Pitch shift** control.
- Option to **disable watermarking**.

---

## Tips & Troubleshooting

- **Background noise in output?**
  - Enable **denoising** in the UI to clean up artifacts; try the **DeepFilterNet3** backend for higher quality.
  - Denoising runs before Auto-Editor and normalization for best results.
- **Out of VRAM or slow?**
  - Lower parallel workers, pick a smaller/faster Whisper model, reduce candidates.
- **Artifacts/Errors?**
  - Increase candidates/retries, adjust Auto-Editor threshold/margin, refine sound word replacements.
- **Choppy audio?**
  - Increase Auto-Editor margin; lower threshold.
- **Sentences or paragraphs run together?**
  - Set **Pause Between Sentences** and/or **Pause Between Paragraphs**; separate paragraphs in your text with a blank line.
- **Reproducibility**
  - Set a fixed random seed.

---

## 📝 Installation

### Run free on Google Colab

No local GPU? Click the **Open in Colab** badge at the top of this page, switch the runtime to a **T4 GPU**, and run the cells in order. The Launch cell prints a public `trycloudflare.com` link (a free Cloudflare quick tunnel, since Gradio's `gradio.live` share servers often refuse Colab) and also embeds the UI in the notebook. Outputs can be saved to Google Drive or downloaded as a zip.

Generations and voice conversions run on the server, not in your browser tab: if the page disconnects or you reload it, the job keeps going, and the reloaded page shows its progress and then its result.

### Run on RunPod

Want a bigger or faster GPU? Use [`Chatterbox_TTS_Extended_RunPod.ipynb`](Chatterbox_TTS_Extended_RunPod.ipynb) on a [RunPod](https://www.runpod.io/) GPU pod:

1. Create a pod from an official **RunPod PyTorch** template (12 GB+ VRAM, ~30 GB volume disk) and add **7860** to its exposed HTTP ports.
2. Open **Jupyter Lab**, then in a terminal run `cd /workspace && git clone https://github.com/enoky/Chatterbox-TTS-Extended.git`.
3. Open `Chatterbox-TTS-Extended/Chatterbox_TTS_Extended_RunPod.ipynb` and run the cells in order.

The Launch cell prints the pod's `https://<pod-id>-7860.proxy.runpod.net` link. If port 7860 isn't exposed, it falls back to a Cloudflare tunnel. The repo, outputs and downloaded models are kept on the `/workspace` volume, so they survive pod restarts. Python packages don't, so re-run the first two cells after a restart.

### Run locally

Requires **Python 3.12+** and **[FFmpeg](https://ffmpeg.org/download.html)** (on PATH).

Clone the repo:
```bash
git clone https://github.com/enoky/Chatterbox-TTS-Extended.git
```

Install requirements:
```bash
pip install --force-reinstall -r requirements.txt
# If needed, try requirements.base.with.versions.txt or requirements_frozen.txt
```

### Updating dependencies

`requirements.txt` pins exact versions for reproducible installs. When upgrading a
package, update its version in `requirements.txt` and reinstall:

```bash
pip install --upgrade <package>
pip install --force-reinstall -r requirements.txt
```
After adjusting versions, run the test suite to ensure everything works as expected.

Run:
```bash
# Use your repo's main file. For example:
python Chatter.py
# or, if your file is named like this branch:
python zChatter.py
```

If [FFmpeg](https://ffmpeg.org/download.html) isn’t in your PATH, place the executable alongside the script or add it to PATH.

### Code layout

`Chatter.py` is only the entry point (command-line options, model preload, launch). The application lives in the `tts_extended/` package:

| Module | Contents |
|---|---|
| `runtime.py` | Console-progress flag, CUDA library paths, device selection, determinism. Imported first. |
| `settings.py` | The settings registry (`SETTINGS`: every user setting's key, pipeline parameter, default and how saved values are read back), `settings.json` load/save, per-generation CSV/JSON export |
| `models.py` | TTS, VC and Whisper model loading and VRAM offloading |
| `text_processing.py` | Text cleanup, sentence/paragraph splitting, chunk grouping, sound-word replacement |
| `candidates.py` | Seeding and per-chunk candidate generation |
| `whisper_check.py` | Whisper transcription scoring of candidates |
| `audio.py` | WAV I/O, pauses between chunks, loudness normalization, Auto-Editor |
| `denoise.py` | RNNoise (ffmpeg arnndn / pyrnnoise) and DeepFilterNet3 |
| `mastering.py` | Mastering presets (EQ, saturation, compression, room ambience, loudness target) |
| `progress.py` | Stop button handling, progress reporting, and the background job the UI polls |
| `pipeline.py` | The full TTS run: chunks → candidates → validation → post-processing → export |
| `vc.py` | Voice conversion |
| `ui.py`, `ui_help.py` | Gradio interface and its help text |

To add a setting: add a `Setting` to `SETTINGS` in `settings.py`, create its control in `ui.py` as `controls["<key>"] = gr...`, and add the matching field to `TTSOptions` in `pipeline.py`, where the pipeline reads it as `opts.<field>`. Loading, saving, the Generate wiring and the sidecar files pick it up from there. `tests/test_settings_registry.py` checks that the three places agree.

---

## 📣 Feedback & Contributions

Open an issue or pull request for suggestions, bug reports, or improvements!

---

## Known Bugs:

It seems if you use fasterwhisper for validation, sometimes it just silently crashes. Apparently this has to do with using the fasterwhisper model. It's not actually the python code. So if you are experiencing this, switch back to the original WhisperSync model. 
UPDATE: with the latest update this bug may have been resolved.
If faster-whisper fails with `Library cublas64_12.dll is not found` (or `libcublas.so.12`), run `pip install -r requirements.txt` again so `nvidia-cublas-cu12` is installed.

---


