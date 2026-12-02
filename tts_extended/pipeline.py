"""The TTS pipeline: text -> chunks -> candidates -> Whisper validation -> post-processing -> export."""
import os
import re
import random
import datetime
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

import torch
import spaces
from pydub import AudioSegment

from deepfilter_bin import find_or_fetch_deep_filter as _find_or_fetch_deep_filter

from .runtime import DEVICE
from .settings import save_settings_csv, save_settings_json, whisper_model_map
from .text_processing import (
    normalize_whitespace, replace_letter_period_sequences, remove_inline_reference_numbers,
    split_into_sentences, split_into_paragraphs, group_into_chunks,
    parse_sound_word_field, smart_remove_sound_words,
)
from .denoise import DENOISE_BACKEND_RNNOISE, DENOISE_BACKEND_DFN3, _denoise_in_place
from .audio import (
    boundary_gaps, join_with_gaps, normalize_with_ffmpeg, _auto_editor_file,
    postprocess_chunk_for_gaps, save_wav, load_wav,
)
from .models import (
    get_or_load_model, offload_tts_model, restore_tts_model, load_whisper_backend, _free_vram,
)
from .whisper_check import WHISPER_PASS_THRESHOLD, whisper_check_mp
from .progress import _stop_event, GenerationStopped, check_stop, ProgressTracker
from .candidates import set_seed, process_one_chunk_deterministic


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


# Share of each generation's progress bar at which Whisper validation ends and
# post-processing begins. Where chunk generation ends depends on whether
# Whisper runs at all (see _generation_progress_end).
VALIDATE_END = 0.9


@dataclass
class TTSOptions:
    """Every user option for one TTS job; see process_text_for_tts."""
    audio_prompt_path_input: object
    exaggeration_input: float
    temperature_input: float
    seed_num_input: int
    cfgw_input: float
    use_pyrnnoise: bool
    use_auto_editor: bool
    ae_threshold: float
    ae_margin: float
    export_formats: list
    enable_batching: bool
    to_lowercase: bool
    normalize_spacing: bool
    fix_dot_letters: bool
    remove_reference_numbers: bool
    keep_original_wav: bool
    smart_batch_short_sentences: bool
    disable_watermark: bool
    num_generations: int
    normalize_audio: bool
    normalize_method: str
    normalize_level: float
    normalize_tp: float
    normalize_lra: float
    num_candidates_per_chunk: int
    max_attempts_per_candidate: int
    bypass_whisper_checking: bool
    whisper_model_name: str
    enable_parallel: bool
    num_parallel_workers: int
    use_longest_transcript_on_fail: bool
    sound_words_field: str
    use_faster_whisper: bool = False
    denoise_backend: str = DENOISE_BACKEND_RNNOISE
    sentence_gap: float = 0.0
    paragraph_gap: float = 0.0

    @property
    def use_gaps(self):
        """True when pauses are inserted between chunks (see _join_chunks_with_pauses)."""
        return self.sentence_gap > 0 or self.paragraph_gap > 0

    def voice_args(self):
        """The arguments process_one_chunk_deterministic takes after the seed."""
        return (self.audio_prompt_path_input, self.exaggeration_input, self.temperature_input,
                self.cfgw_input, self.disable_watermark)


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
    """
    Turn text into num_generations audio files. Each generation: generate
    candidates for every chunk, pick one per chunk (Whisper-validated unless
    bypassed), join them, post-process, export, and save a settings sidecar.
    Output paths are appended to output_paths as each generation finishes, so
    files completed before a Stop are not lost. Returns output_paths.
    """
    model = get_or_load_model()
    if not text or len(text.strip()) == 0:
        raise ValueError("No text provided.")

    opts = TTSOptions(
        audio_prompt_path_input=audio_prompt_path_input,
        exaggeration_input=exaggeration_input,
        temperature_input=temperature_input,
        seed_num_input=seed_num_input,
        cfgw_input=cfgw_input,
        use_pyrnnoise=use_pyrnnoise,
        use_auto_editor=use_auto_editor,
        ae_threshold=ae_threshold,
        ae_margin=ae_margin,
        export_formats=export_formats,
        enable_batching=enable_batching,
        to_lowercase=to_lowercase,
        normalize_spacing=normalize_spacing,
        fix_dot_letters=fix_dot_letters,
        remove_reference_numbers=remove_reference_numbers,
        keep_original_wav=keep_original_wav,
        smart_batch_short_sentences=smart_batch_short_sentences,
        disable_watermark=disable_watermark,
        num_generations=num_generations,
        normalize_audio=normalize_audio,
        normalize_method=normalize_method,
        normalize_level=normalize_level,
        normalize_tp=normalize_tp,
        normalize_lra=normalize_lra,
        num_candidates_per_chunk=num_candidates_per_chunk,
        max_attempts_per_candidate=max_attempts_per_candidate,
        bypass_whisper_checking=bypass_whisper_checking,
        whisper_model_name=whisper_model_name,
        enable_parallel=enable_parallel,
        num_parallel_workers=num_parallel_workers,
        use_longest_transcript_on_fail=use_longest_transcript_on_fail,
        sound_words_field=sound_words_field,
        use_faster_whisper=use_faster_whisper,
        denoise_backend=denoise_backend,
        sentence_gap=max(0.0, float(sentence_gap or 0)),
        paragraph_gap=max(0.0, float(paragraph_gap or 0)),
    )

    sound_words = []
    if sound_words_field and sound_words_field.strip():
        sound_words = parse_sound_word_field(sound_words_field)

    _prepare_work_dirs()
    sentence_groups, paragraph_ends = build_chunks(text, opts, sound_words)

    tracker = tracker or ProgressTracker()
    gen_end = _generation_progress_end(opts)

    output_paths = [] if output_paths is None else output_paths
    for gen_index in range(opts.num_generations):
        check_stop()
        this_seed = _generation_seed(opts.seed_num_input, gen_index)
        set_seed(this_seed)

        print(f"\033[43m[DEBUG] Starting generation {gen_index+1}/{opts.num_generations} with seed {this_seed}\033[0m")

        chunk_candidate_map = generate_chunk_candidates(
            model, opts, sentence_groups, gen_index, this_seed, tracker, gen_end)
        check_stop()

        if not opts.bypass_whisper_checking:
            selected_chunks = select_with_whisper(
                model, opts, chunk_candidate_map, sentence_groups, gen_index, this_seed, tracker, gen_end)
        else:
            selected_chunks = select_first_usable(chunk_candidate_map, sentence_groups)

        if not selected_chunks:
            print(f"\033[33m[WARNING] No audio generated in generation {gen_index+1}\033[0m")
            continue

        wav_output = _output_wav_path(input_basename, gen_index, this_seed)
        assemble_output(model, opts, selected_chunks, paragraph_ends, wav_output, gen_index, tracker)
        post_process_output(opts, wav_output, gen_index, tracker)
        gen_outputs = export_output(opts, wav_output, gen_index, tracker)
        output_paths.extend(gen_outputs)
        _remove_unexported_wav(opts, wav_output)
        save_generation_settings(opts, gen_outputs, this_seed, input_basename)
        tracker.update(gen_index, 1.0, 1.0, 1, 1, f"Generation {gen_index + 1} saved")

    print(f"\033[1;36m[DEBUG] \33[6;4;3;34;102mALL GENERATIONS COMPLETE. Outputs:\033[0m\n" + "\n".join(output_paths))
    return output_paths


# ---------------- Text -> chunks ----------------

def clean_text(t, opts, sound_words):
    """Apply the enabled text cleanups (sound words, lowercase, spacing, initials, reference numbers)."""
    if sound_words:
        t = smart_remove_sound_words(t, sound_words)
    if opts.to_lowercase:
        t = t.lower()
    if opts.normalize_spacing:
        t = normalize_whitespace(t)
    if opts.fix_dot_letters:
        t = replace_letter_period_sequences(t)
    if opts.remove_reference_numbers:
        t = remove_inline_reference_numbers(t)
    return t


def build_chunks(text, opts, sound_words):
    """
    Clean the text and split it into the chunks that are generated one by one.
    Returns (sentence_groups, paragraph_ends), where paragraph_ends[i] is True
    when chunk i is the last chunk of its paragraph.

    A paragraph pause needs to know where paragraphs end, so the text is split at
    blank lines first and chunks never span two paragraphs. Without one, the text
    is chunked as a whole.
    """
    paragraphs = split_into_paragraphs(text) if opts.paragraph_gap > 0 else [text]
    sentence_groups = []
    paragraph_ends = []
    for paragraph in paragraphs:
        paragraph = clean_text(paragraph, opts, sound_words)
        print("[DEBUG] After text cleanup:", repr(paragraph))
        sentences = split_into_sentences(paragraph)
        print(f"\033[32m[DEBUG] Split text into {len(sentences)} sentences.\033[0m")
        groups = group_into_chunks(sentences, opts.enable_batching, opts.smart_batch_short_sentences)
        if not groups:
            continue
        sentence_groups.extend(groups)
        paragraph_ends.extend([False] * (len(groups) - 1) + [True])
    if opts.paragraph_gap > 0:
        print(f"\033[32m[DEBUG] {len(paragraphs)} paragraph(s), {len(sentence_groups)} chunk(s).\033[0m")
    return sentence_groups, paragraph_ends


def _prepare_work_dirs():
    """Create temp/ and output/, and empty temp/ of the previous run's candidates."""
    os.makedirs("temp", exist_ok=True)
    os.makedirs("output", exist_ok=True)
    for f in os.listdir("temp"):
        os.remove(os.path.join("temp", f))


def _generation_progress_end(opts):
    """Share of each generation's progress bar spent generating chunks; the rest is
    Whisper validation (when enabled) and post-processing."""
    return 0.9 if opts.bypass_whisper_checking else 0.7


def _generation_seed(seed_num_input, gen_index):
    """Seed for one generation: random when the seed is 0, else seed + generation index."""
    if seed_num_input == 0:
        return random.randint(1, 2**32 - 1)
    return int(seed_num_input) + gen_index


def _cancel_and_stop_if_requested(futures):
    """If Stop was pressed, cancel the futures not yet started and raise GenerationStopped."""
    if _stop_event.is_set():
        for f in futures:
            f.cancel()
        raise GenerationStopped()


# ---------------- Candidate generation ----------------

def generate_chunk_candidates(model, opts, sentence_groups, gen_index, this_seed, tracker, gen_end):
    """Generate the candidates for every chunk. Returns {chunk_idx: [candidate, ...]}."""
    chunk_candidate_map = {}
    chunk_args = (*opts.voice_args(), opts.num_candidates_per_chunk,
                  opts.max_attempts_per_candidate, opts.bypass_whisper_checking)
    total_chunks = len(sentence_groups)
    if opts.enable_parallel:
        completed = 0
        tracker.update(gen_index, 0.0, gen_end, 0, total_chunks, f"Generating chunks 0/{total_chunks}")
        with ThreadPoolExecutor(max_workers=opts.num_parallel_workers) as executor:
            futures = [
                executor.submit(process_one_chunk_deterministic, model, group, idx, gen_index, this_seed, *chunk_args)
                for idx, group in enumerate(sentence_groups)
            ]
            for future in as_completed(futures):
                idx, candidates = future.result()
                chunk_candidate_map[idx] = candidates
                completed += 1
                _cancel_and_stop_if_requested(futures)
                tracker.update(gen_index, 0.0, gen_end, completed, total_chunks, f"Generating chunks {completed}/{total_chunks}")
    else:
        # Sequential mode: Process chunks one by one
        for idx, group in enumerate(sentence_groups):
            check_stop()
            tracker.update(gen_index, 0.0, gen_end, idx, total_chunks, f"Generating chunk {idx + 1}/{total_chunks}")
            idx, candidates = process_one_chunk_deterministic(
                model, group, idx, gen_index, this_seed, *chunk_args)
            chunk_candidate_map[idx] = candidates
    return chunk_candidate_map


# ---------------- Candidate selection ----------------

def select_first_usable(chunk_candidate_map, sentence_groups):
    """
    Bypass Whisper: use the first usable candidate per chunk (generation stops
    after the first successful candidate in bypass mode). Returns
    [(chunk_idx, wav path), ...] in chunk order.
    """
    selected_chunks = []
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
    return selected_chunks


class _WhisperSwap:
    """
    Owns the Whisper model during validation and swaps it with the TTS model in
    VRAM. The model is held only here, so unload() really frees it: a Whisper
    model passed around as an argument would stay referenced by the caller.
    """

    def __init__(self, opts, tracker):
        self.model_key = whisper_model_map.get(opts.whisper_model_name, "medium")
        self.use_faster_whisper = opts.use_faster_whisper
        self.tracker = tracker
        self.model = None

    def load(self):
        # Park the TTS model in system RAM so Whisper has the VRAM to itself
        offload_tts_model()
        self.tracker.message(f"Loading Whisper ({self.model_key})…")
        self.model = load_whisper_backend(self.model_key, self.use_faster_whisper, DEVICE)

    def unload(self, log=False):
        # Free Whisper, then bring the TTS model back
        self.model = None
        _free_vram()
        if log:
            print("\033[32m[DEBUG] Whisper model deleted and VRAM cache cleared.\033[0m")
        restore_tts_model()


def select_with_whisper(model, opts, chunk_candidate_map, sentence_groups, gen_index, this_seed, tracker, gen_end):
    """
    Transcribe every candidate with Whisper, regenerate chunks with no passing
    candidate (up to max_attempts_per_candidate rounds in total), then pick one
    candidate per chunk. Returns [(chunk_idx, wav path), ...] in chunk order.
    """
    print(f"\033[32m[DEBUG] Validating all candidates with Whisper for all chunks (sequentially)...\033[0m")
    whisper = _WhisperSwap(opts, tracker)
    try:
        whisper.load()
        all_candidates = [
            (chunk_idx, cand)
            for chunk_idx, candidates in chunk_candidate_map.items()
            for cand in candidates
        ]
        # chunk_idx -> [(duration, path)] of passing candidates
        chunk_validations = {chunk_idx: [] for chunk_idx in chunk_candidate_map}
        # chunk_idx -> [(score, path, transcript)] of failing candidates
        chunk_failed_candidates = {chunk_idx: [] for chunk_idx in chunk_candidate_map}

        # Initial sequential Whisper validation
        for cand_num, (chunk_idx, cand) in enumerate(all_candidates):
            check_stop()
            tracker.update(gen_index, gen_end, VALIDATE_END, cand_num, len(all_candidates),
                           f"Whisper check {cand_num + 1}/{len(all_candidates)}")
            _score_candidate(chunk_idx, cand, whisper.model, opts.use_faster_whisper,
                             chunk_validations, chunk_failed_candidates)

        _retry_failed_chunks(model, opts, whisper, chunk_candidate_map, sentence_groups,
                             chunk_validations, chunk_failed_candidates, gen_index, this_seed, tracker)

        return _pick_validated(chunk_candidate_map, chunk_validations, chunk_failed_candidates,
                               sentence_groups, opts.use_longest_transcript_on_fail)
    finally:
        whisper.unload(log=True)


def _score_candidate(chunk_idx, cand, whisper_model, use_faster_whisper,
                     chunk_validations, chunk_failed_candidates, retry=False):
    """Transcribe one candidate and file it under chunk_validations or chunk_failed_candidates."""
    candidate_path = cand['path']
    sentence_group = cand['sentence_group']
    try:
        if not os.path.exists(candidate_path) or os.path.getsize(candidate_path) < 1024:
            print(f"[ERROR] {'Retry candidate' if retry else 'Candidate'} file missing or too small: {candidate_path}")
            chunk_failed_candidates[chunk_idx].append((0.0, candidate_path, ""))
            return
        path, score, transcribed = whisper_check_mp(candidate_path, sentence_group, whisper_model, use_faster_whisper)
        print(f"\033[32m[DEBUG] [Chunk {chunk_idx}] {'RETRY ' if retry else ''}{os.path.basename(candidate_path)}: score={score:.3f}, transcript=\033[33m'{transcribed}'\033[0m")
        if score >= WHISPER_PASS_THRESHOLD:
            chunk_validations[chunk_idx].append((cand['duration'], cand['path']))
        else:
            chunk_failed_candidates[chunk_idx].append((score, cand['path'], transcribed))
    except Exception as e:
        print(f"[ERROR] Whisper transcription failed for {'retry ' if retry else ''}{candidate_path}: {e}")
        chunk_failed_candidates[chunk_idx].append((0.0, candidate_path, ""))


def _retry_failed_chunks(model, opts, whisper, chunk_candidate_map, sentence_groups,
                         chunk_validations, chunk_failed_candidates, gen_index, this_seed, tracker):
    """
    Regenerate and re-check chunks that have no passing candidate, one round at a
    time, until each passes or has used max_attempts_per_candidate rounds. Empty
    chunks produce no audio by design, so there is nothing to retry for them.
    """
    retry_queue = [
        chunk_idx for chunk_idx in sorted(chunk_candidate_map.keys())
        if not chunk_validations[chunk_idx] and sentence_groups[chunk_idx].strip()
    ]
    chunk_attempts = {chunk_idx: 1 for chunk_idx in retry_queue}

    while retry_queue:
        still_need_retry = [
            chunk_idx for chunk_idx in retry_queue
            if chunk_attempts[chunk_idx] < opts.max_attempts_per_candidate
        ]
        if not still_need_retry:
            break

        check_stop()
        print(f"\033[33m[RETRY] Retrying {len(still_need_retry)} chunks, attempt {chunk_attempts[still_need_retry[0]]+1} of {opts.max_attempts_per_candidate}\033[0m")
        tracker.message(f"Retry attempt {chunk_attempts[still_need_retry[0]]+1}/{opts.max_attempts_per_candidate}: "
                        f"regenerating {len(still_need_retry)} chunk(s) that failed Whisper")

        # Swap Whisper out and the TTS model back in for regeneration
        whisper.unload()
        retry_candidate_map = _regenerate_chunks(
            model, opts, still_need_retry, chunk_candidate_map, sentence_groups,
            chunk_attempts, gen_index, this_seed)

        whisper.load()
        for chunk_idx, candidates in retry_candidate_map.items():
            for cand in candidates:
                check_stop()
                _score_candidate(chunk_idx, cand, whisper.model, opts.use_faster_whisper,
                                 chunk_validations, chunk_failed_candidates, retry=True)

        retry_queue = [chunk_idx for chunk_idx in still_need_retry if not chunk_validations[chunk_idx]]
        for chunk_idx in still_need_retry:
            chunk_attempts[chunk_idx] += 1


def _regenerate_chunks(model, opts, chunk_indices, chunk_candidate_map, sentence_groups,
                       chunk_attempts, gen_index, this_seed):
    """Generate a fresh set of candidates for each chunk in chunk_indices. Returns {chunk_idx: [candidate, ...]}."""
    retry_candidate_map = {}
    # Honour the parallel setting: one worker runs retries sequentially.
    retry_workers = opts.num_parallel_workers if opts.enable_parallel else 1
    with ThreadPoolExecutor(max_workers=retry_workers) as executor:
        futures = [
            executor.submit(
                process_one_chunk_deterministic,
                model,
                chunk_candidate_map[chunk_idx][0]['sentence_group'] if chunk_candidate_map[chunk_idx] else sentence_groups[chunk_idx],
                chunk_idx,
                gen_index,
                this_seed,  # base; per-candidate attempts derive inside deterministic function
                *opts.voice_args(),
                opts.num_candidates_per_chunk, 1,
                opts.bypass_whisper_checking,
                chunk_attempts[chunk_idx] + 1
            )
            for chunk_idx in chunk_indices
        ]
        for future in as_completed(futures):
            idx, candidates = future.result()
            retry_candidate_map[idx] = candidates
            _cancel_and_stop_if_requested(futures)
    return retry_candidate_map


def _pick_validated(chunk_candidate_map, chunk_validations, chunk_failed_candidates,
                    sentence_groups, use_longest_transcript_on_fail):
    """
    Pick one candidate per chunk: the shortest passing one, or if none passed,
    the failed one with the longest transcript or the highest score.
    Returns [(chunk_idx, wav path), ...] in chunk order.
    """
    selected_chunks = []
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
    return selected_chunks


# ---------------- Joining chunks ----------------

def _output_wav_path(input_basename, gen_index, this_seed):
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S_%f")[:-3]
    filename_suffix = f"{timestamp}_gen{gen_index+1}_seed{this_seed}"
    return f"output/{input_basename}audio_{filename_suffix}.wav"


def assemble_output(model, opts, selected_chunks, paragraph_ends, wav_output, gen_index, tracker):
    """Join the selected chunks into wav_output, with the requested pauses if any."""
    if opts.use_gaps:
        _join_chunks_with_pauses(model, opts, selected_chunks, paragraph_ends, wav_output, gen_index, tracker)
    else:
        full_audio = torch.cat([load_wav(path)[0] for _, path in selected_chunks], dim=1)
        save_wav(wav_output, full_audio, model.sr)
        print(f"\33[104m[DEBUG] \33[5mFinal audio concatenated, output file: {wav_output}\033[0m")


def _join_chunks_with_pauses(model, opts, selected_chunks, paragraph_ends, wav_output, gen_index, tracker):
    """
    Denoise and Auto-Editor each chunk first, then join the chunks with the
    requested pauses (see postprocess_chunk_for_gaps). Also writes the
    pre-Auto-Editor version next to wav_output when keep_original_wav is set.
    """
    check_stop()
    keep_pre_ae = opts.use_auto_editor and opts.keep_original_wav
    if opts.use_pyrnnoise or opts.use_auto_editor:
        final_wavs, pre_ae_wavs = _postprocess_chunks(opts, selected_chunks, keep_pre_ae, gen_index, tracker)
    else:
        final_wavs = [load_wav(path)[0][0].numpy() for _, path in selected_chunks]
        pre_ae_wavs = []

    gaps = boundary_gaps([chunk_idx for chunk_idx, _ in selected_chunks], paragraph_ends,
                         opts.sentence_gap, opts.paragraph_gap)
    if keep_pre_ae:
        original = join_with_gaps(pre_ae_wavs, gaps, model.sr)
        save_wav(wav_output.replace(".wav", "_original.wav"), torch.from_numpy(original).unsqueeze(0), model.sr)
    full_audio = torch.from_numpy(join_with_gaps(final_wavs, gaps, model.sr)).unsqueeze(0)
    save_wav(wav_output, full_audio, model.sr)
    print(f"\33[104m[DEBUG] \33[5mFinal audio joined with pauses (sentence {opts.sentence_gap}s, paragraph {opts.paragraph_gap}s), output file: {wav_output}\033[0m")


def _postprocess_chunks(opts, selected_chunks, keep_pre_ae, gen_index, tracker):
    """Denoise / Auto-Editor every selected chunk in parallel. Returns (final_wavs, pre_ae_wavs) in chunk order."""
    if opts.use_pyrnnoise and opts.denoise_backend == DENOISE_BACKEND_DFN3:
        _find_or_fetch_deep_filter()  # download once, not from every worker
    total = len(selected_chunks)
    post_end = VALIDATE_END + (1.0 - VALIDATE_END) / 2
    tracker.update(gen_index, VALIDATE_END, post_end, 0, total, f"Post-processing chunks 0/{total}")
    results = [None] * total
    workers = opts.num_parallel_workers if opts.enable_parallel else 1
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as executor:
        futures = {
            executor.submit(
                postprocess_chunk_for_gaps,
                path, os.path.join("temp", f"post_gen{gen_index+1}_chunk_{chunk_idx:03d}.wav"),
                opts.use_pyrnnoise, opts.denoise_backend, opts.use_auto_editor,
                opts.ae_threshold, opts.ae_margin, keep_pre_ae,
            ): pos
            for pos, (chunk_idx, path) in enumerate(selected_chunks)
        }
        for done, future in enumerate(as_completed(futures), start=1):
            results[futures[future]] = future.result()
            _cancel_and_stop_if_requested(futures)
            tracker.update(gen_index, VALIDATE_END, post_end, done, total, f"Post-processing chunks {done}/{total}")
    final_wavs = [final for _, final in results]
    pre_ae_wavs = [pre for pre, _ in results]
    return final_wavs, pre_ae_wavs


# ---------------- Post-processing and export ----------------

def post_process_output(opts, wav_output, gen_index, tracker):
    """
    Denoise and Auto-Editor the joined file (unless pauses were inserted, in which
    case each chunk was already processed on its own), then normalize loudness.
    """
    check_stop()
    if opts.use_pyrnnoise and not opts.use_gaps:
        _denoise_output(opts, wav_output, gen_index, tracker)
    check_stop()
    if opts.use_auto_editor and not opts.use_gaps:
        _auto_edit_output(opts, wav_output, gen_index, tracker)
    check_stop()
    if opts.normalize_audio:
        _normalize_output(opts, wav_output, gen_index, tracker)


def _denoise_output(opts, wav_output, gen_index, tracker):
    tracker.update(gen_index, VALIDATE_END, 1.0, 0, 4, "Post-processing: denoising")
    try:
        backend = _denoise_in_place(wav_output, opts.denoise_backend)
        if backend:
            print(f"\033[32m[DEBUG] Denoised with RNNoise ({backend}) before Auto-Editor: {wav_output}\033[0m")
        else:
            print(f"\033[33m[WARNING] RNNoise denoise unavailable or failed; continuing without denoise.\033[0m")
    except Exception as e:
        print(f"[ERROR] RNNoise failed: {e}")


def _auto_edit_output(opts, wav_output, gen_index, tracker):
    tracker.update(gen_index, VALIDATE_END, 1.0, 1, 4, "Post-processing: auto-editor")
    backup_path = wav_output.replace(".wav", "_original.wav")
    try:
        if opts.keep_original_wav:
            os.rename(wav_output, backup_path)
            auto_editor_input = backup_path
        else:
            auto_editor_input = wav_output
        _auto_editor_file(auto_editor_input, wav_output, opts.ae_threshold, opts.ae_margin)
        print(f"\033[32m[DEBUG] Post-processed with auto-editor: {wav_output}\033[0m")
    except Exception as e:
        print(f"[ERROR] Auto-editor post-processing failed: {e}")
        # Restore the original if it was moved aside, so later steps still find wav_output
        if opts.keep_original_wav and not os.path.exists(wav_output) and os.path.exists(backup_path):
            shutil.copyfile(backup_path, wav_output)


def _normalize_output(opts, wav_output, gen_index, tracker):
    tracker.update(gen_index, VALIDATE_END, 1.0, 2, 4, "Post-processing: normalizing")
    try:
        norm_temp = wav_output.replace(".wav", "_norm.wav")
        normalize_with_ffmpeg(
            wav_output,
            norm_temp,
            method=opts.normalize_method,
            i=opts.normalize_level,
            tp=opts.normalize_tp,
            lra=opts.normalize_lra,
        )
        print(f"\033[32m[DEBUG] Post-processed with ffmpeg normalization: {wav_output}\033[0m")
    except Exception as e:
        print(f"[ERROR] ffmpeg normalization failed: {e}")


def export_output(opts, wav_output, gen_index, tracker):
    """Write wav_output in each selected export format. Returns the output paths."""
    if not opts.export_formats:
        print("\033[33m[WARNING] No export format selected; defaulting to WAV.\033[0m")
        opts.export_formats = ["wav"]

    tracker.update(gen_index, VALIDATE_END, 1.0, 3, 4, "Exporting")
    gen_outputs = []
    for export_format in opts.export_formats:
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
    return gen_outputs


def _remove_unexported_wav(opts, wav_output):
    """Delete the working WAV when WAV was not one of the export formats."""
    if "wav" not in [fmt.lower() for fmt in opts.export_formats]:
        try:
            os.remove(wav_output)
        except Exception as e:
            print(f"[ERROR] Could not remove temp wav file: {e}")


def save_generation_settings(opts, gen_outputs, this_seed, input_basename):
    """
    Save <first output>.settings.csv and .settings.json recording the options
    used for one generation. The text itself is intentionally not saved.
    """
    settings_to_save = {
        "text_input": "",  # Intentionally blank for privacy
        "exaggeration_slider": opts.exaggeration_input,
        "temp_slider": opts.temperature_input,
        "seed_input": this_seed,
        "cfg_weight_slider": opts.cfgw_input,
        "use_pyrnnoise_checkbox": opts.use_pyrnnoise,
        "denoise_backend_dropdown": opts.denoise_backend,
        "use_auto_editor_checkbox": opts.use_auto_editor,
        "threshold_slider": opts.ae_threshold,
        "margin_slider": opts.ae_margin,
        "sentence_gap_slider": opts.sentence_gap,
        "paragraph_gap_slider": opts.paragraph_gap,
        "export_format_checkboxes": opts.export_formats,
        "enable_batching_checkbox": opts.enable_batching,
        "to_lowercase_checkbox": opts.to_lowercase,
        "normalize_spacing_checkbox": opts.normalize_spacing,
        "fix_dot_letters_checkbox": opts.fix_dot_letters,
        "remove_reference_numbers_checkbox": opts.remove_reference_numbers,
        "keep_original_checkbox": opts.keep_original_wav,
        "smart_batch_short_sentences_checkbox": opts.smart_batch_short_sentences,
        "disable_watermark_checkbox": opts.disable_watermark,
        "num_generations_input": opts.num_generations,
        "normalize_audio_checkbox": opts.normalize_audio,
        "normalize_method_dropdown": opts.normalize_method,
        "normalize_level_slider": opts.normalize_level,
        "normalize_tp_slider": opts.normalize_tp,
        "normalize_lra_slider": opts.normalize_lra,
        "num_candidates_slider": opts.num_candidates_per_chunk,
        "max_attempts_slider": opts.max_attempts_per_candidate,
        "bypass_whisper_checkbox": opts.bypass_whisper_checking,
        "whisper_model_dropdown": next((k for k, v in whisper_model_map.items() if v == opts.whisper_model_name), opts.whisper_model_name),
        "enable_parallel_checkbox": opts.enable_parallel,
        "num_parallel_workers_slider": opts.num_parallel_workers,
        "use_longest_transcript_on_fail_checkbox": opts.use_longest_transcript_on_fail,
        "sound_words_field": opts.sound_words_field,
        "use_faster_whisper_checkbox": opts.use_faster_whisper,
        "separate_files_checkbox": False,  # Or True, if that option was used for this job
        "input_basename": input_basename,  # Additional info, optional
        "audio_prompt_path_input": opts.audio_prompt_path_input,  # Additional info, optional
        "generation_time": datetime.datetime.now().isoformat(),
    }

    # Name settings files after the first output audio file (base)
    base_out = gen_outputs[0].rsplit('.', 1)[0]  # E.g., output/audiofile_gen1_seedXXXXX
    csv_path = base_out + ".settings.csv"
    json_path = base_out + ".settings.json"

    # Save CSV (no output_audio_files in dict)
    save_settings_csv(settings_to_save, gen_outputs, csv_path)

    # Save JSON (add output_audio_files to dict)
    settings_for_json = settings_to_save.copy()
    settings_for_json["output_audio_files"] = gen_outputs
    save_settings_json(settings_for_json, json_path)
