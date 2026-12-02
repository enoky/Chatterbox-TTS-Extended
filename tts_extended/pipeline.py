"""The TTS pipeline: text -> chunks -> candidates -> Whisper validation -> post-processing -> export."""
import os
import re
import random
import datetime
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed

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



    model = get_or_load_model()
    whisper_model = None
    if not text or len(text.strip()) == 0:
        raise ValueError("No text provided.")

    sentence_gap = max(0.0, float(sentence_gap or 0))
    paragraph_gap = max(0.0, float(paragraph_gap or 0))
    use_gaps = sentence_gap > 0 or paragraph_gap > 0

    sound_words = []
    if sound_words_field and sound_words_field.strip():
        sound_words = parse_sound_word_field(sound_words_field)

    def clean_text(t):
        if sound_words:
            t = smart_remove_sound_words(t, sound_words)
        if to_lowercase:
            t = t.lower()
        if normalize_spacing:
            t = normalize_whitespace(t)
        if fix_dot_letters:
            t = replace_letter_period_sequences(t)
        if remove_reference_numbers:
            t = remove_inline_reference_numbers(t)
        return t

    os.makedirs("temp", exist_ok=True)
    os.makedirs("output", exist_ok=True)
    for f in os.listdir("temp"):
        os.remove(os.path.join("temp", f))

    # A paragraph pause needs to know where paragraphs end, so the text is split at
    # blank lines first and chunks never span two paragraphs. Without one, the text
    # is chunked as a whole, as before.
    paragraphs = split_into_paragraphs(text) if paragraph_gap > 0 else [text]
    sentence_groups = []
    paragraph_ends = []  # paragraph_ends[i]: chunk i is the last chunk of its paragraph
    for paragraph in paragraphs:
        paragraph = clean_text(paragraph)
        print("[DEBUG] After text cleanup:", repr(paragraph))
        sentences = split_into_sentences(paragraph)
        print(f"\033[32m[DEBUG] Split text into {len(sentences)} sentences.\033[0m")
        groups = group_into_chunks(sentences, enable_batching, smart_batch_short_sentences)
        if not groups:
            continue
        sentence_groups.extend(groups)
        paragraph_ends.extend([False] * (len(groups) - 1) + [True])
    if paragraph_gap > 0:
        print(f"\033[32m[DEBUG] {len(paragraphs)} paragraph(s), {len(sentence_groups)} chunk(s).\033[0m")

    tracker = tracker or ProgressTracker()
    # Share of each generation's progress bar spent generating chunks; the rest is
    # Whisper validation (when enabled) and post-processing.
    gen_end = 0.9 if bypass_whisper_checking else 0.7
    validate_end = 0.9

    output_paths = [] if output_paths is None else output_paths
    for gen_index in range(num_generations):
        check_stop()
        if seed_num_input == 0:
            this_seed = random.randint(1, 2**32 - 1)
        else:
            this_seed = int(seed_num_input) + gen_index
        set_seed(this_seed)

        print(f"\033[43m[DEBUG] Starting generation {gen_index+1}/{num_generations} with seed {this_seed}\033[0m")

        chunk_candidate_map = {}
        selected_chunks = []  # (chunk_idx, wav path) of the audio chosen for each chunk, in order

        # -------- CHUNK GENERATION --------
        if enable_parallel:
            total_chunks = len(sentence_groups)
            completed = 0
            tracker.update(gen_index, 0.0, gen_end, 0, total_chunks, f"Generating chunks 0/{total_chunks}")
            with ThreadPoolExecutor(max_workers=num_parallel_workers) as executor:
                futures = [
                    executor.submit(
                        process_one_chunk_deterministic,
                        model, group, idx, gen_index, this_seed,
                        audio_prompt_path_input, exaggeration_input, temperature_input, cfgw_input,
                        disable_watermark, num_candidates_per_chunk, max_attempts_per_candidate, bypass_whisper_checking
                    )
                    for idx, group in enumerate(sentence_groups)
                ]
                for future in as_completed(futures):
                    idx, candidates = future.result()
                    chunk_candidate_map[idx] = candidates
                    completed += 1
                    if _stop_event.is_set():
                        for f in futures:
                            f.cancel()
                        raise GenerationStopped()
                    tracker.update(gen_index, 0.0, gen_end, completed, total_chunks, f"Generating chunks {completed}/{total_chunks}")
        else:
            # Sequential mode: Process chunks one by one
            total_chunks = len(sentence_groups)
            for idx, group in enumerate(sentence_groups):
                check_stop()
                tracker.update(gen_index, 0.0, gen_end, idx, total_chunks, f"Generating chunk {idx + 1}/{total_chunks}")
                idx, candidates = process_one_chunk_deterministic(
                    model, group, idx, gen_index, this_seed,
                    audio_prompt_path_input, exaggeration_input, temperature_input, cfgw_input,
                    disable_watermark, num_candidates_per_chunk, max_attempts_per_candidate, bypass_whisper_checking
                )
                chunk_candidate_map[idx] = candidates
        check_stop()

        # -------- WHISPER VALIDATION --------
        if not bypass_whisper_checking:
            print(f"\033[32m[DEBUG] Validating all candidates with Whisper for all chunks (sequentially)...\033[0m")

            model_key = whisper_model_map.get(whisper_model_name, "medium")

            def swap_to_whisper():
                # Park the TTS model in system RAM so Whisper has the VRAM to itself
                offload_tts_model()
                tracker.message(f"Loading Whisper ({model_key})…")
                return load_whisper_backend(model_key, use_faster_whisper, DEVICE)

            try:
                whisper_model = swap_to_whisper()
                all_candidates = []
                for chunk_idx, candidates in chunk_candidate_map.items():
                    for cand in candidates:
                        all_candidates.append((chunk_idx, cand))

                chunk_validations = {chunk_idx: [] for chunk_idx in chunk_candidate_map}
                chunk_failed_candidates = {chunk_idx: [] for chunk_idx in chunk_candidate_map}

                # Initial sequential Whisper validation
                for cand_num, (chunk_idx, cand) in enumerate(all_candidates):
                    check_stop()
                    tracker.update(gen_index, gen_end, validate_end, cand_num, len(all_candidates),
                                   f"Whisper check {cand_num + 1}/{len(all_candidates)}")
                    candidate_path = cand['path']
                    sentence_group = cand['sentence_group']
                    try:
                        if not os.path.exists(candidate_path) or os.path.getsize(candidate_path) < 1024:
                            print(f"[ERROR] Candidate file missing or too small: {candidate_path}")
                            chunk_failed_candidates[chunk_idx].append((0.0, candidate_path, ""))
                            continue
                        path, score, transcribed = whisper_check_mp(candidate_path, sentence_group, whisper_model, use_faster_whisper)
                        print(f"\033[32m[DEBUG] [Chunk {chunk_idx}] {os.path.basename(candidate_path)}: score={score:.3f}, transcript=\033[33m'{transcribed}'\033[0m")
                        if score >= WHISPER_PASS_THRESHOLD:
                            chunk_validations[chunk_idx].append((cand['duration'], cand['path']))
                        else:
                            chunk_failed_candidates[chunk_idx].append((score, cand['path'], transcribed))
                    except Exception as e:
                        print(f"[ERROR] Whisper transcription failed for {candidate_path}: {e}")
                        chunk_failed_candidates[chunk_idx].append((0.0, candidate_path, ""))

                # Retry block for failed chunks. Empty chunks produce no audio by
                # design, so there is nothing to retry for them.
                retry_queue = [
                    chunk_idx for chunk_idx in sorted(chunk_candidate_map.keys())
                    if not chunk_validations[chunk_idx] and sentence_groups[chunk_idx].strip()
                ]
                chunk_attempts = {chunk_idx: 1 for chunk_idx in retry_queue}

                while retry_queue:
                    still_need_retry = [
                        chunk_idx for chunk_idx in retry_queue
                        if chunk_attempts[chunk_idx] < max_attempts_per_candidate
                    ]
                    if not still_need_retry:
                        break

                    check_stop()
                    print(f"\033[33m[RETRY] Retrying {len(still_need_retry)} chunks, attempt {chunk_attempts[still_need_retry[0]]+1} of {max_attempts_per_candidate}\033[0m")
                    tracker.message(f"Retry attempt {chunk_attempts[still_need_retry[0]]+1}/{max_attempts_per_candidate}: "
                                    f"regenerating {len(still_need_retry)} chunk(s) that failed Whisper")

                    # Swap Whisper out and the TTS model back in for regeneration
                    whisper_model = None
                    _free_vram()
                    restore_tts_model()

                    retry_candidate_map = {}
                    # Honour the parallel setting: one worker runs retries sequentially.
                    retry_workers = num_parallel_workers if enable_parallel else 1
                    with ThreadPoolExecutor(max_workers=retry_workers) as executor:
                        futures = [
                            executor.submit(
                                process_one_chunk_deterministic,
                                model,
                                chunk_candidate_map[chunk_idx][0]['sentence_group'] if chunk_candidate_map[chunk_idx] else sentence_groups[chunk_idx],
                                chunk_idx,
                                gen_index,
                                this_seed,  # base; per-candidate attempts derive inside deterministic function
                                audio_prompt_path_input, exaggeration_input, temperature_input, cfgw_input,
                                disable_watermark, num_candidates_per_chunk, 1,
                                bypass_whisper_checking,
                                chunk_attempts[chunk_idx] + 1
                            )
                            for chunk_idx in still_need_retry
                        ]
                        for future in as_completed(futures):
                            idx, candidates = future.result()
                            retry_candidate_map[idx] = candidates
                            if _stop_event.is_set():
                                for f in futures:
                                    f.cancel()
                                raise GenerationStopped()

                    whisper_model = swap_to_whisper()
                    for chunk_idx, candidates in retry_candidate_map.items():
                        for cand in candidates:
                            check_stop()
                            candidate_path = cand['path']
                            sentence_group = cand['sentence_group']
                            try:
                                if not os.path.exists(candidate_path) or os.path.getsize(candidate_path) < 1024:
                                    print(f"[ERROR] Retry candidate file missing or too small: {candidate_path}")
                                    chunk_failed_candidates[chunk_idx].append((0.0, candidate_path, ""))
                                    continue
                                path, score, transcribed = whisper_check_mp(candidate_path, sentence_group, whisper_model, use_faster_whisper)
                                print(f"\033[32m[DEBUG] [Chunk {chunk_idx}] RETRY {os.path.basename(candidate_path)}: score={score:.3f}, transcript=\033[33m'{transcribed}'\033[0m")
                                if score >= WHISPER_PASS_THRESHOLD:
                                    chunk_validations[chunk_idx].append((cand['duration'], cand['path']))
                                else:
                                    chunk_failed_candidates[chunk_idx].append((score, cand['path'], transcribed))
                            except Exception as e:
                                print(f"[ERROR] Whisper transcription failed for retry {candidate_path}: {e}")
                                chunk_failed_candidates[chunk_idx].append((0.0, candidate_path, ""))

                    retry_queue = [chunk_idx for chunk_idx in still_need_retry if not chunk_validations[chunk_idx]]
                    for chunk_idx in still_need_retry:
                        chunk_attempts[chunk_idx] += 1

                # Assemble waveform list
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
            finally:
                # Clean up Whisper model, then bring the TTS model back
                whisper_model = None
                _free_vram()
                print("\033[32m[DEBUG] Whisper model deleted and VRAM cache cleared.\033[0m")
                restore_tts_model()
        else:
            # Bypass Whisper: use the first usable candidate per chunk (generation
            # stops after the first successful candidate in bypass mode).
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


        if not selected_chunks:
            print(f"\033[33m[WARNING] No audio generated in generation {gen_index+1}\033[0m")
            continue

        timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S_%f")[:-3]
        filename_suffix = f"{timestamp}_gen{gen_index+1}_seed{this_seed}"
        wav_output = f"output/{input_basename}audio_{filename_suffix}.wav"

        if use_gaps:
            # Denoise and Auto-Editor each chunk first, then join the chunks with the
            # requested pauses (see postprocess_chunk_for_gaps).
            check_stop()
            keep_pre_ae = use_auto_editor and keep_original_wav
            if use_pyrnnoise or use_auto_editor:
                if use_pyrnnoise and denoise_backend == DENOISE_BACKEND_DFN3:
                    _find_or_fetch_deep_filter()  # download once, not from every worker
                total = len(selected_chunks)
                post_end = validate_end + (1.0 - validate_end) / 2
                tracker.update(gen_index, validate_end, post_end, 0, total, f"Post-processing chunks 0/{total}")
                results = [None] * total
                workers = num_parallel_workers if enable_parallel else 1
                with ThreadPoolExecutor(max_workers=max(1, int(workers))) as executor:
                    futures = {
                        executor.submit(
                            postprocess_chunk_for_gaps,
                            path, os.path.join("temp", f"post_gen{gen_index+1}_chunk_{chunk_idx:03d}.wav"),
                            use_pyrnnoise, denoise_backend, use_auto_editor, ae_threshold, ae_margin, keep_pre_ae,
                        ): pos
                        for pos, (chunk_idx, path) in enumerate(selected_chunks)
                    }
                    for done, future in enumerate(as_completed(futures), start=1):
                        results[futures[future]] = future.result()
                        if _stop_event.is_set():
                            for f in futures:
                                f.cancel()
                            raise GenerationStopped()
                        tracker.update(gen_index, validate_end, post_end, done, total, f"Post-processing chunks {done}/{total}")
                final_wavs = [final for _, final in results]
                pre_ae_wavs = [pre for pre, _ in results]
            else:
                final_wavs = [load_wav(path)[0][0].numpy() for _, path in selected_chunks]
                pre_ae_wavs = []

            gaps = boundary_gaps([chunk_idx for chunk_idx, _ in selected_chunks], paragraph_ends, sentence_gap, paragraph_gap)
            if keep_pre_ae:
                original = join_with_gaps(pre_ae_wavs, gaps, model.sr)
                save_wav(wav_output.replace(".wav", "_original.wav"), torch.from_numpy(original).unsqueeze(0), model.sr)
            full_audio = torch.from_numpy(join_with_gaps(final_wavs, gaps, model.sr)).unsqueeze(0)
            save_wav(wav_output, full_audio, model.sr)
            print(f"\33[104m[DEBUG] \33[5mFinal audio joined with pauses (sentence {sentence_gap}s, paragraph {paragraph_gap}s), output file: {wav_output}\033[0m")
        else:
            full_audio = torch.cat([load_wav(path)[0] for _, path in selected_chunks], dim=1)
            save_wav(wav_output, full_audio, model.sr)
            print(f"\33[104m[DEBUG] \33[5mFinal audio concatenated, output file: {wav_output}\033[0m")

        # --- DENOISE (optional, before Auto-Editor) ---
        check_stop()
        if use_pyrnnoise and not use_gaps:
            tracker.update(gen_index, validate_end, 1.0, 0, 4, "Post-processing: denoising")
            try:
                backend = _denoise_in_place(wav_output, denoise_backend)
                if backend:
                    print(f"\033[32m[DEBUG] Denoised with RNNoise ({backend}) before Auto-Editor: {wav_output}\033[0m")
                else:
                    print(f"\033[33m[WARNING] RNNoise denoise unavailable or failed; continuing without denoise.\033[0m")
            except Exception as e:
                print(f"[ERROR] RNNoise failed: {e}")
                
        check_stop()
        if use_auto_editor and not use_gaps:
            tracker.update(gen_index, validate_end, 1.0, 1, 4, "Post-processing: auto-editor")
            backup_path = wav_output.replace(".wav", "_original.wav")
            try:
                if keep_original_wav:
                    os.rename(wav_output, backup_path)
                    auto_editor_input = backup_path
                else:
                    auto_editor_input = wav_output
                _auto_editor_file(auto_editor_input, wav_output, ae_threshold, ae_margin)
                print(f"\033[32m[DEBUG] Post-processed with auto-editor: {wav_output}\033[0m")
            except Exception as e:
                print(f"[ERROR] Auto-editor post-processing failed: {e}")
                # Restore the original if it was moved aside, so later steps still find wav_output
                if keep_original_wav and not os.path.exists(wav_output) and os.path.exists(backup_path):
                    shutil.copyfile(backup_path, wav_output)

        check_stop()
        if normalize_audio:
            tracker.update(gen_index, validate_end, 1.0, 2, 4, "Post-processing: normalizing")
            try:
                norm_temp = wav_output.replace(".wav", "_norm.wav")
                normalize_with_ffmpeg(
                    wav_output,
                    norm_temp,
                    method=normalize_method,
                    i=normalize_level,
                    tp=normalize_tp,
                    lra=normalize_lra,
                )
                print(f"\033[32m[DEBUG] Post-processed with ffmpeg normalization: {wav_output}\033[0m")
            except Exception as e:
                print(f"[ERROR] ffmpeg normalization failed: {e}")

        if not export_formats:
            print("\033[33m[WARNING] No export format selected; defaulting to WAV.\033[0m")
            export_formats = ["wav"]

        tracker.update(gen_index, validate_end, 1.0, 3, 4, "Exporting")
        gen_outputs = []
        for export_format in export_formats:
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

        output_paths.extend(gen_outputs)

        if "wav" not in [fmt.lower() for fmt in export_formats]:
            try:
                os.remove(wav_output)
            except Exception as e:
                print(f"[ERROR] Could not remove temp wav file: {e}")
                
            # === Save settings CSV and JSON for this generation ===
        # Only include relevant fields and NOT the raw text_input
        settings_to_save = {
            "text_input": "",  # Intentionally blank for privacy
            "exaggeration_slider": exaggeration_input,
            "temp_slider": temperature_input,
            "seed_input": this_seed,
            "cfg_weight_slider": cfgw_input,
            "use_pyrnnoise_checkbox": use_pyrnnoise,
            "denoise_backend_dropdown": denoise_backend,
            "use_auto_editor_checkbox": use_auto_editor,
            "threshold_slider": ae_threshold,
            "margin_slider": ae_margin,
            "sentence_gap_slider": sentence_gap,
            "paragraph_gap_slider": paragraph_gap,
            "export_format_checkboxes": export_formats,
            "enable_batching_checkbox": enable_batching,
            "to_lowercase_checkbox": to_lowercase,
            "normalize_spacing_checkbox": normalize_spacing,
            "fix_dot_letters_checkbox": fix_dot_letters,
            "remove_reference_numbers_checkbox": remove_reference_numbers,
            "keep_original_checkbox": keep_original_wav,
            "smart_batch_short_sentences_checkbox": smart_batch_short_sentences,
            "disable_watermark_checkbox": disable_watermark,
            "num_generations_input": num_generations,
            "normalize_audio_checkbox": normalize_audio,
            "normalize_method_dropdown": normalize_method,
            "normalize_level_slider": normalize_level,
            "normalize_tp_slider": normalize_tp,
            "normalize_lra_slider": normalize_lra,
            "num_candidates_slider": num_candidates_per_chunk,
            "max_attempts_slider": max_attempts_per_candidate,
            "bypass_whisper_checkbox": bypass_whisper_checking,
            "whisper_model_dropdown": next((k for k, v in whisper_model_map.items() if v == whisper_model_name), whisper_model_name),
            "enable_parallel_checkbox": enable_parallel,
            "num_parallel_workers_slider": num_parallel_workers,
            "use_longest_transcript_on_fail_checkbox": use_longest_transcript_on_fail,
            "sound_words_field": sound_words_field,
            "use_faster_whisper_checkbox": use_faster_whisper,
            "separate_files_checkbox": False,  # Or True, if that option was used for this job
            "input_basename": input_basename,  # Additional info, optional
            "audio_prompt_path_input": audio_prompt_path_input,  # Additional info, optional
            "generation_time": datetime.datetime.now().isoformat(),
            #"output_audio_files": gen_outputs,  # Add this so each settings.json also points to its outputs!
        }

        # Name settings file after the first output audio file (base)
        base_out = gen_outputs[0].rsplit('.', 1)[0]  # E.g., output/audiofile_gen1_seedXXXXX
        csv_path = base_out + ".settings.csv"
        json_path = base_out + ".settings.json"

        # Save CSV (no output_audio_files in dict)
        save_settings_csv(settings_to_save, gen_outputs, csv_path)

        # Save JSON (add output_audio_files to dict)
        settings_for_json = settings_to_save.copy()
        settings_for_json["output_audio_files"] = gen_outputs
        save_settings_json(settings_for_json, json_path)
        tracker.update(gen_index, 1.0, 1.0, 1, 1, f"Generation {gen_index + 1} saved")

    print(f"\033[1;36m[DEBUG] \33[6;4;3;34;102mALL GENERATIONS COMPLETE. Outputs:\033[0m\n" + "\n".join(output_paths))
    return output_paths
