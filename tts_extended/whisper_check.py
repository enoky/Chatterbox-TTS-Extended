"""Whisper validation of generated candidates."""
import difflib
import re
import string

import librosa

from .models import _FASTER_WHISPER_AVAILABLE, FasterWhisperModel


# Minimum Whisper fuzzy-match score for a candidate to pass validation. Used by
# both the first validation pass and the retry rounds.
WHISPER_PASS_THRESHOLD = 0.85


def normalize_for_compare_all_punct(text):
    text = re.sub(r'[–—-]', ' ', text)
    text = re.sub(rf"[{re.escape(string.punctuation)}]", '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.lower().strip()

def fuzzy_match(text1, text2, threshold=0.85):
    t1 = normalize_for_compare_all_punct(text1)
    t2 = normalize_for_compare_all_punct(text2)
    seq = difflib.SequenceMatcher(None, t1, t2)
    return seq.ratio() >= threshold


def whisper_check_mp(candidate_path, target_text, whisper_model, use_faster_whisper=False):
    import difflib
    import re
    import string
    import os

    try:
        print(f"\033[32m[DEBUG] Whisper checking: {candidate_path}\033[0m")
        # load_whisper_backend may have fallen back to OpenAI Whisper
        use_faster_whisper = _FASTER_WHISPER_AVAILABLE and isinstance(whisper_model, FasterWhisperModel)
        if use_faster_whisper:
            # Decode ourselves: faster-whisper's PyAV loader breaks with newer `av` releases
            audio, _ = librosa.load(candidate_path, sr=16000, mono=True)
            segments, info = whisper_model.transcribe(audio)
            transcribed = "".join([seg.text for seg in segments]).strip().lower()
        else:
            result = whisper_model.transcribe(candidate_path)
            transcribed = result['text'].strip().lower()
        print(f"\033[32m[DEBUG] Whisper transcription: '\033[33m{transcribed}' for candidate '{os.path.basename(candidate_path)}'\033[0m")
        score = difflib.SequenceMatcher(
            None,
            normalize_for_compare_all_punct(transcribed),
            normalize_for_compare_all_punct(target_text.strip().lower())
        ).ratio()
        print(f"\033[32m[DEBUG] Score: {score:.3f} (target: '\033[33m{target_text}')\033[0m")
        return (candidate_path, score, transcribed)
    except Exception as e:
        print(f"[ERROR] Whisper transcription failed for {candidate_path}: {e}")
        return (candidate_path, 0.0, f"ERROR: {e}")
